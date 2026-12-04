"""
JWT Authentication & Role-Based Access Control (RBAC) Dependencies.
Zero-external-dependency HS256 JWT implementation using Python stdlib hmac/hashlib.
"""

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import JWT_EXPIRY_MINUTES, JWT_SECRET, get_db
import registry

security_scheme = HTTPBearer(auto_error=False)

# Demo directory of accounts for local/hackathon login (disabled when FHIRFLOW_DEMO_SEED=0).
# Patient IDs match the shared patient registry (`patients` table) used by every module.
def _u(uid, name, role, tenant="hosp_a"):
    return {"user_id": uid, "name": name, "role": role, "tenant_id": tenant, "password": "demo"}


DEMO_USERS: Dict[str, Dict[str, str]] = {u["user_id"]: u for u in [
    _u("pat001", "Robert Johnson", "PATIENT"),
    _u("pat002", "Mary Smith", "PATIENT"),
    _u("pat003", "David Miller", "PATIENT"),
    _u("pat004", "Aarav Sharma", "PATIENT"),
    _u("pat005", "Priya Nair", "PATIENT"),
    _u("pat006", "Ananya Menon", "PATIENT"),
    _u("doc001", "Dr. Sarah Jenkins", "DOCTOR"),
    _u("doc003", "Dr. Elena Rostova", "DOCTOR"),
    _u("doc004", "Dr. James Wilson", "DOCTOR"),
    _u("doc005", "Dr. Arjun Rao", "DOCTOR"),
    _u("doc006", "Dr. Kavya Iyer", "DOCTOR"),
    _u("doc002", "Dr. Michael Chang", "DOCTOR", "hosp_b"),
    _u("lab001", "Central Diagnostics Lab", "LAB_TECH"),
    _u("pharm001", "Rohan Verma (Pharmacist)", "PHARMACIST"),
    _u("admin001", "Hospital Ops Admin", "ADMIN"),
    _u("recep001", "OPD Front Desk", "RECEPTIONIST"),
]}

STAFF_ROLES = {"DOCTOR", "RECEPTIONIST", "PHARMACIST", "ADMIN", "LAB_TECH"}


def tenant_of(user: Dict[str, Any]) -> str:
    return str(user.get("tenant_id") or "hosp_a")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(
    user_id: str,
    role: str,
    tenant_id: str = "hosp_a",
    name: str = "",
    expires_minutes: int = JWT_EXPIRY_MINUTES,
) -> str:
    """Create a signed HS256 JWT token."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "role": role.upper(),
        "tenant_id": tenant_id,
        "name": name or user_id,
        "iat": now,
        "exp": now + expires_minutes * 60,
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    """Verify HS256 signature and expiration of a JWT token."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed JWT")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired authentication token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_val = salt or "fhirflow-salt"
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 100_000)
    return f"{salt_val}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt_val, _ = stored_hash.split("$", 1)
    return hmac.compare_digest(hash_password(password, salt_val), stored_hash)


def ensure_users_seeded() -> None:
    """Upsert demo accounts (identity fields only; existing passwords are kept)."""
    from config import DEMO_SEED

    if not DEMO_SEED:
        return
    try:
        conn = get_db()
        for u in DEMO_USERS.values():
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, name, role, tenant_id, password_hash) VALUES (?, ?, ?, ?, ?)",
                (u["user_id"], u["name"], u["role"], u["tenant_id"], hash_password(u["password"], u["user_id"])),
            )
            conn.execute(
                "UPDATE users SET name = ?, role = ?, tenant_id = ? WHERE user_id = ?",
                (u["name"], u["role"], u["tenant_id"], u["user_id"]),
            )
        conn.commit()
        conn.close()
    except Exception:
        pass


def get_user(user_id: str) -> Optional[Dict[str, str]]:
    """Look up a registered user (id, name, role, tenant) without credentials."""
    try:
        conn = get_db()
        row = conn.execute("SELECT user_id, name, role, tenant_id FROM users WHERE user_id = ?", (user_id,)).fetchone()
        conn.close()
        if row:
            return dict(row)
    except Exception:
        pass
    return None


def authenticate_user(user_id: str, password: str) -> Optional[Dict[str, str]]:
    """Authenticate a user against the hashed `users` table (with DEMO_USERS fallback)."""
    ensure_users_seeded()
    try:
        conn = get_db()
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        conn.close()
        if row and verify_password(password, row["password_hash"]):
            return {
                "user_id": row["user_id"],
                "name": row["name"],
                "role": row["role"],
                "tenant_id": row["tenant_id"],
            }
    except Exception:
        pass
    return None


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Optional[Dict[str, Any]]:
    """Return JWT claims when a Bearer token is present, else None (for public endpoints)."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    return decode_access_token(credentials.credentials)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency returning the authenticated user's JWT claims."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_role(allowed_roles: List[str], action: Optional[str] = None) -> Callable:
    """FastAPI dependency factory enforcing RBAC roles and optional registry permission."""
    normalized = {r.upper() for r in allowed_roles}

    async def _role_guard(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        role = str(user.get("role", "")).upper()
        if role not in normalized:
            registry.log_audit_event(
                agent_id=str(user.get("sub", "unknown")),
                role=role or "ANONYMOUS",
                action=action or "ACCESS_DENIED",
                target_resource="API_ENDPOINT",
                status="DENIED",
                reasoning=f"Role {role} not in allowed roles {sorted(normalized)}",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{role}' is not authorized for this operation.",
            )
        if action and not registry.check_permission(role, action):
            registry.log_audit_event(
                agent_id=str(user.get("sub", "unknown")),
                role=role,
                action=action,
                target_resource="API_ENDPOINT",
                status="DENIED",
                reasoning=f"Role {role} lacks permission '{action}'",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{role}' lacks permission '{action}'.",
            )
        return user

    return _role_guard

