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

# Demo directory of accounts for quick local/hackathon login.
# In production, back this by hashed passwords in a `users` table or IdP.
DEMO_USERS: Dict[str, Dict[str, str]] = {
    "pat001": {
        "user_id": "pat001",
        "name": "Aarav Sharma",
        "role": "PATIENT",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
    "pat002": {
        "user_id": "pat002",
        "name": "Priya Nair",
        "role": "PATIENT",
        "tenant_id": "hosp_b",
        "password": "demo",
    },
    "doc001": {
        "user_id": "doc001",
        "name": "Dr. Sarah Jenkins",
        "role": "DOCTOR",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
    "doc002": {
        "user_id": "doc002",
        "name": "Dr. Michael Chang",
        "role": "DOCTOR",
        "tenant_id": "hosp_b",
        "password": "demo",
    },
    "lab001": {
        "user_id": "lab001",
        "name": "Central Diagnostics Lab",
        "role": "LAB_TECH",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
    "pharm001": {
        "user_id": "pharm001",
        "name": "Rohan Verma (Pharmacist)",
        "role": "PHARMACIST",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
    "admin001": {
        "user_id": "admin001",
        "name": "Hospital Ops Admin",
        "role": "ADMIN",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
    "recep001": {
        "user_id": "recep001",
        "name": "OPD Front Desk",
        "role": "RECEPTIONIST",
        "tenant_id": "hosp_a",
        "password": "demo",
    },
}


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
    try:
        conn = get_db()
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if cnt == 0:
            rows = [
                (u["user_id"], u["name"], u["role"], u["tenant_id"], hash_password(u["password"], u["user_id"]))
                for u in DEMO_USERS.values()
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO users (user_id, name, role, tenant_id, password_hash) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        conn.close()
    except Exception:
        pass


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
    user = DEMO_USERS.get(user_id)
    if not user or user["password"] != password:
        return None
    return user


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

