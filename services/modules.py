"""Per-hospital module switches for the plug-in model (OPD, CONSENT, SAFERX)."""

from datetime import datetime, timezone
from typing import Dict, List

from config import get_db
import registry

MODULES = {
    "OPD": "Smart OPD Queue (PSID-01)",
    "CONSENT": "Consent Record Exchange (PSID-03)",
    "SAFERX": "SafeRx Prescription Safety (PSID-02)",
}


def is_enabled(tenant_id: str, module: str) -> bool:
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT enabled FROM tenant_modules WHERE tenant_id = ? AND module = ?", (tenant_id, module)
        ).fetchone()
    finally:
        conn.close()
    return True if row is None else bool(row["enabled"])


def list_modules(tenant_id: str) -> List[Dict]:
    return [{"module": m, "label": label, "enabled": is_enabled(tenant_id, m)} for m, label in MODULES.items()]


def set_module(tenant_id: str, module: str, enabled: bool, actor_id: str) -> Dict:
    module = module.upper()
    if module not in MODULES:
        raise ValueError(f"Unknown module {module}")
    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO tenant_modules (tenant_id, module, enabled, updated_by, updated_at) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, module) DO UPDATE SET enabled = excluded.enabled,
                updated_by = excluded.updated_by, updated_at = excluded.updated_at
            """,
            (tenant_id, module, 1 if enabled else 0, actor_id, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    registry.log_audit_event(
        agent_id=actor_id, role="ADMIN", action="MODULE_SWITCHED", target_resource=f"Module/{module}",
        status="SUCCESS", reasoning=f"{module} {'enabled' if enabled else 'disabled'}", tenant_id=tenant_id,
    )
    return {"module": module, "enabled": enabled}
