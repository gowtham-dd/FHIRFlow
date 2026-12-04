"""
Reset FHIRFlow 2.0 demo data (OPD, consent exchange, SafeRx) so the next start re-seeds a
consistent demo world. Legacy claims/surgery tables and the append-only audit log are kept.

Usage:  python scripts/reset_demo_data.py --yes
"""

import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DB_PATH, get_db  # noqa: E402

TABLES = [
    "opd_tokens", "doctor_opd_state", "opd_rebalance_proposals", "opd_etl_records", "opd_model_versions",
    "encounters", "consent_requests", "consents", "patient_reports", "reports_fts", "prescriptions",
]


def main() -> None:
    if "--yes" not in sys.argv:
        print(__doc__)
        sys.exit(1)
    backup = f"{DB_PATH}.bak-{datetime.now():%Y%m%d-%H%M%S}"
    shutil.copy(DB_PATH, backup)
    conn = get_db()
    try:
        for t in TABLES:
            try:
                conn.execute(f"DELETE FROM {t}")
            except Exception as exc:  # table may not exist on an old DB
                print(f"skip {t}: {exc}")
        conn.commit()
    finally:
        conn.close()
    print(f"Backup: {backup}\nCleared: {', '.join(TABLES)}\nRestart the backend to re-seed demo data.")


if __name__ == "__main__":
    main()
