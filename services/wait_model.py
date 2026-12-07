"""
Loads the trained OPD wait-time model (models/wait_model.joblib, produced by ml/train_wait_model.py)
and turns live queue state into the model's features. Falls back to the baseline formula when no
model file is present or it cannot be loaded (e.g. scikit-learn version mismatch).
"""

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config import BASE_DIR, local_now

logger = logging.getLogger("wait_model")
MODEL_PATH = Path(os.getenv("FHIRFLOW_WAIT_MODEL", str(BASE_DIR / "models" / "wait_model.joblib")))

_lock = threading.Lock()
_bundle: Optional[Dict[str, Any]] = None
_loaded = False


def _load() -> Optional[Dict[str, Any]]:
    global _bundle, _loaded
    with _lock:
        if _loaded:
            return _bundle
        _loaded = True
        _bundle = None  # never keep serving a previously loaded model if the file is gone
        if not MODEL_PATH.exists():
            logger.warning("No wait-time model at %s; using baseline formula", MODEL_PATH)
            return None
        try:
            import joblib
            _bundle = joblib.load(MODEL_PATH)
            logger.info("Loaded wait-time model %s", _bundle["card"]["version"])
        except Exception as exc:  # corrupted file / incompatible sklearn
            logger.error("Could not load wait-time model (%s); using baseline formula", exc)
            _bundle = None
        return _bundle


def reload() -> Optional[Dict[str, Any]]:
    global _loaded
    with _lock:
        _loaded = False
    return _load()


def card() -> Optional[Dict[str, Any]]:
    b = _load()
    return b["card"] if b else None


def predict(people_ahead: int, avg_consult_mins: float, doctor_busy: bool,
            hour: Optional[int] = None, weekday: Optional[int] = None) -> Optional[Tuple[float, str]]:
    """
    Minutes until this patient's consultation starts, for ONE doctor's queue (1 server).
    Returns (minutes, source) or None when no model is available.
    """
    b = _load()
    if not b:
        return None
    import pandas as pd

    now = local_now()
    ahead = max(0, int(people_ahead))
    avg = max(0.5, float(avg_consult_mins or 10.0))
    feats = {
        "ahead_per_server": float(ahead),          # one doctor = one server
        "busy_ratio": 1.0 if doctor_busy else 0.0,
        "avg_service_recent": avg,
        "load": ahead * avg,
        "hour": now.hour if hour is None else hour,
        "weekday": now.weekday() if weekday is None else weekday,
    }
    x = pd.DataFrame([[feats[f] for f in b["features"]]], columns=b["features"])
    guard = b["card"].get("extrapolation_guard", {})
    beyond = feats["ahead_per_server"] > guard.get("max_ahead_per_server", float("inf")) \
        or feats["load"] > guard.get("max_load", float("inf"))
    model = b["fallback"] if beyond else b["model"]
    source = f"{b['card']['version']}{' (fallback: long queue)' if beyond and b['card']['model'] != 'Ridge' else ''}"
    try:
        return max(0.0, float(model.predict(x)[0])), source
    except Exception as exc:
        logger.error("Wait-time prediction failed (%s); using baseline formula", exc)
        return None
