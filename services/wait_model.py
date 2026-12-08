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


def explain(people_ahead: int, avg_consult_mins: float, doctor_busy: bool,
            delay_mins: float = 0.0, hour: Optional[int] = None,
            weekday: Optional[int] = None) -> list[Dict[str, Any]]:
    """
    Compute exact LinearSHAP factor contributions (in minutes) for a waiting patient,
    plus explicit live doctor delay. Returns sorted factors with |impact_mins| >= 0.5.
    """
    ahead = max(0, int(people_ahead))
    avg = max(0.5, float(avg_consult_mins or 10.0))
    delay = max(0.0, float(delay_mins or 0.0))
    factors: list[Dict[str, Any]] = []

    b = _load()
    if b:
        try:
            import numpy as np
            now = local_now()
            feats = {
                "ahead_per_server": float(ahead),
                "busy_ratio": 1.0 if doctor_busy else 0.0,
                "avg_service_recent": avg,
                "load": ahead * avg,
                "hour": float(now.hour if hour is None else hour),
                "weekday": float(now.weekday() if weekday is None else weekday),
            }
            feat_names = list(b["features"])
            x_vec = np.array([feats[f] for f in feat_names], dtype=float)
            m = b["model"]
            # Handle sklearn Pipeline (StandardScaler + Ridge) or direct estimator
            if hasattr(m, "named_steps"):
                steps = list(m.named_steps.values())
                est = steps[-1]
                scaler = steps[0] if len(steps) > 1 and hasattr(steps[0], "mean_") else None
            else:
                est = m
                scaler = None

            if hasattr(est, "coef_"):
                coef = np.asarray(est.coef_, dtype=float).ravel()
                if scaler is not None:
                    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
                    eff_coef = coef / scale
                    baseline = np.asarray(scaler.mean_, dtype=float)
                else:
                    eff_coef = coef
                    baseline = np.zeros_like(x_vec)
                shap_vals = eff_coef * (x_vec - baseline)
                contrib = dict(zip(feat_names, shap_vals))
                queue_impact = float(contrib.get("ahead_per_server", 0.0) + contrib.get("load", 0.0))
                busy_impact = float(contrib.get("busy_ratio", 0.0))
                pace_impact = float(contrib.get("avg_service_recent", 0.0))
                time_impact = float(contrib.get("hour", 0.0) + contrib.get("weekday", 0.0))

                if ahead > 0 and abs(queue_impact) >= 0.5:
                    factors.append({"key": "queue_load", "factor": f"Queue Load ({ahead} ahead)", "impact_mins": round(queue_impact, 1)})
                if doctor_busy and abs(busy_impact) >= 0.5:
                    factors.append({"key": "doctor_busy", "factor": "Doctor With Patient", "impact_mins": round(busy_impact, 1)})
                if abs(pace_impact) >= 0.5:
                    factors.append({"key": "avg_consult", "factor": f"Consult Pace ({round(avg)}m avg)", "impact_mins": round(pace_impact, 1)})
                if abs(time_impact) >= 0.5:
                    factors.append({"key": "time_of_day", "factor": "Time-of-Day Load", "impact_mins": round(time_impact, 1)})
        except Exception as exc:
            logger.debug("LinearSHAP explanation fallback (%s)", exc)

    if not factors and ahead > 0:
        factors.append({"key": "queue_load", "factor": f"Queue Load ({ahead} ahead)", "impact_mins": round(ahead * avg, 1)})
    if delay >= 0.5:
        factors.append({"key": "doctor_delay", "factor": "Doctor Delay", "impact_mins": round(delay, 1)})

    factors.sort(key=lambda item: abs(item["impact_mins"]), reverse=True)
    return factors
