"""
FHIRFlow PSID-01 — OPD waiting-time model: train, compare, select, save.

    python ml/train_wait_model.py                               # ml/data/smart_queue_dataset.csv, hospital_opd rows
    python ml/train_wait_model.py --csv real_visits.csv --queue hospital_opd

Input columns: queue_id (optional), arrival_time, service_start, service_end, counter_id (optional)

What this script does
1. Keeps only the OPD queue (bank queues behave differently and must not be mixed in).
2. Builds features using ONLY information known at the moment the patient arrives (no leakage):
     tokens_ahead        people who arrived earlier and have not started service
     busy_servers        servers (doctors/counters) serving someone right now
     open_servers        servers seen working in the last 30 min (or busy now), min 1
     avg_service_recent  mean duration of the last 10 services that FINISHED before arrival
     ahead_per_server    tokens_ahead / open_servers   (lets one model serve a 1-doctor queue)
     load                ahead_per_server * avg_service_recent   (the queueing "physics")
     hour, weekday
3. Splits by DATE (train on earlier days, test on later days).
4. Trains the baseline formula, Ridge, RandomForest and HistGradientBoosting (LightGBM-style),
   ranks them on MAE for patients who actually waited (> 5 min), and saves the winner plus a
   Ridge fallback (used when a queue is longer than anything seen in training: trees cannot
   extrapolate, a linear model can).
5. Writes models/wait_model.joblib and models/wait_model_card.json (all metrics + reasons).
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["ahead_per_server", "busy_ratio", "avg_service_recent", "load", "hour", "weekday"]
BUSY_THRESHOLD_MIN = 5.0
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "models"
DEFAULT_CSV = ROOT / "ml" / "data" / "smart_queue_dataset.csv"


# ------------------------------------------------------------------ features (no leakage)
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("arrival_time", "service_start", "service_end"):
        df[c] = pd.to_datetime(df[c])
    df = df.sort_values("arrival_time").reset_index(drop=True)
    df["wait_min"] = (df.service_start - df.arrival_time).dt.total_seconds() / 60
    df["service_min"] = (df.service_end - df.service_start).dt.total_seconds() / 60
    df = df[(df.wait_min >= 0) & (df.service_min > 0)].reset_index(drop=True)
    df["date"] = df.arrival_time.dt.date
    if "counter_id" not in df.columns:
        df["counter_id"] = "C1"
    parts = [_day_features(g) for _, g in df.groupby("date", sort=True)]
    out = pd.concat(parts, ignore_index=True)

    # avg of the last 10 services that ENDED before this arrival (across days, past only)
    ends = out.sort_values("service_end")
    end_ns = ends.service_end.values.astype("int64")
    svc_cum = np.concatenate([[0.0], np.cumsum(ends.service_min.values)])
    k = np.searchsorted(end_ns, out.arrival_time.values.astype("int64"), side="right")
    lo = np.maximum(k - 10, 0)
    n = k - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = (svc_cum[k] - svc_cum[lo]) / n
    out["avg_service_recent"] = np.where(n > 0, avg, np.nan)
    out["avg_service_recent"] = out["avg_service_recent"].fillna(out.service_min.median())

    out["ahead_per_server"] = out.tokens_ahead / out.open_servers
    out["busy_ratio"] = (out.busy_servers / out.open_servers).clip(0, 1)
    out["load"] = out.ahead_per_server * out.avg_service_recent
    out["hour"] = out.arrival_time.dt.hour
    out["weekday"] = out.arrival_time.dt.weekday
    return out.sort_values("arrival_time").reset_index(drop=True)


def _day_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("arrival_time").reset_index(drop=True)
    arr = g.arrival_time.values.astype("int64")
    st = g.service_start.values.astype("int64")
    en = g.service_end.values.astype("int64")
    window = np.int64(30 * 60 * 1_000_000_000)
    ahead, busy, open_ = [], [], []
    counters = g.counter_id.values
    for i, a in enumerate(arr):
        ahead.append(int(np.sum((arr[:i] < a) & (st[:i] > a))))          # arrived earlier, not started
        busy_mask = (st <= a) & (en > a)                                  # in service right now
        busy.append(int(busy_mask.sum()))
        recent = (st <= a) & (st >= a - window)                           # started in the last 30 min
        open_.append(max(1, len(set(counters[recent | busy_mask]))))
    g["tokens_ahead"] = ahead
    g["busy_servers"] = busy
    g["open_servers"] = open_
    return g


# ------------------------------------------------------------------ evaluation
def metrics(y: pd.Series, p: np.ndarray) -> dict:
    p = np.clip(p, 0, None)
    busy = (y > BUSY_THRESHOLD_MIN).values
    return {
        "mae_min": round(float(mean_absolute_error(y, p)), 3),
        "rmse_min": round(float(mean_squared_error(y, p) ** 0.5), 3),
        "r2": round(float(r2_score(y, p)), 4),
        "mae_waited_over_5min": round(float(mean_absolute_error(y[busy], p[busy])), 3) if busy.any() else None,
        "within_5min_pct": round(float((np.abs(y - p) <= 5).mean() * 100), 2),
        "within_10min_pct": round(float((np.abs(y - p) <= 10).mean() * 100), 2),
    }


def main(csv: str, queue: str) -> None:
    raw = pd.read_csv(csv)
    if "queue_id" in raw.columns:
        print("Queues in file:", raw.queue_id.value_counts().to_dict())
        raw = raw[raw.queue_id == queue]
    if raw.empty:
        raise SystemExit(f"No rows for queue '{queue}'")
    t0 = time.time()
    df = build_features(raw)
    print(f"{queue}: {len(df):,} rows, {df.date.nunique()} days, features built in {time.time() - t0:.1f}s")
    w = df.wait_min
    print(f"wait: mean {w.mean():.2f} | median {w.median():.2f} | p90 {w.quantile(.9):.2f} | "
          f"zero-wait {(w < 0.1).mean():.0%} | >5 min {(w > 5).mean():.0%}")

    days = sorted(df.date.unique())
    cut_day = days[int(len(days) * 0.8)]
    tr, te = df[df.date < cut_day], df[df.date >= cut_day]
    print(f"train {len(tr):,} rows ({days[0]}..{cut_day}) | test {len(te):,} rows ({cut_day}..{days[-1]})\n")

    candidates = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42),
    }
    results = {"BaselineFormula": metrics(te.wait_min, te.load.values)}
    fitted = {}
    for name, model in candidates.items():
        s = time.time()
        model.fit(tr[FEATURES], tr.wait_min)
        results[name] = {**metrics(te.wait_min, model.predict(te[FEATURES])), "fit_seconds": round(time.time() - s, 2)}
        fitted[name] = model
    for name, m in results.items():
        print(f"{name:22s} MAE {m['mae_min']:5.2f} | MAE(waited>5m) {m['mae_waited_over_5min']:5.2f} | "
              f"R2 {m['r2']:.3f} | within±5m {m['within_5min_pct']:5.1f}% | within±10m {m['within_10min_pct']:5.1f}%")

    ranked = sorted(fitted, key=lambda n: (results[n]["mae_waited_over_5min"], results[n]["mae_min"]))
    best = ranked[0]
    base = results["BaselineFormula"]
    if results[best]["mae_waited_over_5min"] >= base["mae_waited_over_5min"]:
        raise SystemExit("No model beats the baseline formula; keeping the formula (nothing saved).")
    print(f"\nSelected: {best} (lowest error for patients who actually waited)")

    # Stability check: does the ranking hold on other future periods?
    rolling = []
    for frac in (0.5, 0.65, 0.8):
        a, b = days[int(len(days) * frac)], days[min(int(len(days) * (frac + 0.15)), len(days) - 1)]
        f_tr, f_te = df[df.date < a], df[(df.date >= a) & (df.date < b)]
        fold = {"test_period": [str(a), str(b)]}
        for name in candidates:
            m = candidates[name].__class__(**candidates[name].get_params()) if name != "Ridge" \
                else make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            m.fit(f_tr[FEATURES], f_tr.wait_min)
            r = metrics(f_te.wait_min, m.predict(f_te[FEATURES]))
            fold[name] = {"mae_min": r["mae_min"], "mae_waited_over_5min": r["mae_waited_over_5min"]}
        rolling.append(fold)
        print("fold", fold["test_period"], {n: fold[n]["mae_waited_over_5min"] for n in candidates})
    wins = sum(1 for f in rolling if min(candidates, key=lambda n: f[n]["mae_waited_over_5min"]) == best)

    # Refit on ALL data for deployment (selection was done on the held-out period)
    final = candidates[best].fit(df[FEATURES], df.wait_min)
    fallback = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(df[FEATURES], df.wait_min)
    q = df[FEATURES].quantile(0.995)
    version = f"wait-{best.lower()}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    card = {
        "version": version,
        "model": best,
        "fallback_model": "Ridge",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "data": {"file": Path(csv).name, "queue": queue, "synthetic": "smart_queue_dataset" in Path(csv).name,
                 "rows": int(len(df)), "days": int(len(days)),
                 "train_period": [str(days[0]), str(cut_day)], "test_period": [str(cut_day), str(days[-1])],
                 "wait_mean_min": round(float(w.mean()), 2), "zero_wait_share": round(float((w < 0.1).mean()), 3)},
        "features": FEATURES,
        "target": "minutes from arrival to service start",
        "selection_metric": f"MAE for patients who waited > {BUSY_THRESHOLD_MIN:g} min (held-out later dates)",
        "test_metrics": results,
        "ranking": ranked,
        "rolling_validation": rolling,
        "rolling_wins": f"{best} best on {wins} of {len(rolling)} later periods",
        "extrapolation_guard": {"max_ahead_per_server": float(q["ahead_per_server"]), "max_load": float(q["load"]),
                                "rule": "beyond the 99.5th percentile of training data the Ridge fallback is used"},
    }
    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "fallback": fallback, "features": FEATURES, "card": card}, OUT_DIR / "wait_model.joblib")
    (OUT_DIR / "wait_model_card.json").write_text(json.dumps(card, indent=2))
    print(f"Saved {OUT_DIR / 'wait_model.joblib'} and wait_model_card.json ({version})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--queue", default="hospital_opd")
    a = ap.parse_args()
    main(a.csv, a.queue)
