"""
Evaluate the SafeRx prescription scanner on labelled images.

    python scripts/eval_rx_scanner.py --dir eval/rx_scanner          # needs GEMINI_API_KEY

Folder layout:
    eval/rx_scanner/labels.json      [{"file": "rx_001.jpg", "items": [{drug_name, strength, dose, route,
                                                                         frequency_per_day, duration_days}, ...]}]
    eval/rx_scanner/rx_001.jpg ...   photos of prescriptions (synthetic or de-identified only)

Reports
  - per-field accuracy (drug_name, strength, dose, route, frequency, duration)
  - missed / extra medicine lines
  - gate quality: of the WRONG fields, how many the 90% gate flagged (catch rate), and how many
    correct fields it flagged unnecessarily (extra doctor work)
  - writes eval/rx_scanner/results.json for the model card
"""
import argparse
import json
import mimetypes
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import OCR_CONFIDENCE_THRESHOLD  # noqa: E402
from services import rx_safety  # noqa: E402

FIELDS = {"drug_name": "drug_name", "strength": "strength", "dose": "dose", "route": "route",
          "frequency": "frequency_per_day", "duration": "duration_days"}


def norm(field: str, v) -> str:
    s = str(v if v is not None else "").strip().lower()
    if field in ("strength", "dose"):
        s = re.sub(r"\s+", "", s)
    return s


def match_items(truth, pred):
    """Pair each true line with the predicted line whose drug name matches best (else by order)."""
    pairs, used = [], set()
    for t in truth:
        best = None
        for j, p in enumerate(pred):
            if j not in used and norm("drug_name", p.get("drug_name"))[:4] == norm("drug_name", t.get("drug_name"))[:4]:
                best = j
                break
        if best is None:
            best = next((j for j in range(len(pred)) if j not in used), None)
        if best is not None:
            used.add(best)
        pairs.append((t, pred[best] if best is not None else None))
    extra = len(pred) - len(used)
    return pairs, extra


def main(folder: Path) -> None:
    labels = json.loads((folder / "labels.json").read_text())
    stats = {f: {"total": 0, "correct": 0} for f in FIELDS}
    gate = {"wrong": 0, "wrong_flagged": 0, "right": 0, "right_flagged": 0}
    missed = extra = scanned = failed = 0
    t0 = time.time()
    for case in labels:
        img = folder / case["file"]
        try:
            pred = rx_safety.scan_image(img.read_bytes(), mimetypes.guess_type(img.name)[0] or "image/jpeg")
            norm_pred = rx_safety._confidence_gate_node({"raw_items": pred, "safety_flags": []})["normalized_items"]
        except Exception as exc:
            print(f"{case['file']}: scanner failed: {exc}")
            failed += 1
            continue
        scanned += 1
        pairs, ex = match_items(case["items"], norm_pred)
        extra += ex
        for t, p in pairs:
            if p is None:
                missed += 1
                continue
            for f, key in FIELDS.items():
                ok = norm(f, t.get(key)) == norm(f, p.get(key))
                stats[f]["total"] += 1
                stats[f]["correct"] += int(ok)
                flagged = f in (p.get("uncertain_fields") or [])
                gate["wrong" if not ok else "right"] += 1
                gate[("wrong" if not ok else "right") + "_flagged"] += int(flagged)
    result = {
        "images": len(labels), "scanned": scanned, "scanner_failures": failed,
        "seconds": round(time.time() - t0, 1), "threshold": OCR_CONFIDENCE_THRESHOLD,
        "per_field_accuracy_pct": {f: (round(100 * s["correct"] / s["total"], 1) if s["total"] else None) for f, s in stats.items()},
        "missed_lines": missed, "extra_lines": extra,
        "gate_catch_rate_pct": round(100 * gate["wrong_flagged"] / gate["wrong"], 1) if gate["wrong"] else None,
        "gate_false_alarm_pct": round(100 * gate["right_flagged"] / gate["right"], 1) if gate["right"] else None,
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "eval" / "rx_scanner"))
    main(Path(ap.parse_args().dir))
