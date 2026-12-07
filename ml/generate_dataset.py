"""
Realistic SYNTHETIC queue dataset generator (bank + hospital profiles).

    python ml/generate_dataset.py                 # 365 days -> ml/data/smart_queue_dataset.csv
    python ml/generate_dataset.py --days 540 --seed 7

Realism included:
  - hourly rush curve (morning ramp, lunch peak, evening drop)
  - day-of-week effect (Monday/Friday busy, Saturday light, Sunday closed)
  - month-end / salary-day surge
  - different service types with different durations
  - 3-7 counters per day, staggered lunch breaks, random counter breakdowns
  - FIFO token order, each token gets the first counter that becomes free

Columns: queue_id, token_number, service_type, arrival_time, service_start,
         service_end, counter_id
"""
import argparse
import numpy as np
import pandas as pd

HOUR_SHAPE = {8: .55, 9: .70, 10: .90, 11: 1.10, 12: 1.20, 13: 1.00,
              14: .85, 15: .70, 16: .55}
DOW = {0: 1.15, 1: 1.0, 2: .95, 3: 1.0, 4: 1.20, 5: .60, 6: 0.0}

# service type: (probability, median minutes, lognormal sigma)
PROFILES = {
    "bank_main": dict(open=9, close=17, base=0.92, counters=(5, 7),
                      svc={"cash": (.55, 2.5, .40), "transfer": (.25, 4.0, .40),
                           "account": (.12, 9.0, .35), "complaint": (.08, 6.0, .50)}),
    "bank_branch": dict(open=9, close=16, base=0.52, counters=(3, 4),
                        svc={"cash": (.60, 2.5, .40), "transfer": (.25, 4.0, .40),
                             "account": (.10, 9.0, .35), "complaint": (.05, 6.0, .50)}),
    "hospital_opd": dict(open=8, close=14, base=0.40, counters=(4, 6),
                         svc={"consult": (.70, 7.0, .45), "followup": (.20, 4.0, .40),
                              "procedure": (.10, 14.0, .40)}),
}


def simulate_queue(qid, p, days, rng, start):
    rows = []
    kinds = list(p["svc"])
    probs = np.array([p["svc"][k][0] for k in kinds])
    probs /= probs.sum()
    for d in range(days):
        day = start + pd.Timedelta(days=d)
        mult = DOW[day.weekday()]
        if mult == 0:
            continue
        if day.day >= 28 or day.day <= 2:
            mult *= 1.15                                  # salary / month-end
        mult *= rng.normal(1.0, 0.08)                     # day-to-day noise
        n = int(rng.integers(p["counters"][0], p["counters"][1] + 1))

        # breaks: each counter takes a 20-30 min lunch, staggered
        breaks = []
        for c in range(n):
            a = 12 * 60 + rng.integers(0, 120)
            breaks.append([(a, a + rng.integers(20, 31))])
        if rng.random() < 0.05:                           # random breakdown
            c = int(rng.integers(0, n))
            a = p["open"] * 60 + rng.integers(60, 300)
            breaks[c].append((a, a + 60))

        free = [p["open"] * 60.0] * n
        t, num = p["open"] * 60.0, 0
        while True:
            hour = int(t // 60)
            if hour >= p["close"]:
                break
            lam = max(p["base"] * HOUR_SHAPE.get(hour, .5) * mult, 0.05)
            t += rng.exponential(1 / lam)
            if t >= p["close"] * 60:
                break
            best = None
            for c in range(n):
                s = max(t, free[c])
                for a, b in breaks[c]:
                    if a <= s < b:
                        s = float(b)
                if best is None or s < best[0]:
                    best = (s, c)
            s, c = best
            kind = kinds[rng.choice(len(kinds), p=probs)]
            _, med, sig = p["svc"][kind]
            dur = float(np.clip(rng.lognormal(np.log(med), sig), 0.5, 45))
            free[c] = s + dur
            num += 1
            rows.append((qid, num, kind,
                         day + pd.Timedelta(minutes=t),
                         day + pd.Timedelta(minutes=s),
                         day + pd.Timedelta(minutes=s + dur), f"C{c + 1}"))
    return rows


def main(days, seed, out):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01")
    rows = []
    for qid, p in PROFILES.items():
        rows += simulate_queue(qid, p, days, rng, start)
    df = pd.DataFrame(rows, columns=["queue_id", "token_number", "service_type",
                                     "arrival_time", "service_start",
                                     "service_end", "counter_id"])
    df = df.sort_values("arrival_time").reset_index(drop=True)
    for c in ("arrival_time", "service_start", "service_end"):
        df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(out, index=False)

    w = (pd.to_datetime(df.service_start) - pd.to_datetime(df.arrival_time)
         ).dt.total_seconds() / 60
    print(f"Saved {out}: {len(df):,} rows, {df.queue_id.nunique()} queues")
    print(f"Wait min -> mean {w.mean():.1f} | median {w.median():.1f} | "
          f"p95 {w.quantile(.95):.1f} | max {w.max():.1f}")
    print(df.groupby("queue_id").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(__import__("pathlib").Path(__file__).resolve().parent / "data" / "smart_queue_dataset.csv"))
    a = ap.parse_args()
    main(a.days, a.seed, a.out)
