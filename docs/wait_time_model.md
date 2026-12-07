# Model Card — OPD Wait-Time Prediction (PSID-01)

| | |
|---|---|
| **Active model** | **Ridge regression** (`wait-ridge-202612071603`) |
| **Predicts** | Minutes from a patient's arrival to the start of their consultation |
| **Files** | `models/wait_model.joblib` (model + Ridge fallback + card), `models/wait_model_card.json` (all metrics) |
| **Trained by** | `python ml/train_wait_model.py` (scikit-learn 1.9.0) |
| **Used by** | `services/wait_model.py` → `predict_wait_minutes()` in `services/opd_service.py` |
| **Shown in** | Reception `/opd` (model card), patient token screen, `GET /api/opd/model-card` |

## Data

- **Source:** `ml/data/smart_queue_dataset.csv`, produced by `ml/generate_dataset.py` (not committed; regenerate it). ⚠️ **Synthetic.** The simulation includes a morning ramp and lunch peak, day-of-week effects, month-end surges, 4–6 counters, staggered breaks and random breakdowns.
- **Rows used:** only `queue_id == "hospital_opd"`: **40,973 visits over 313 days**. The 185,716 bank rows are excluded because they behave differently.
- **Target:** average wait 4.6 min. **61% of patients wait zero minutes** and 22% wait more than 5 minutes.
- **Split by date:** train on 1 Jan – 20 Oct 2025, test on 20 Oct – 31 Dec 2025. The test period is never seen during training.

## Inputs (only what is known when the patient arrives)

| Input | Meaning |
|---|---|
| `ahead_per_server` | People who arrived earlier and haven't started, divided by open doctors/counters |
| `busy_ratio` | Share of open doctors/counters busy at that moment |
| `avg_service_recent` | Average duration of the last 10 consultations that **finished before** the arrival |
| `load` | `ahead_per_server × avg_service_recent` (the basic queueing estimate) |
| `hour`, `weekday` | Time effects |

**Information leaks removed from the first version of the script** (each made accuracy look better than it would be in real use):
1. The recent average consult time included consultations that hadn't finished yet. Now only finished ones count.
2. Open counters were counted over the whole hour. Now only counters seen in the last 30 minutes, or busy now, count.
3. People ahead were counted across all queues, including the bank queues. Now one queue only, divided per server, so the same model applies to **one doctor's queue** in the app.

## Results on the held-out period (20 Oct – 31 Dec 2025)

| Model | Avg error | Avg error, patients who waited >5 min | RMSE | R² | Within ±5 min | Within ±10 min |
|---|---|---|---|---|---|---|
| Baseline formula (previous app logic) | 1.37 min | 5.87 min | 3.58 | 0.886 | 92.0% | 96.8% |
| **Ridge (selected)** | 1.22 min | **3.85 min** | **2.34** | **0.951** | **94.8%** | **98.8%** |
| RandomForest | **1.15 min** | 4.18 min | 2.64 | 0.938 | 94.3% | 98.3% |
| HistGradientBoosting (LightGBM-style) | 1.19 min | 4.37 min | 2.77 | 0.932 | 94.4% | 98.0% |

**Stability check on three other later periods** (avg error for patients who waited >5 min):

| Test period | Ridge | RandomForest | HistGradientBoosting |
|---|---|---|---|
| 2 Jul – 26 Aug 2025 | **4.23** | 5.21 | 5.16 |
| 26 Aug – 20 Oct 2025 | **3.51** | 3.70 | 3.66 |
| 20 Oct – 13 Dec 2025 | **3.90** | 4.20 | 4.40 |

## Why Ridge was chosen

1. **It is most accurate where accuracy matters.** For patients who actually waited, Ridge's error is **3.85 min, against 5.87 for the old formula (34% lower)** and 4.18–4.37 for the tree models. It wins on **all 3 later periods**, so this isn't a lucky split.
2. **The tree models' advantage was mostly leakage.** Before the leaks were removed, gradient boosting looked best (3.46 vs 3.89). With only honest inputs, the ranking reverses. RandomForest still has the lowest overall error (1.15), but only because it predicts zero waits slightly better, and those are the easy cases.
3. **It keeps working for long queues.** The longest queue in training was 7 people per doctor. Real single-doctor OPD queues reach 20–30. Tree models can't predict beyond the range they were trained on; their estimates stop growing. Ridge grows roughly linearly (about 9 min per person ahead for a 9-minute doctor), which matches how a queue behaves.
4. **It's explainable and cheap.** Trains in 0.02 s, the file is about 4 KB, and the effect of each input can be stated plainly ("each extra person ahead adds about X minutes"). That's useful for staff trust and for judges.
5. **The selection was automatic.** `ml/train_wait_model.py` ranks the candidates on the held-out error for patients who waited. It saves nothing if no model beats the formula, and it saves a Ridge fallback for long queues if a tree model ever wins on future data.

## How the app uses it

```
wait = max(model(people_ahead, doctor_busy, doctor_avg_consult, hour, weekday),
           time_left_for_patient_now_with_doctor)
       + doctor_reported_delay
```

- Each doctor is one server (`ahead_per_server` = people ahead for that doctor).
- If the model file is missing or can't be loaded (e.g. a scikit-learn version mismatch), the app falls back to the original formula, and the source is reported as `baseline_formula`.
- When the app starts, the active model is recorded in `opd_model_versions` with its test RMSE and errors.

## Limitations

- **Trained on synthetic data.** These numbers show the pipeline works and the inputs are sound; they are **not** real-world accuracy. Retrain on a hospital's own history (`/api/connector/v1/visits/csv`) before making accuracy claims.
- The dataset is a **shared-counter** queue (any free counter takes the next person). OPD queues are per doctor; the per-server inputs bridge this, but real per-doctor data is needed to confirm it.
- It doesn't model no-shows, emergencies jumping the queue, or the order of booked slots; the app handles slot order separately.
- Retraining is offline (run the script, then restart the backend). Scheduled retraining with automatic promotion is not built yet.

## Retrain

```bash
python ml/generate_dataset.py                    # writes ml/data/smart_queue_dataset.csv (or use real data)
python ml/train_wait_model.py --csv ml/data/smart_queue_dataset.csv --queue hospital_opd
# restart the backend → the new version appears in /api/opd/model-card
```
