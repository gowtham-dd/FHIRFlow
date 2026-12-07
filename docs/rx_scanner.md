# Prescription Scanner — How It Works and How It's Measured (PSID-02)

## Flow

```
Photo (doctor visit "Scan & check" / pharmacist upload)
  → Gemini multimodal (GEMINI_OCR_MODEL) returns JSON lines + per-field confidence
  → parse_extraction(): validate JSON, drop lines without a drug name,
                        clamp confidence to 0–1, missing confidence = 0 (must be confirmed)
  → 90% per-field gate: any field < 0.90 → PRESCRIBER_CONFIRMATION_REQUIRED
  → Knowledge-base resolution: exact match, or FUZZY_NAME_MATCH (prescriber must confirm)
  → Deterministic safety rules (registry allergies, medicines, age, weight)
  → Prescriber confirms → pharmacist verifies → dispensed
```

## Safety changes in this version

| Before | Now |
|---|---|
| A misspelt drug name ("Augmenten") was silently matched to the closest catalogue name | `FUZZY_NAME_MATCH` flag; the prescription stops at prescriber confirmation (look-alike names are a known error source) |
| Gemini's JSON was taken as-is; a missing confidence was treated as 100% | Validated; missing or invalid confidence = 0%, so the field must be confirmed |
| No API key or an unreadable photo produced a fake "Unknown-Handwritten-Rx" item | HTTP 503 with a clear message to enter the items manually; nothing is invented |
| Corrections were lost | Every human correction of a scanned field is stored in `rx_scanner_feedback` |

## Measuring accuracy

**1. Before deployment: labelled test set.**
`python scripts/eval_rx_scanner.py --dir eval/rx_scanner`
- Put 20–30 prescription photos (synthetic or de-identified) and `labels.json` in the folder. The format is in `labels.example.json`.
- Reports per-field accuracy, missed and extra lines, the **gate catch rate** (share of wrong fields that the 90% gate flagged) and the **false-alarm rate** (correct fields flagged anyway, i.e. extra work for doctors). Writes `results.json`.

**2. In production: from corrections.** `GET /api/saferx/scanner-metrics`, also shown on `/pharmacist`.
- Field accuracy = scanned fields a reviewer did not change.
- **"Wrong when ≥90% sure"** is the key number. If it is high, the gate is letting errors through, and the threshold (`FHIRFLOW_OCR_CONFIDENCE_THRESHOLD`) must be raised.

## Current status

- **Not measured yet.** No labelled images exist in the repo, and no `GEMINI_API_KEY` is configured in this environment. The pipeline, validation, gate, safety rules and correction metrics are tested with mocked output (`tests/test_ai_wiring.py`).
- **Gemini's confidence scores aren't calibrated.** The model reports them itself; treat them as unproven until the evaluation shows the gate catch rate.

## Still to do

1. Collect and label 20–30 prescriptions, run the evaluation, and report the numbers in the pitch.
2. Blur the patient's name and phone in the photo before sending it to Gemini. Only text is anonymized today.
3. Use Gemini's structured output (JSON schema) instead of regex extraction.
4. Show the scanned image next to the extracted fields in the review screen.
5. Expand the knowledge base: unresolved drugs are flagged, but most real brands are not in the 137-entry catalogue.
