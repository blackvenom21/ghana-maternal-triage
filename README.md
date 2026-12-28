# Safety-Critical Code-Mixed Maternal Triage for Ghana

**Ghana AI Summit & Awards 2027 — Innovation Challenge (Healthcare)**

A reproducible, safety-first maternal health triage and facility-routing system built for **English, Twi-English, and Ewe-English** queries using Ghanaian datasets.

## Why This Matters (Our Key Safety Finding)
Public code-mixed Ghanaian maternal health datasets preserve English medical danger terms inside Twi/Ewe sentences. As a result, a fine-tuned African multilingual transformer (`Davlan/afro-xlmr-mini`) achieves **95.5%+ accuracy** and ultra-low calibration error (`ECE = 0.0044–0.0087`) on benchmark splits—yet **misses 4/4 (100%) of colloquial Twi/Ewe emergencies** when English medical keywords are removed:

| Probe (No English Keywords) | Expected | AfroXLMR-mini Only | Hybrid (Guard + Conformal) |
| :--- | :---: | :---: | :---: |
| `twi_bleeding` | `emergency` | `urgent` (`P=0.007`) | **`emergency`** |
| `twi_headache` | `emergency` | `routine` (`96.4%`) | **`emergency`** |
| `twi_no_movement` | `emergency` | `routine` | **`emergency`** |
| `ewe_bleeding` | `emergency` | `routine` (`97.3%`) | **`emergency`** |

Our **3-layer hybrid safety architecture** closes this shortcut gap:
1. **Deterministic Twi/Ewe/English Obstetric Red-Flag Guard** (`src/triage/local_red_flag_guard.py`) — monotonic safety override; raises colloquial emergency probe recall from **0/4 → 4/4** with **0 false-alarm rule triggers** on routine probes.
2. **Calibrated Multilingual Triage + Split Conformal Prediction** (`notebooks/02_afroxlmr_conformal_triage.ipynb`) — outputs statistically grounded prediction sets ($\alpha=0.02$) and escalates uncertain cases upward instead of guessing.
3. **Tier-Aware Ghana Facility Router** (`src/routing/facility_router.py`) — maps emergencies to the nearest **Tier 3 hospital** across **3,496** geolocated clinical facilities (filtering out **67** non-maternal specialty clinics such as dental/eye/ENT mistakenly typed as `"Hospital"`).

## Benchmark Summary (Zero-Leakage `id`-Grouped Splits)
Splits: `train=12,958` | `val=2,777` | `test=2,776` (0 ID overlap across languages).

| Model | Lang | Accuracy | Macro-F1 | Emergency Recall (Raw → Gated) | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Balanced LogReg (`T=0.5277`) | English | `0.9777` | `0.9702` | `0.9662` → `0.9662` | `0.0047` |
| TF-IDF + Balanced LogReg (`T=0.5277`) | Twi-EN | `0.9766` | `0.9684` | `0.9595` → `0.9662` | `0.0041` |
| TF-IDF + Balanced LogReg (`T=0.5277`) | Ewe-EN | `0.9780` | `0.9723` | `0.9595` → `0.9662` | `0.0039` |
| `Davlan/afro-xlmr-mini` (`T=0.7697`) | English | `0.9640` | `0.9599` | `0.9257` → `0.9324` | `0.0044` |
| `Davlan/afro-xlmr-mini` (`T=0.7697`) | Twi-EN | `0.9550` | `0.9464` | `0.9189` → `0.9257` | `0.0087` |
| `Davlan/afro-xlmr-mini` (`T=0.7697`) | Ewe-EN | `0.9571` | `0.9529` | `0.9189` → `0.9257` | `0.0065` |

> **Important Note:** In-distribution scores reflect performance on WHO/GHS-derived *silver* urgency labels after auditing and cleaning raw dataset noise. Real-world clinical deployment requires clinician review (`data/processed/clinical_review_sample.csv`) and fluent Twi/Ewe midwife validation.

## Repository Structure
```text
ghana-maternal-triage/
├── data/processed/        # Cleaned splits, 120-row clinical review sheet, 3,496 facilities
├── docs/                  # Metrics JSONs & technical abstract
├── notebooks/             # 02_afroxlmr_conformal_triage.ipynb (Colab/Kaggle GPU)
├── src/
│   ├── prepare_datasets.py
│   ├── triage/
│   │   ├── baseline_benchmark.py
│   │   └── local_red_flag_guard.py
│   └── routing/
│       └── facility_router.py
└── README.md
```

## Quick Start (Reproduce Everything)
```bash
# 1. Clean raw Kaggle zips, relabel silver urgency, and build zero-leakage splits
python src/prepare_datasets.py --raw_dir data/raw --out_dir data/processed

# 2. Run CPU TF-IDF + temperature calibration baseline
python src/triage/baseline_benchmark.py --data_dir data/processed --out_path docs/baseline_metrics.json

# 3. Test hybrid Twi/Ewe/EN obstetric red-flag guard (0/4 -> 4/4 probe recall)
python src/triage/local_red_flag_guard.py

# 4. Route an emergency in Kumasi to the nearest Tier 3 hospital
python src/routing/facility_router.py --city kumasi --urgency emergency --top_k 4
```

## Data Sources
- Ghana Maternal Health Q&A Datasets (English, Twi-English, Ewe-English) — Kaggle (`ghanaairesnet`)
- Ghana Health Facilities Dataset — Kaggle (`citizen-ds-ghana/health-facilities-gh`)
- Disclaimer: Research and educational prototype only; not a substitute for professional medical care.
