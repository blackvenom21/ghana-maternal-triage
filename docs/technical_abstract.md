# Technical Abstract: Closing the English-Keyword Shortcut in Safety-Critical Code-Mixed Maternal Triage for Ghana

**Challenge Track:** Healthcare — Ghana AI Summit & Awards 2027 Innovation Challenge
**Languages:** English, Twi-English (Akan), Ewe-English
**Code & Reproducibility:** `ghana-maternal-triage` (GitHub)

---

## 1. Problem Statement & Objectives
Timely recognition of obstetric danger signs—such as hemorrhage, preeclampsia, and reduced fetal movement—is critical to reducing preventable maternal mortality in Ghana. However, expectant mothers frequently communicate symptoms in **code-mixed or local Ghanaian languages** (Twi, Ewe), where off-the-shelf language models and naive classifiers exhibit two dangerous failure modes: **(1) uncalibrated overconfidence** on ambiguous symptoms, and **(2) silent false negatives** on local-language phrasing lacking English clinical keywords.

This project builds and rigorously evaluates a **safety-critical, calibrated maternal triage and facility-routing system** designed specifically for the Ghanaian context. Rather than optimizing solely for headline benchmark accuracy, our objectives are to:
1. Audit and remediate label noise and cross-language leakage in public Ghanaian maternal Q&A corpora.
2. Quantify the **English-keyword shortcut** failure mode in neural models trained on public code-mixed datasets.
3. Combine **temperature-scaled conformal prediction**, a **transparent Twi/Ewe/English obstetric red-flag guard**, and a **tier-aware Ghana Health Facilities router** so uncertain or critical cases escalate safely to appropriate care.

## 2. Datasets & Rigorous Data Audit
We integrate two Ghanaian data sources:
1. **Ghana Maternal Health Q&A Corpus (English, Twi-English, Ewe-English):** 20,000 parallel rows per language aligned strictly on `id` (`Q00001`–`Q20000`), grounded in WHO and Ghana Health Service maternal guidance.
2. **Ghana Health Facilities Registry (`health-facilities-gh.csv`):** 3,756 geolocated facilities across 10 regions (compared against an OpenStreetMap-derived Hugging Face subset of 2,168 rows, which had 24.2% missing coordinates and predominantly pharmacies).

**Critical Data-Quality Audit Findings:** Programmatic auditing revealed severe synthetic artifacts in the raw Q&A metadata that would silently corrupt naive training pipelines:
- Raw `urgency` labels were copied 1-to-1 from `setting` using round quotas (`routine=8,000`, `moderate=5,000`, `urgent=4,000`, `emergency=3,000`). **766 of 1,834 `danger_signs` questions** were mislabeled as `routine`, while routine lifestyle questions (e.g., *"Can I work on my farm during pregnancy?"*) were labeled `emergency`.
- Only **701 unique answers** appeared across 20,000 rows (`19,299` exact duplicates), alongside **1,489** placeholder stubs (e.g., `"Ultrasound question 0"`) and short fragments (`<25` chars).
- Because all three language splits share exact `id`s, naive per-language splitting causes 100% cross-language leakage.

**Remediation:** Our reproducible script (`src/prepare_datasets.py`) removes 1,489 placeholder/short stubs (leaving **18,511** aligned rows across **693** unique answers), applies transparent WHO/GHS danger-sign rules to generate **silver** urgency tiers (`routine`: 9,658; `urgent`: 7,862; `emergency`: 991, with 6,379 borderline rows flagged), and constructs a **zero-leakage `id`-grouped stratified split** (`train`: 12,958; `val`: 2,777; `test`: 2,776; **0 ID overlap**). We also export a **120-row stratified clinician validation sheet** (`clinical_review_sample.csv`) for midwife review. For routing, we retain **3,496** geolocated clinical facilities mapped into three tiers (`hospital_comprehensive`: 369; `clinic_maternity`: 2,480; `chps_primary`: 647) and exclude **67** non-maternal specialty clinics (e.g., dental, eye, ENT, lab) mislabeled as `"Hospital"`.

## 3. Methodology: 3-Layer Hybrid Safety Architecture
1. **Baseline & Multilingual Transformer Models:** We benchmark a fast CPU baseline (**word 1–2 + char 3–5 TF-IDF + class-balanced Logistic Regression**) against a fine-tuned African multilingual transformer (**`Davlan/afro-xlmr-mini`**) trained with **safety-weighted cross-entropy** (`routine=1.0`, `urgent=1.5`, `emergency=4.0`) on GPU.
2. **Calibration & Split Conformal Safety Gate:** We fit **temperature scaling** on validation logits to minimize negative log-likelihood and apply **split conformal prediction** ($\alpha = 0.02$, $\hat{q}=0.9674$) to produce statistically grounded prediction sets. When uncertainty produces a multi-label set, our escalation policy selects the **highest urgency tier** in the set.
3. **Deterministic Local-Language Red-Flag Guard & Tier-Aware Router:** To protect against out-of-distribution local phrasing, a strictly monotonic regex guard checks for clinician-reviewable Twi, Ewe, and English obstetric danger signs (`mogya`, `ʋu`, `tipae`, `biribiri`, `dɔme le vevem`, etc.), escalating emergencies without ever downgrading neural predictions. Confirmed emergencies route via Haversine distance strictly to **Tier 3 hospitals**.

## 4. Preliminary Results & Core Discovery

| Model | Lang | Accuracy | Macro-F1 | Emergency Recall (Raw → Gated) | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TF-IDF + LogReg (`T=0.5277`) | English | `0.9777` | `0.9702` | `0.9662` → `0.9662` | `0.0047` |
| TF-IDF + LogReg (`T=0.5277`) | Twi-EN | `0.9766` | `0.9684` | `0.9595` → `0.9662` | `0.0041` |
| TF-IDF + LogReg (`T=0.5277`) | Ewe-EN | `0.9780` | `0.9723` | `0.9595` → `0.9662` | `0.0039` |
| `AfroXLMR-mini` (`T=0.7697`) | English | `0.9640` | `0.9599` | `0.9257` → `0.9324` | `0.0044` |
| `AfroXLMR-mini` (`T=0.7697`) | Twi-EN | `0.9550` | `0.9464` | `0.9189` → `0.9257` | `0.0087` |
| `AfroXLMR-mini` (`T=0.7697`) | Ewe-EN | `0.9571` | `0.9529` | `0.9189` → `0.9257` | `0.0065` |

**Key Safety Finding (The English-Keyword Shortcut):** Although `AfroXLMR-mini` exhibits strong in-distribution accuracy and tight calibration (`ECE = 0.0044–0.0087`), it **missed 4/4 (100%) of colloquial Twi and Ewe emergencies** lacking English medical keywords—predicting `routine` at **96.4% confidence** on Twi severe headache/blurred vision (`P(emergency)=0.007`) and **97.3% confidence** on Ewe heavy bleeding (`P(emergency)=0.008`). Adding our deterministic **Twi/Ewe Red-Flag Guard** raised emergency probe recall from **`0/4` to `4/4` (100%)** with **0 false-positive red-flag triggers** on routine probes.

## 5. Impact, Limitations & Next Steps
This prototype highlights a critical lesson for African healthcare AI: **high benchmark scores on code-mixed datasets can conceal catastrophic local-language safety failures**. By pairing calibrated uncertainty estimation with a transparent local-language safety guard and tier-aware facility routing across 3,496 Ghanaian facilities (e.g., routing central Kumasi emergencies to Maternal and Child Health Hospital at 0.53 km and Komfo Anokye Teaching Hospital at 1.15 km), the system provides a lightweight, auditable blueprint suitable for low-bandwidth mobile or WhatsApp triage support.

**Limitations & Clinical Validation Plan:** Current Q&A evaluations use keyword-derived silver labels and repeated answer templates (693 unique answers), and the Twi/Ewe red-flag lexicon is an unvalidated research prototype. Prior to the Summit Showcase, we plan to complete clinician review of the 120-row gold test sheet (`clinical_review_sample.csv`), expand local-language data augmentation, and package the end-to-end pipeline into an interactive live demo.
