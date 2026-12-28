#!/usr/bin/env python3
"""
Reproducible data cleaning, clinical urgency relabeling, zero-leakage splitting,
and facility-router prep for the Ghana AI Summit 2027 Maternal Triage Challenge.

Outputs (written to --out_dir):
  - maternal_qa_clean_all.csv      : Aligned EN / Twi-EN / Ewe-EN cleaned corpus
  - maternal_qa_train.csv          : 70% stratified split (grouped by id)
  - maternal_qa_val.csv            : 15% stratified split (grouped by id)
  - maternal_qa_test.csv           : 15% stratified split (grouped by id)
  - clinical_review_sample.csv     : 120 stratified cases for midwife/clinician review
  - ghana_facilities_clean.csv     : Cleaned Ghana Health Facilities with routing tiers
  - data_audit_summary.json        : Exact metrics for README / technical abstract
"""

import argparse
import hashlib
import json
import os
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd


def read_qa_zip(zip_path: str, lang_tag: str) -> pd.DataFrame:
    """Read all batch_*.json files directly from a Kaggle maternal Q&A zip."""
    rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(
            n for n in zf.namelist()
            if n.endswith(".json") and "batch_" in os.path.basename(n)
        )
        for name in json_names:
            with zf.open(name) as fh:
                data = json.load(fh)
                if isinstance(data, dict):
                    data = next(v for v in data.values() if isinstance(v, list))
                rows.extend(data)

    records = []
    for r in rows:
        meta = r.get("metadata", {}) or {}
        records.append({
            "id": str(r.get("id", "")).strip(),
            f"question_{lang_tag}": str(r.get("question", "")).strip(),
            f"answer_{lang_tag}": str(r.get("answer", "")).strip(),
            f"raw_urgency_{lang_tag}": meta.get("urgency", ""),
            f"topic_{lang_tag}": meta.get("topic_english") or meta.get("topic", ""),
            f"stage_{lang_tag}": meta.get("pregnancy_stage_english") or meta.get("pregnancy_stage", ""),
            f"setting_{lang_tag}": meta.get("setting_english") or meta.get("setting", ""),
        })
    return pd.DataFrame(records)


def is_placeholder_question(text: str) -> bool:
    """Detect synthetic template stubs like 'Ultrasound question 0' or 'Danger sign 12'."""
    t = text.strip()
    if len(t) < 25:
        return True
    if re.search(r"\b(?:question|sign|symptom|topic|issue|tip|advice|concern|query)\s+\d+$", t, re.I):
        return True
    if re.search(r"\s\d+$", t):
        return True
    return False


# Transparent WHO / Ghana Health Service maternal danger-sign keywords.
# These produce *silver* labels that MUST be audited by a clinician on the test set.
EMERGENCY_PATTERNS = [
    r"\bheavy (?:vaginal )?bleed", r"\bbleeding (?:heavily|a lot|during pregnancy|after delivery|postpartum)",
    r"\bvaginal bleed", r"\bhaemorrhag", r"\bhemorrhag",
    r"\bconvuls", r"\bseizur", r"\bfit(?:s|ting)\b", r"\beclampsia",
    r"\bunconscious", r"\bpassed out\b", r"\bfaint(?:ed|ing)\b", r"\bnot breathing\b",
    r"\bdifficulty breathing\b", r"\bshort(?:ness)? of breath\b", r"\bcan'?t breathe\b",
    r"\bsevere (?:headache|abdominal pain|stomach pain|belly pain|chest pain)",
    r"\bblurred vision\b", r"\bseeing spots\b", r"\bswelling of (?:the )?(?:face|hands)",
    r"\bhigh fever\b", r"\bfever (?:above|over|>)\s*38", r"\bchills and fever\b",
    r"\bwater(?:s)? broke\b", r"\bleaking fluid\b", r"\bgush of fluid\b",
    r"\bbaby (?:is )?not moving\b", r"\bno fetal movement", r"\bstopped moving\b",
    r"\breduced fetal movement", r"\bfewer kicks\b", r"\bcord prolapse\b",
    r"\bplacenta\b.{0,20}\b(?:not come out|retained)",
    r"\bblue (?:lips|skin)\b", r"\bbaby not crying\b",
    r"\bsuicid", r"\bhurt (?:myself|my baby)\b", r"\bharm (?:myself|my baby)\b",
    r"\bimmediate(?:ly)? (?:go to|seek|medical|emergency|hospital)",
    r"\bcall (?:an )?ambulance\b", r"\bemergency\b",
]

URGENT_PATTERNS = [
    r"\bfever\b", r"\bvomiting\b.{0,20}\b(?:can'?t keep|persistent|severe|all day|blood)",
    r"\bsevere nausea\b", r"\bdizzy\b", r"\bdizziness\b", r"\bpale\b", r"\banemi", r"\banaemi",
    r"\bpain(?:ful)? urin", r"\bburning.{0,15}urin", r"\bfoul[- ]?smell",
    r"\bdischarge\b.{0,20}\b(?:green|yellow|blood|smell|itch)",
    r"\bblood pressure\b", r"\bhypertension\b", r"\bswollen (?:feet|ankles|legs|face|hands)",
    r"\bmalaria\b", r"\bdiarrh", r"\bdehydrat", r"\bcramp", r"\bcontraction",
    r"\binfection\b", r"\bmastitis\b", r"\bcracked.{0,15}nipple",
    r"\bpersistent\b", r"\bgetting worse\b", r"\bfall\b|\bfell\b|\bhit my (?:belly|stomach)",
    r"\bsee (?:a |your )?(?:doctor|midwife|nurse) (?:soon|today|promptly|within)",
    r"\bgo to the (?:clinic|health cent(?:er|re)|hospital)",
]

EMERGENCY_RE = re.compile("|".join(EMERGENCY_PATTERNS), re.I)
URGENT_RE = re.compile("|".join(URGENT_PATTERNS), re.I)


def relabel_urgency(question: str, answer: str, topic: str) -> tuple[str, bool, str]:
    """
    Assign clinically grounded silver urgency tier from EN question + answer text.
    Returns (tier, needs_clinical_review, reason).
    """
    q_em = bool(EMERGENCY_RE.search(question))
    a_em = bool(EMERGENCY_RE.search(answer))
    q_ur = bool(URGENT_RE.search(question))
    a_ur = bool(URGENT_RE.search(answer))
    is_danger_topic = topic in {"danger_signs", "high_risk", "high_risk_pregnancy"}

    # Distinguish informational ("What are the danger signs?") from active symptoms
    is_meta_info = bool(re.match(
        r"^(?:what (?:are|is)|list|tell me about|explain|how do i know|when should i|can you explain|why)",
        question.strip(), re.I
    ))

    if q_em and not is_meta_info:
        return "emergency", False, "active_emergency_symptom_in_question"
    if a_em and is_danger_topic and not is_meta_info:
        return "emergency", True, "danger_topic_with_emergency_answer"
    if q_em and is_meta_info:
        # Asking ABOUT danger signs is urgent/educational, flag for clinical review
        return "urgent", True, "informational_about_danger_signs"
    if q_ur and not is_meta_info:
        return "urgent", False, "active_urgent_symptom_in_question"
    if a_ur and not is_meta_info:
        return "urgent", True, "urgent_guidance_in_answer"
    if is_danger_topic:
        return "urgent", True, "danger_topic_default_escalation"
    return "routine", False, "routine_guidance"


def assign_facility_tier(ftype: str) -> tuple[int, str]:
    """Map Ghana Ministry of Health facility types to maternal care routing tiers."""
    t = str(ftype).strip().lower()
    if t in {"teaching hospital", "regional hospital", "district hospital", "hospital"}:
        return 3, "hospital_comprehensive"
    if t in {"polyclinic", "health centre", "clinic", "maternity home", "rch"}:
        return 2, "clinic_maternity"
    if t == "chps":
        return 1, "chps_primary"
    return 0, "exclude_non_clinical"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Load all 3 maternal Q&A zips directly
    df_en = read_qa_zip(os.path.join(args.raw_dir, "english.zip"), "en")
    df_twi = read_qa_zip(os.path.join(args.raw_dir, "twi-english.zip"), "twi")
    df_ewe = read_qa_zip(os.path.join(args.raw_dir, "ewe-english.zip"), "ewe")

    # 2. Align strictly by id
    df = df_en.merge(
        df_twi[["id", "question_twi"]], on="id", how="inner"
    ).merge(
        df_ewe[["id", "question_ewe"]], on="id", how="inner"
    )
    raw_count = len(df)

    # 3. Raw dataset audit metrics
    raw_answer_dups = int(df["answer_en"].duplicated().sum())
    placeholder_mask = df["question_en"].apply(is_placeholder_question)
    placeholder_count = int(placeholder_mask.sum())
    raw_urgency_topic_crosstab = (
        df[df["topic_en"] == "danger_signs"]["raw_urgency_en"].value_counts().to_dict()
    )

    # 4. Drop placeholder/short stubs
    df = df[~placeholder_mask].copy().reset_index(drop=True)

    # 5. Add answer cluster ID (for tracking exact repeated answers)
    df["answer_cluster_id"] = df["answer_en"].apply(
        lambda s: hashlib.md5(s.strip().lower().encode("utf-8")).hexdigest()[:10]
    )

    # 6. Clinically grounded silver relabeling
    relabeled = df.apply(
        lambda r: relabel_urgency(r["question_en"], r["answer_en"], r["topic_en"]),
        axis=1,
    )
    df["urgency_silver"] = [x[0] for x in relabeled]
    df["needs_clinical_review"] = [x[1] for x in relabeled]
    df["relabel_reason"] = [x[2] for x in relabeled]

    # 7. Zero-leakage stratified split strictly by `id` (70 / 15 / 15)
    df["split"] = ""
    for tier, group in df.groupby("urgency_silver"):
        idxs = group.index.to_numpy().copy()
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        df.loc[idxs[:n_train], "split"] = "train"
        df.loc[idxs[n_train:n_train + n_val], "split"] = "val"
        df.loc[idxs[n_train + n_val:], "split"] = "test"

    # Keep clean columns
    keep_cols = [
        "id", "split", "urgency_silver", "raw_urgency_en", "needs_clinical_review",
        "relabel_reason", "topic_en", "stage_en", "answer_cluster_id",
        "question_en", "question_twi", "question_ewe", "answer_en",
    ]
    clean_df = df[keep_cols].copy()

    # Save cleaned full + splits
    clean_df.to_csv(os.path.join(args.out_dir, "maternal_qa_clean_all.csv"), index=False)
    for sp in ("train", "val", "test"):
        clean_df[clean_df["split"] == sp].to_csv(
            os.path.join(args.out_dir, f"maternal_qa_{sp}.csv"), index=False
        )

    # 8. Build 120-row clinical validation sheet (prioritize test set + flagged edge cases)
    test_pool = clean_df[clean_df["split"] == "test"]
    sample_parts = []
    for tier, quota in [("emergency", 40), ("urgent", 40), ("routine", 40)]:
        sub = test_pool[test_pool["urgency_silver"] == tier]
        # Half flagged borderline, half clear (where available)
        n_take = min(quota, len(sub))
        flagged = sub[sub["needs_clinical_review"]]
        clear = sub[~sub["needs_clinical_review"]]
        take_f = min(n_take // 2, len(flagged))
        take_c = min(n_take - take_f, len(clear))
        rem = n_take - take_f - take_c
        picked = pd.concat([
            flagged.sample(n=take_f, random_state=args.seed) if take_f else flagged.iloc[:0],
            clear.sample(n=take_c, random_state=args.seed) if take_c else clear.iloc[:0],
        ])
        if rem > 0:
            leftover = sub.drop(picked.index)
            picked = pd.concat([picked, leftover.sample(n=min(rem, len(leftover)), random_state=args.seed)])
        sample_parts.append(picked)

    review_df = pd.concat(sample_parts).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    review_out = review_df[[
        "id", "topic_en", "stage_en", "urgency_silver", "question_en", "question_twi", "question_ewe"
    ]].copy()
    review_out["clinician_urgency_label"] = ""
    review_out["notes"] = ""
    review_out.to_csv(os.path.join(args.out_dir, "clinical_review_sample.csv"), index=False)

    # 9. Clean Ghana Health Facilities dataset
    with zipfile.ZipFile(os.path.join(args.raw_dir, "ghana health facilities.zip"), "r") as zf:
        with zf.open("health-facilities-gh.csv") as fh:
            fac = pd.read_csv(fh)

    raw_fac_count = len(fac)
    fac["Latitude"] = pd.to_numeric(fac["Latitude"], errors="coerce")
    fac["Longitude"] = pd.to_numeric(fac["Longitude"], errors="coerce")
    fac_missing_gps = int(fac[["Latitude", "Longitude"]].isna().any(axis=1).sum())

    tiers = fac["Type"].apply(assign_facility_tier)
    fac["routing_tier"] = [t[0] for t in tiers]
    fac["routing_group"] = [t[1] for t in tiers]

    fac_clean = fac[
        (fac["routing_tier"] > 0)
        & fac["Latitude"].notna()
        & fac["Longitude"].notna()
        & fac["Latitude"].between(4.5, 11.5)
        & fac["Longitude"].between(-3.5, 1.5)
    ].copy().reset_index(drop=True)

    fac_clean.to_csv(os.path.join(args.out_dir, "ghana_facilities_clean.csv"), index=False)

    # 10. Save audit summary JSON
    summary = {
        "maternal_qa": {
            "raw_aligned_rows": raw_count,
            "raw_unique_answers": int(raw_count - raw_answer_dups),
            "raw_exact_answer_duplicates": raw_answer_dups,
            "removed_placeholders_and_short": placeholder_count,
            "clean_rows": len(clean_df),
            "clean_unique_answers": int(clean_df["answer_cluster_id"].nunique()),
            "raw_danger_signs_labeled_as": raw_urgency_topic_crosstab,
            "silver_urgency_counts": clean_df["urgency_silver"].value_counts().to_dict(),
            "needs_clinical_review_count": int(clean_df["needs_clinical_review"].sum()),
            "split_counts": clean_df["split"].value_counts().to_dict(),
            "id_leakage_train_test": int(
                len(set(clean_df[clean_df["split"]=="train"]["id"])
                    & set(clean_df[clean_df["split"]=="test"]["id"]))
            ),
            "clinical_review_sample_rows": len(review_out),
        },
        "facilities": {
            "raw_rows": raw_fac_count,
            "missing_gps_rows": fac_missing_gps,
            "clean_clinical_facilities": len(fac_clean),
            "routing_group_counts": fac_clean["routing_group"].value_counts().to_dict(),
            "regions_covered": int(fac_clean["Region"].nunique()),
        },
    }
    with open(os.path.join(args.out_dir, "data_audit_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()