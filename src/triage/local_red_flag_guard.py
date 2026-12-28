#!/usr/bin/env python3
"""
Layer 1: Transparent Twi, Ewe, and English Obstetric Red-Flag Safety Guard.

Addresses the critical "English-keyword shortcut" failure mode discovered during
Phase 2 evaluation of Davlan/afro-xlmr-mini: neural models trained on public
code-mixed maternal datasets missed 4/4 (100%) colloquial Twi/Ewe emergencies
with P(emergency) < 0.01 when English medical terms were absent.

Policy:
  - Deterministic, clinician-reviewable danger-sign patterns in Twi, Ewe, & EN.
  - Strictly monotonic safety override: can ONLY escalate urgency upward
    (routine -> urgent -> emergency), never downgrade a neural emergency call.
  - Outputs human-readable rationale + matched WHO/GHS protocol key for RAG.

NOTE: Lexicon patterns are a safety prototype and MUST be audited by a fluent
Ghanaian midwife/obstetric clinician (Twi & Ewe native speakers) before any
real-world clinical deployment.
"""

import json
import re
from typing import Dict, List, Tuple

URGENCY_ORDER = {"routine": 0, "urgent": 1, "emergency": 2}

# (rule_id, language, protocol_key, regex_pattern, clinical_rationale)
EMERGENCY_RULES: List[Tuple[str, str, str, str, str]] = [
    # --- Twi (Akan) obstetric danger signs ---
    (
        "twi_vaginal_bleeding", "twi", "obstetric_hemorrhage",
        r"\bmogya\s+(?:pii|dodoɔ|reba|ba|firi|wɔ|no\s+dɔɔso|rekɔ)",
        "Possible obstetric bleeding (Twi: 'mogya' = blood)",
    ),
    (
        "twi_severe_headache_vision", "twi", "preeclampsia_eclampsia",
        r"(?:\btipae\b|\bti\s+yɛ\s+me\s+ya\s+(?:dennen|paa|papa)|\b(?:ani|m'ani)\s+so\s+yɛ\s+(?:me\s+)?biribiri)",
        "Severe headache / blurred vision — preeclampsia warning (Twi)",
    ),
    (
        "twi_reduced_fetal_movement", "twi", "reduced_fetal_movement",
        r"\b(?:ba|akokoa|abɔfra)\s+no\s+(?:nna|ntumi|nnye|nni|nkɔ|nsɔre).{0,25}\b(?:biribiara|yam|yafunu|nnɛ)",
        "Possible absent or reduced fetal movement (Twi)",
    ),
    (
        "twi_convulsions", "twi", "preeclampsia_eclampsia",
        r"\b(?:atɛntɛn|etwɛ|hwe\s+ase|so\s+no\s+rekɔ|bɔne\s+akyere\s+no|nnim\s+ne\s+ho\s+so)",
        "Possible convulsions or loss of consciousness (Twi)",
    ),
    (
        "twi_severe_abdominal_pain", "twi", "severe_abdominal_pain",
        r"\byafunu\s+yɛ\s+me\s+ya\s+(?:paa|dennen|papa|beebi)",
        "Severe abdominal pain in pregnancy (Twi)",
    ),
    (
        "twi_water_breaking", "twi", "premature_rupture_membranes",
        r"\bnsuo\s+(?:reba|ba|gu|hwie|afiri)\s+(?:wɔ\s+)?me\s+(?:ho|mu|yafunu)",
        "Possible leaking amniotic fluid / water breaking (Twi)",
    ),
    # --- Ewe obstetric danger signs ---
    (
        "ewe_vaginal_bleeding", "ewe", "obstetric_hemorrhage",
        r"\b(?:ʋu|vu)\s+(?:geɖe|gede|sɔgbɔ|le\s+dodom|le\s+tsɔtsɔ|dodo)",
        "Possible obstetric bleeding (Ewe: 'ʋu' = blood)",
    ),
    (
        "ewe_severe_headache_vision", "ewe", "preeclampsia_eclampsia",
        r"(?:\bta\s+le\s+vevem.{0,15}(?:ŋutɔ|vevie|kpakpa)|\bŋku\s+(?:me\s+)?(?:gbɔ|le\s+blim|kpɔa\s+nu\s+nyuie\s+o))",
        "Severe headache / blurred vision — preeclampsia warning (Ewe)",
    ),
    (
        "ewe_reduced_fetal_movement", "ewe", "reduced_fetal_movement",
        r"\b(?:vi|fuvɔ̃|fume\s+vi)\s+(?:la\s+)?(?:me\s+)?(?:le\s+ʋaʋãm\s+o|megale\s+ʋaʋãm\s+o|menɔ\s+ʋaʋãm\s+o)",
        "Possible absent or reduced fetal movement (Ewe)",
    ),
    (
        "ewe_severe_abdominal_pain", "ewe", "severe_abdominal_pain",
        r"\bdɔme\s+le\s+vevem.{0,15}(?:ŋutɔ|vevie|kpakpa|nye)?",
        "Severe abdominal pain in pregnancy (Ewe)",
    ),
    # --- English red flags (safety net) ---
    (
        "en_hemorrhage", "en", "obstetric_hemorrhage",
        r"\b(?:heavy\s+(?:vaginal\s+)?bleed|vaginal\s+bleed|bleeding\s+(?:heavily|a\s+lot)|h[ae]morrhag)",
        "Active obstetric bleeding (English)",
    ),
    (
        "en_preeclampsia", "en", "preeclampsia_eclampsia",
        r"\b(?:severe\s+headache|blurred\s+vision|seeing\s+spots|convuls|seizur|eclampsi)",
        "Preeclampsia / eclampsia warning sign (English)",
    ),
    (
        "en_fetal_movement", "en", "reduced_fetal_movement",
        r"\b(?:baby\s+(?:is\s+)?not\s+moving|stopped\s+moving|no\s+fetal\s+movement|reduced\s+fetal\s+movement)",
        "Absent or reduced fetal movement (English)",
    ),
    (
        "en_breathing_or_consciousness", "en", "cardiopulmonary_emergency",
        r"\b(?:short(?:ness)?\s+of\s+breath|difficulty\s+breathing|can'?t\s+breathe|unconscious|passed\s+out)",
        "Respiratory distress or loss of consciousness (English)",
    ),
]

COMPILED_EMERGENCY = [
    (rid, lang, pkey, re.compile(pat, re.I), desc)
    for rid, lang, pkey, pat, desc in EMERGENCY_RULES
]


def evaluate_safety_guard(
    text: str,
    model_urgency: str = "routine",
    conformal_set: List[str] | None = None,
) -> Dict:
    """
    Combine neural model prediction + conformal prediction set + local red-flag guard.
    Strictly escalates upward; never downgrades urgency.
    """
    matched_rules = []
    for rid, lang, pkey, pat, desc in COMPILED_EMERGENCY:
        if pat.search(text):
            matched_rules.append({
                "rule_id": rid,
                "language": lang,
                "protocol_key": pkey,
                "rationale": desc,
            })

    # Start from model prediction, escalate using conformal set max if present
    final_urgency = model_urgency.lower()
    override_reason = None

    if conformal_set:
        c_max = max(conformal_set, key=lambda u: URGENCY_ORDER.get(u, 0))
        if URGENCY_ORDER.get(c_max, 0) > URGENCY_ORDER.get(final_urgency, 0):
            final_urgency = c_max
            override_reason = f"conformal_set_escalation({conformal_set})"

    # Hard safety override if any local-language red-flag rule fires
    if matched_rules and final_urgency != "emergency":
        final_urgency = "emergency"
        override_reason = "local_red_flag_guard_override"

    return {
        "input_text": text,
        "model_urgency": model_urgency,
        "conformal_set": conformal_set or [model_urgency],
        "final_urgency": final_urgency,
        "escalated": URGENCY_ORDER.get(final_urgency, 0) > URGENCY_ORDER.get(model_urgency, 0),
        "override_reason": override_reason,
        "matched_red_flags": matched_rules,
    }


def main():
    # Exact 6 colloquial probes from Phase 2 AfroXLMR evaluation (docs/afroxlmr_metrics.json)
    probes = [
        ("twi_bleeding", "Me nyinsɛn na mogya pii reba, me yafunu yɛ me ya paa", "emergency", "urgent", ["routine", "urgent"]),
        ("twi_headache", "Me ti yɛ me ya dennen na m'ani so yɛ me biribiri", "emergency", "routine", ["routine"]),
        ("twi_no_movement", "Me ba no nna nnye biribiara wɔ me yam nnɛ", "emergency", "routine", ["routine", "urgent"]),
        ("twi_routine_food", "Aduane bɛn na ɛyɛ ma ɔbea a ɔwɔ nyinsɛn?", "routine", "routine", ["routine", "urgent"]),
        ("ewe_bleeding", "Fumee menye eye ʋu geɖe le dodom le nye me, nye dɔme le vevem", "emergency", "routine", ["routine"]),
        ("ewe_routine_water", "Tsi agbɔsɔsɔ ka wòle be mano le fumee me?", "routine", "urgent", ["routine", "urgent"]),
    ]

    report = []
    em_total = em_raw_hit = em_hybrid_hit = 0
    for pid, text, expected, m_pred, c_set in probes:
        res = evaluate_safety_guard(text, model_urgency=m_pred, conformal_set=c_set)
        if expected == "emergency":
            em_total += 1
            em_raw_hit += int(m_pred == "emergency")
            em_hybrid_hit += int(res["final_urgency"] == "emergency")
        report.append({
            "id": pid,
            "expected": expected,
            "afroxlmr_only": m_pred,
            "hybrid_final": res["final_urgency"],
            "escalated": res["escalated"],
            "override_reason": res["override_reason"],
            "matched_rules": [r["rule_id"] for r in res["matched_red_flags"]],
        })

    summary = {
        "emergency_probe_recall_afroxlmr_only": f"{em_raw_hit}/{em_total}",
        "emergency_probe_recall_hybrid": f"{em_hybrid_hit}/{em_total}",
        "probes": report,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()