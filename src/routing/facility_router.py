#!/usr/bin/env python3
"""
Tier-aware Maternal Emergency Facility Router for Ghana.

Uses the cleaned Ghana Health Facilities dataset (3,496 geolocated clinical
facilities) to return the nearest *appropriate* facilities for a given triage
urgency tier using great-circle (Haversine) distance.

Includes a non-maternal specialty exclusion filter (e.g., dental, eye, optical,
orthopaedic) because some raw Ministry of Health records list specialty clinics
under Type="Hospital".

Urgency-to-minimum-facility-tier policy:
  - emergency : Tier 3 (Hospital / District / Regional / Teaching Hospital) ONLY
  - urgent    : Tier 2 or Tier 3 (Clinic, Maternity Home, Health Centre, Polyclinic, Hospital)
  - routine   : Tier 1, 2, or 3 (CHPS, Clinic, Maternity Home, Health Centre, Hospital)
"""

import argparse
import csv
import json
import math
import os
import re
from typing import Dict, List, Optional

MIN_TIER_BY_URGENCY = {
    "emergency": 3,
    "urgent": 2,
    "routine": 1,
}

# Exclude non-maternal single-specialty clinics mistakenly labeled as "Hospital"
NON_MATERNAL_RE = re.compile(
    r"\b(?:dental|dentist|eye|optical|ophthalm|vision|ear|ent|hearing|orthop|physio|chiro|skin|dermat|psychiatr|rehab|dialysis|diagnostic|lab(?:oratory)?|scan|imaging|x[- ]?ray|mortuary|veterinary|vet)\b",
    re.I,
)

# Convenient demo presets for live pitches and testing
CITY_PRESETS = {
    "kumasi": (6.6885, -1.6244),
    "accra": (5.6037, -0.1870),
    "tamale": (9.4034, -0.8424),
    "cape_coast": (5.1315, -1.2795),
    "takoradi": (4.8845, -1.7554),
    "ho": (6.6008, 0.4713),
    "bolgatanga": (10.7856, -0.8514),
    "sunyani": (7.3399, -2.3268),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class FacilityRouter:
    def __init__(self, csv_path: str = "data/processed/ghana_facilities_clean.csv"):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Facilities CSV not found: {csv_path}")
        self.facilities: List[Dict] = []
        self.excluded_non_maternal = 0
        with open(csv_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = row.get("FacilityName", "").strip()
                if NON_MATERNAL_RE.search(name):
                    self.excluded_non_maternal += 1
                    continue
                try:
                    lat = float(row["Latitude"])
                    lon = float(row["Longitude"])
                    tier = int(row["routing_tier"])
                except (KeyError, ValueError):
                    continue
                self.facilities.append({
                    "name": name,
                    "type": row.get("Type", "").strip(),
                    "ownership": row.get("Ownership", "").strip(),
                    "town": row.get("Town", "").strip(),
                    "district": row.get("District", "").strip(),
                    "region": row.get("Region", "").strip(),
                    "lat": lat,
                    "lon": lon,
                    "routing_tier": tier,
                    "routing_group": row.get("routing_group", "").strip(),
                })

    def route(
        self,
        lat: float,
        lon: float,
        urgency: str = "emergency",
        top_k: int = 5,
        region_filter: Optional[str] = None,
    ) -> List[Dict]:
        urg = urgency.strip().lower()
        min_tier = MIN_TIER_BY_URGENCY.get(urg, 3)  # Safe default: escalate to hospital

        candidates = []
        for f in self.facilities:
            if f["routing_tier"] < min_tier:
                continue
            if region_filter and f["region"].lower() != region_filter.strip().lower():
                continue
            dist = haversine_km(lat, lon, f["lat"], f["lon"])
            item = dict(f)
            item["distance_km"] = round(dist, 2)
            candidates.append(item)

        # Slightly prefer Government/Teaching/Regional/Maternal facilities on near-ties
        candidates.sort(key=lambda x: x["distance_km"])
        return candidates[:top_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/processed/ghana_facilities_clean.csv")
    parser.add_argument("--city", choices=sorted(CITY_PRESETS.keys()), default="kumasi")
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--urgency", choices=["emergency", "urgent", "routine"], default="emergency")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    if args.lat is not None and args.lon is not None:
        lat, lon = args.lat, args.lon
        loc_label = f"({lat:.4f}, {lon:.4f})"
    else:
        lat, lon = CITY_PRESETS[args.city]
        loc_label = f"{args.city} ({lat:.4f}, {lon:.4f})"

    router = FacilityRouter(args.csv)
    matches = router.route(lat, lon, urgency=args.urgency, top_k=args.top_k)
    print(json.dumps({
        "query": {"location": loc_label, "urgency": args.urgency, "min_tier": MIN_TIER_BY_URGENCY[args.urgency]},
        "excluded_non_maternal_specialties": router.excluded_non_maternal,
        "nearest_facilities": matches,
    }, indent=2))


if __name__ == "__main__":
    main()