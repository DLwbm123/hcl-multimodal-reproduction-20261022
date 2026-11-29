"""Count eligible eICU Demo patients before evidence extraction or model work."""

from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import re


LABELS = ("sepsis", "dka", "ami", "gi_bleeding", "chf")
MIN_PATIENTS = 50
MIN_CLASSES = 4


def label_for(description):
    text = " ".join(description.casefold().split())
    if text.startswith("sepsis"):
        return "sepsis"
    if "diabetic ketoacidosis" in text:
        return "dka"
    if text == "mi admitted > 24 hrs after onset of ischemia" or re.search(
        r"\b(?:infarction,? acute myocardial|acute myocardial infarction)\b", text
    ):
        return "ami"
    if "bleeding" in text and re.search(r"\bgi\b", text):
        return "gi_bleeding"
    if "chf, congestive heart failure" in text:
        return "chf"
    return None


def eligible_stays(rows):
    # Match source_check: choose the earliest numeric stay before mapping labels.
    stays = {}
    for row in rows:
        patient = row["uniquepid"]
        end = row["unitdischargeoffset"]
        if not patient or not end or int(end) < 0:
            continue
        stay = int(row["patientunitstayid"])
        if patient not in stays or stay < int(stays[patient]["patientunitstayid"]):
            stays[patient] = row
    return stays


def count_cohort(stays):
    descriptions = Counter(row["apacheadmissiondx"].strip() for row in stays.values())
    mapping = {description: label_for(description) for description in descriptions}
    counts = dict.fromkeys(LABELS, 0)
    for description, count in descriptions.items():
        label = mapping[description]
        if label is not None:
            counts[label] += count
    retained = [label for label, count in counts.items() if count >= MIN_PATIENTS]
    result = {
        "source": "eICU Demo v2.0.1",
        "eligible_unique_patients": len(stays),
        "unique_apache_descriptions_including_blank": len(descriptions),
        "missing_apache_description": descriptions[""],
        "unmapped_nonblank": len(stays) - sum(counts.values()) - descriptions[""],
        "candidate_patient_counts": counts,
        "min_patients_per_class": MIN_PATIENTS,
        "min_classes": MIN_CLASSES,
        "retained_classes": retained,
        "cohort_gate_passed": len(retained) >= MIN_CLASSES,
    }
    detail = [
        {"description": description, "patients": count, "label": mapping[description]}
        for description, count in sorted(descriptions.items())
    ]
    return result, detail


if __name__ == "__main__":
    with gzip.open(os.environ["INPUT_TABLE"], "rt", encoding="utf-8", newline="") as source:
        result, detail = count_cohort(eligible_stays(csv.DictReader(source)))
    if not result["eligible_unique_patients"]:
        raise ValueError("No eligible patient stays in input")
    Path("labels.private.json").write_text(json.dumps(detail, indent=2) + "\n")
    print(json.dumps(result, indent=2))
