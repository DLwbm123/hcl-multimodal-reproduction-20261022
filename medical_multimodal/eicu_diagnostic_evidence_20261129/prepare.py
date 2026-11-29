"""Build the allowed evidence and audit the training folds on CPU."""
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

from audit import label_for
from cohort import SEED, load_stays, read_table, save

VITALS = {
    "vitalPeriodic": {
        "heartrate": ("Heart rate", "bpm"), "respiration": ("Respiratory rate", "/min"),
        "sao2": ("SpO2", "%"), "temperature": ("Temperature", "°C"),
        "systemicsystolic": ("Arterial systolic BP", "mmHg"),
        "systemicdiastolic": ("Arterial diastolic BP", "mmHg"),
    },
    "vitalAperiodic": {
        "noninvasivesystolic": ("Cuff systolic BP", "mmHg"),
        "noninvasivediastolic": ("Cuff diastolic BP", "mmHg"),
    },
}
LABS = {
    "cbc": (
        ("wbc x 1000", "WBC", "K/mcL"), ("hgb", "Hemoglobin", "g/dL"),
        ("hct", "Hematocrit", "%"), ("platelets x 1000", "Platelets", "K/mcL"),
    ),
    "chemistry": (
        ("sodium", "Sodium", "mmol/L"), ("potassium", "Potassium", "mmol/L"),
        ("chloride", "Chloride", "mmol/L"), ("bicarbonate", "Bicarbonate", "mmol/L"),
        ("bun", "BUN", "mg/dL"), ("creatinine", "Creatinine", "mg/dL"),
        ("glucose", "Glucose", "mg/dL"), ("bedside glucose", "Bedside glucose", "mg/dL"),
        ("anion gap", "Anion gap", "mmol/L"),
    ),
    "blood_gas": (
        ("ph", "pH", ""), ("paco2", "PaCO2", "mm Hg"), ("pao2", "PaO2", "mm Hg"),
        ("hco3", "Blood gas HCO3", "mmol/L"), ("lactate", "Lactate", "mmol/L"),
    ),
    "cardiac_markers": (
        ("troponin - i", "Troponin I", "ng/mL"), ("troponin - t", "Troponin T", "ng/mL"),
        ("cpk-mb", "CK-MB", "ng/mL"), ("bnp", "BNP", "pg/mL"),
    ),
    "liver_pancreas": (
        ("ast (sgot)", "AST", "Units/L"), ("alt (sgpt)", "ALT", "Units/L"),
        ("total bilirubin", "Total bilirubin", "mg/dL"), ("albumin", "Albumin", "g/dL"),
        ("lipase", "Lipase", "Units/L"),
    ),
}
LAB_KEYS = {raw: (name, unit) for items in LABS.values() for raw, name, unit in items}
METRICS = {
    "vitals": tuple(metric for columns in VITALS.values() for metric in columns.values()),
    **{category: tuple((name, unit) for _, name, unit in items) for category, items in LABS.items()},
}
STRUCTURED = {"physicalExam": ("exam", "physicalexam"), "pastHistory": ("history", "pasthistory")}
LEAKAGE = re.compile(
    r"\b(?:sepsis|septic(?:\s+shock)?|septicemia|septicaemia|bacteremia|bacteraemia|"
    r"(?:diabetic\s+)?ketoacidosis|dka|infarct(?:ion)?|mi|ami|stemi|nstemi|"
    r"myocardial\s+ischemia|heart\s+failure|chf|adhf|hfref|hfpef|"
    r"(?:gi|gastrointestinal|gastric|duodenal|rectal)\W+(?:\w+\W+){0,2}(?:bleed\w*|h[ae]+morrhag\w*)|"
    r"(?:bleed\w*|h[ae]+morrhag\w*)\W+(?:\w+\W+){0,2}(?:gi|gastrointestinal)|"
    r"mel[ae]na|hematemesis|haematemesis|hematochezia|haematochezia|brbpr)\b",
    re.IGNORECASE,
)
FEATURES = tuple(name for panel in METRICS.values() for name, _ in panel)


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def within(value, cutoff):
    return bool(value) and -360 <= int(value) <= cutoff


def compact(value):
    return " ".join(value.split())


def evidence_for(stays):
    cutoffs = {key: min(1440, int(row["unitdischargeoffset"])) for key, row in stays.items()}
    readings = defaultdict(lambda: defaultdict(list))
    screened = Counter()
    revisions = {}
    for row in read_table("lab"):
        stay = row["patientunitstayid"]
        key = row["labname"].strip().lower()
        if stay not in stays or key not in LAB_KEYS:
            continue
        cutoff = cutoffs[stay]
        if not within(row["labresultoffset"], cutoff):
            continue
        revised = row["labresultrevisedoffset"]
        if not revised or int(revised) > cutoff:
            continue
        name, unit = LAB_KEYS[key]
        system_unit = row["labmeasurenamesystem"].strip().lower()
        if system_unit != unit.lower():
            # The anion-gap system unit is blank in the Demo export.
            interface = row["labmeasurenameinterface"].strip().lower()
            if key != "anion gap" or system_unit or interface not in ("", "mmol/l", "meq/l", "mmoll"):
                screened["lab_unmapped_unit"] += 1
                continue
        value = finite(row["labresult"])
        if value is None:
            continue
        stamp = (stay, name, int(row["labresultoffset"]))
        release = int(revised)
        if stamp not in revisions or release > revisions[stamp][0]:
            revisions[stamp] = (release, {value})
        elif release == revisions[stamp][0]:
            revisions[stamp][1].add(value)
    for (stay, name, time), (_, values) in revisions.items():
        if len(values) == 1:
            readings[stay][name].append((time, next(iter(values))))
        else:
            screened["lab_conflicting_revision"] += 1

    for table, columns in VITALS.items():
        for row in read_table(table):
            stay = row["patientunitstayid"]
            if stay not in stays or not within(row["observationoffset"], cutoffs[stay]):
                continue
            time = int(row["observationoffset"])
            for column, (name, _) in columns.items():
                value = finite(row[column])
                if value is not None:
                    readings[stay][name].append((time, value))

    structured = defaultdict(lambda: defaultdict(set))
    for table, (category, stem) in STRUCTURED.items():
        for row in read_table(table):
            stay = row["patientunitstayid"]
            if stay not in stays or not within(row[stem + "offset"], cutoffs[stay]):
                continue
            if table == "pastHistory":
                released = row["pasthistoryenteredoffset"]
                if not released or int(released) > cutoffs[stay]:
                    continue
            path = compact(row[stem + "path"])
            value = compact(row[stem + "value"])
            text = row[stem + ("text" if table == "physicalExam" else "valuetext")]
            if LEAKAGE.search(" ".join((path, value, text))):
                screened[category + "_diagnosis_rows_removed"] += 1
                continue
            if not path or not value or re.search(r"free[\s-]*text|manual entry", path + " " + value, re.I):
                screened[category + "_unstructured_rows_removed"] += 1
                continue
            structured[stay][category].add(f"{path}: {value}")

    cases = {}
    for stay, row in stays.items():
        age = compact(row["age"])
        case = {
            "label": label_for(row["apacheadmissiondx"]),
            "age": age,
            "sex": compact(row["gender"]),
            "admission_source": compact(row["unitadmitsource"]),
            "values": {},
            "text": {},
        }
        for category, metrics in METRICS.items():
            lines = []
            for name, unit in metrics:
                data = readings[stay][name]
                if not data:
                    lines.append(f"{name}: not measured")
                    continue
                first = min(data, key=lambda measure: measure[0])[1]
                values = [value for _, value in data]
                triple = case["values"][name] = [first, min(values), max(values)]
                rendered = " / ".join(f"{value:.6g}" for value in triple)
                lines.append(f"{name}: {rendered} {unit}".rstrip())
            case["text"][category] = lines
        for category, _ in STRUCTURED.values():
            lines = sorted(structured[stay][category])
            assert all(not LEAKAGE.search(line) for line in lines)
            case["text"][category] = lines
        assert not LEAKAGE.search(" ".join((case["sex"], case["admission_source"], case["age"])))
        cases[stay] = case
    return cases, dict(screened)


class EvidenceFeatures(BaseEstimator, TransformerMixin):
    @staticmethod
    def numerical(cases):
        return np.array([
            [90.0 if case["age"] == "> 89" else finite(case["age"])]
            + [value for name in FEATURES for value in case["values"].get(name, [None] * 3)]
            for case in cases
        ], dtype=float)

    @staticmethod
    def categorical(cases):
        return [{
            "sex": case["sex"], "admission_source": case["admission_source"],
            **{f"{category}:{line}": 1
               for category in ("exam", "history") for line in case["text"][category]},
        } for case in cases]

    def fit(self, cases, labels=None):
        self.numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                     StandardScaler())
        self.numeric.fit(self.numerical(cases))
        self.categories = DictVectorizer()
        self.categories.fit(self.categorical(cases))
        return self

    def transform(self, cases):
        return hstack((self.numeric.transform(self.numerical(cases)),
                       self.categories.transform(self.categorical(cases))), format="csr")


def table_model():
    return make_pipeline(EvidenceFeatures(), LogisticRegression(class_weight="balanced",
                          solver="liblinear", random_state=SEED, max_iter=2000))


def targets(cases):
    return [case["label"] for case in cases]


def macro_score(model, cases, labels):
    return f1_score(labels, model.predict(cases), average="macro", zero_division=0)


def prepare(partitions):
    split = json.loads(Path("split.private.json").read_text())
    stays = load_stays()
    requested = {pid: stays[pid] for part in partitions for pid in split[part]}
    indexed = {row["patientunitstayid"]: row for row in requested.values()}
    cases, removals = evidence_for(indexed)
    bundle = {part: [cases[stays[pid]["patientunitstayid"]] for pid in split[part]]
              for part in partitions}
    for name, values in bundle.items():
        save(name + ".private.json", values)
    return bundle, removals


if __name__ == "__main__":
    if os.environ.get("RUN_STYLE") == "1":
        prepare(("holdout",))
    else:
        bundle, removals = prepare(("train", "dev"))
        train, dev = bundle["train"], bundle["dev"]
        train_y, dev_y = targets(train), targets(dev)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        scores = cross_val_score(table_model(), train, train_y, cv=cv,
                                 scoring=macro_score, error_score="raise")
        model = table_model().fit(train, train_y)
        dev_score = macro_score(model, dev, dev_y)
        audit = {
            "train_n": len(train), "dev_n": len(dev), "removed_rows": removals,
            "train_metric_patient_coverage": dict(Counter(name for case in train for name in case["values"])),
            "training_fold_macro_f1": scores.tolist(), "cv_macro_f1": scores.mean(),
            "dev_table_macro_f1": dev_score, "gate0_passed": bool(0.50 < scores.mean() < 0.95),
        }
        save("gate0.json", audit)
        print(json.dumps(audit, indent=2), flush=True)
