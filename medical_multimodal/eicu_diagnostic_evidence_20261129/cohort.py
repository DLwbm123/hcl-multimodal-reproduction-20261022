"""Freeze the private patient split before any evidence tables are read."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from audit import count_cohort, eligible_stays, label_for

SEED = 261129
DATA = Path("data")
SPLITS = ("train", "dev", "holdout")


def save(name, obj):
    path = Path(name)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def read_table(table):
    with gzip.open(DATA / (table + ".csv.gz"), "rt", newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def load_stays():
    return eligible_stays(read_table("patient"))


def freeze_split():
    stays = load_stays()
    audit, entries = count_cohort(stays)
    save("labels.private.json", entries)
    if not audit["cohort_gate_passed"]:
        save("cohort.json", audit)
        return

    groups = {pid: label_for(row["apacheadmissiondx"]) for pid, row in stays.items()}
    ids = sorted(pid for pid, label in groups.items() if label in audit["retained_classes"])
    train, rest = train_test_split(ids, test_size=0.40, random_state=SEED,
                                   stratify=[groups[pid] for pid in ids])
    dev, holdout = train_test_split(rest, test_size=0.625, random_state=SEED,
                                    stratify=[groups[pid] for pid in rest])
    partitions = dict(zip(SPLITS, (train, dev, holdout)))
    assert sorted(train + dev + holdout) == ids
    audit["split_seed"] = SEED
    audit["split_counts"] = {split: dict(Counter(groups[pid] for pid in members))
                             for split, members in partitions.items()}
    save("split.private.json", partitions)
    save("cohort.json", audit)


if __name__ == "__main__":
    freeze_split()
