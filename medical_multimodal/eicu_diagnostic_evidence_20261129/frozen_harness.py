"""Inference-only controls for diagnostic class preference and training-case retrieval."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit import LABELS
from cohort import save
from diagnostic_env import ACTIONS, Episode
from policy import Policy
from prepare import METRICS
from run_v2 import CHUNK, evaluate, interval, load, rollout, summarize

STRENGTHS = (0.25, 0.5, 1.0, 1.5)
MODES = ("frozen", "calibrated", "retrieval", "combined")


def age(value):
    if value.startswith(">"):
        return 90.0
    return float(value) if value.isdecimal() else np.nan


class TrainingNeighbors:
    def __init__(self, cases):
        self.cases = cases
        self.metrics = [name for items in METRICS.values() for name, _ in items]
        self.columns = {panel: [self.metrics.index(name) for name, _ in items]
                        for panel, items in METRICS.items()}
        self.ages = np.array([age(case["age"]) for case in cases])
        self.sexes = np.array([case["sex"] for case in cases])
        self.sources = np.array([case["admission_source"] for case in cases])
        self.measurements = np.array([self.values(case) for case in cases])
        self.scale = []
        for column in self.measurements.reshape(len(cases), -1).T:
            present = column[np.isfinite(column)]
            iqr = np.ptp(np.percentile(present, (25, 75))) if present.size else 0.0
            self.scale.append(iqr if iqr > 1e-8 else 1.0)
        self.scale = np.array(self.scale).reshape(len(self.metrics), 3)

    def values(self, case):
        return np.array([case["values"].get(name, [np.nan] * 3) for name in self.metrics])

    def nearest(self, case, panels):
        delta = np.minimum(np.abs(self.ages - age(case["age"])) / 50, 1.0)
        age_missing = np.isnan(self.ages)
        query_missing = np.isnan(age(case["age"]))
        delta = np.where(age_missing | query_missing, 0.5 * (age_missing ^ query_missing), delta)
        distances = (delta + (self.sexes != case["sex"]) +
                     (self.sources != case["admission_source"])) / 3
        selected = [i for panel in panels for i in self.columns.get(panel, ())]
        if selected:
            query = self.values(case)[selected]
            bank = self.measurements[:, selected]
            missing_query, missing_bank = np.isnan(query), np.isnan(bank)
            values = np.minimum(np.abs(query - bank) / self.scale[selected], 1.0)
            values = np.where(missing_query | missing_bank, 0.5 * (missing_query ^ missing_bank), values)
            distances = (distances + values.mean(axis=(1, 2))) / 2
        return [self.cases[i] for i in np.argsort(distances, kind="stable")[:3]]

    def context(self, case, panels):
        numeric_panels = [panel for panel in panels if panel in self.columns]
        lines = ["Training examples from other patients, with their reference labels.",
                 "Use these only as examples. Answer for the current patient."]
        for i, example in enumerate(self.nearest(case, numeric_panels), 1):
            lines.append(f"Example {i}. Age: {example['age'] or 'unknown'}. "
                         f"Sex: {example['sex'] or 'unknown'}. "
                         f"Admission source: {example['admission_source'] or 'unknown'}. "
                         f"Reference diagnosis: {example['label']}.")
            for panel in numeric_panels:
                lines.append(f"{panel}:")
                lines.extend(example["text"][panel])
        return "\n".join(lines)


class RetrievedEpisode(Episode):
    def __init__(self, case, bank):
        super().__init__(case, guarded=True)
        self.bank = bank

    def prompt(self):
        seen = [panel for panel, _ in self.requests]
        return self.bank.context(self.case, seen) + "\n\nCurrent patient:\n" + super().prompt()


def corrected(scores, legal, bias):
    """Retain the maximum diagnosis score and every request score for greedy comparison."""
    diagnoses = [(i, LABELS.index(ACTIONS[action][1]))
                 for i, action in enumerate(legal) if ACTIONS[action][0] == "diagnose"]
    if len(diagnoses) < 2:
        return scores
    positions, labels = zip(*diagnoses)
    positions = list(positions)
    original = scores[positions]
    rank = (original + bias[list(labels)]).argsort(descending=True, stable=True)
    result = scores.clone()
    tensor_positions = torch.tensor(positions, device=scores.device)
    result[tensor_positions[rank]] = original.sort(descending=True).values
    return result


class CorrectedPolicy:
    def __init__(self, policy, bias):
        self.policy = policy
        self.bias = torch.as_tensor(bias, device="cuda", dtype=torch.float32)

    def prefix(self, episode):
        return self.policy.prefix(episode)

    def scores(self, states):
        return [corrected(score, legal, self.bias)
                for score, (_, legal) in zip(self.policy.scores(states), states, strict=True)]


@torch.no_grad()
def initial_prior(policy, dev):
    indices = tuple(range(len(ACTIONS)))
    diagnosis = [i for i, action in enumerate(ACTIONS) if action[0] == "diagnose"]
    assert tuple(ACTIONS[i][1] for i in diagnosis) == LABELS
    prior = torch.ones(len(LABELS), device="cuda")
    for start in range(0, len(dev), CHUNK):
        states = [(policy.prefix(Episode(case, guarded=True)), indices)
                  for case in dev[start:start + CHUNK]]
        for score in policy.scores(states):
            prior += score[diagnosis].softmax(0)
    return (prior / prior.sum()).cpu().numpy()


def measure(policy, cases, bank=None):
    if bank is None:
        return evaluate(policy, cases, guarded=True)
    rows = []
    for start in range(0, len(cases), CHUNK):
        batch = [RetrievedEpisode(case, bank) for case in cases[start:start + CHUNK]]
        rows.extend(row for row, _ in rollout(policy, batch))
    return rows


def candidate_key(summary, strength):
    return summary["macro_f1"], -summary["mean_requests"], -strength


def develop(policy, dev, bank):
    prior = initial_prior(policy, dev)
    raw = summarize(measure(policy, dev))
    print(f"Development frozen {raw['macro_f1']:.4f}", flush=True)
    strengths = []
    for value in STRENGTHS:
        scores = summarize(measure(CorrectedPolicy(policy, -value * np.log(prior)), dev))
        strengths.append({"strength": value, "metrics": scores})
        print(f"Development calibration {value:.2f}: {scores['macro_f1']:.4f}", flush=True)
    chosen = max(strengths, key=lambda row: candidate_key(row["metrics"], row["strength"]))
    combined = CorrectedPolicy(policy, -chosen["strength"] * np.log(prior))
    retrieval = summarize(measure(policy, dev, bank))
    joint = summarize(measure(combined, dev, bank))
    locked = {"development_prior": dict(zip(LABELS, prior.tolist())),
              "calibration_grid": strengths, "calibration_strength": chosen["strength"],
              "development": {"frozen": raw, "calibrated": chosen["metrics"],
                              "retrieval": retrieval, "combined": joint}}
    save("locked.json", locked)
    print(f"Configuration locked: calibration {chosen['strength']:.2f}, "
          f"retrieval {retrieval['macro_f1']:.4f}, combined {joint['macro_f1']:.4f}", flush=True)
    return locked


def paired_difference(arm, reference):
    assert [row["label"] for row in arm] == [row["label"] for row in reference]
    a, b = summarize(arm), summarize(reference)
    return {
        "macro_f1_delta": a["macro_f1"] - b["macro_f1"],
        "macro_f1_delta_ci95": interval(arm, reference),
        "mean_requests_delta": a["mean_requests"] - b["mean_requests"],
        "accuracy_delta": a["accuracy"] - b["accuracy"],
        "wrong_to_correct": sum(right["correct"] and not left["correct"]
                                for left, right in zip(reference, arm)),
        "correct_to_wrong": sum(left["correct"] and not right["correct"]
                                for left, right in zip(reference, arm)),
    }


def test_panel(policy, bank, locked):
    cases = load("holdout.private.json")
    source = load("source_traces.private.json")
    archived = {"frozen_archived": source["frozen_guarded"], "grpo": source["selected_guarded"]}
    labels = [case["label"] for case in cases]
    assert len(cases) == 124 and all(labels == [row["label"] for row in rows] for rows in archived.values())
    split = load("split.private.json")
    ids = [pid for part in split.values() for pid in part]
    assert len(ids) == len(set(ids)) == 495
    assert {part: len(members) for part, members in split.items()} == {"train": 297, "dev": 74, "holdout": 124}
    prior = np.array([locked["development_prior"][label] for label in LABELS])
    calibrated = CorrectedPolicy(policy, -locked["calibration_strength"] * np.log(prior))
    Path("holdout.started").touch(exist_ok=True)
    arms = dict(archived)
    for mode, adapter, retrieval in (
        ("frozen", policy, None), ("calibrated", calibrated, None),
        ("retrieval", policy, bank), ("combined", calibrated, bank),
    ):
        filename = f"{mode}.private.json"
        rows = load(filename) if Path(filename).is_file() else measure(adapter, cases, retrieval)
        assert [r["label"] for r in rows] == labels
        assert all(r["guard_compliant"] and len(r["requests"]) <= 5 for r in rows)
        save(filename, rows)
        arms[mode] = rows
        print(f"Holdout {mode}: {summarize(rows)['macro_f1']:.4f}", flush=True)

    summary = {mode: {**summarize(rows), "macro_f1_ci95": interval(rows)}
               for mode, rows in arms.items()}
    archived_frozen = arms["frozen_archived"]
    current_frozen = arms["frozen"]
    comparisons = {mode + "_minus_frozen": paired_difference(arms[mode], archived_frozen)
                   for mode in ("calibrated", "retrieval", "combined", "grpo")}
    for arm, reference in (("combined", "grpo"), ("combined", "calibrated"),
                           ("combined", "retrieval")):
        comparisons[arm + "_minus_" + reference] = paired_difference(arms[arm], arms[reference])
    concordance = {
        "predictions_match": sum(a["prediction"] == b["prediction"]
                                 for a, b in zip(current_frozen, archived_frozen)),
        "request_sequences_match": sum(list(map(tuple, a["requests"])) == list(map(tuple, b["requests"]))
                                       for a, b in zip(current_frozen, archived_frozen)),
    }
    save("result.json", {**locked, "holdout": summary, "paired": comparisons,
                         "frozen_replay": concordance,
                         "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
    print(f"Complete: frozen replay {concordance}", flush=True)


def main():
    train, dev = load("train.private.json"), load("dev.private.json")
    assert (len(train), len(dev)) == (297, 74)
    assert all(Counter(case["label"] for case in rows).keys() == set(LABELS) for rows in (train, dev))
    bank = TrainingNeighbors(train)
    policy = Policy()
    policy.model.requires_grad_(False)
    print("Frozen model ready", flush=True)
    with torch.inference_mode(), policy.model.disable_adapter():
        locked = load("locked.json") if Path("locked.json").is_file() else develop(policy, dev, bank)
        test_panel(policy, bank, locked)


if __name__ == "__main__":
    main()
