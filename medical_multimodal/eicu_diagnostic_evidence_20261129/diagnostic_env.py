"""Deterministic offline episode with a fixed request budget."""
from dataclasses import dataclass, field
import json

from audit import LABELS

PANELS = {
    "vitals": "vital signs", "cbc": "complete blood count",
    "chemistry": "chemistry and electrolytes", "blood_gas": "blood gas and lactate",
    "cardiac_markers": "cardiac markers", "liver_pancreas": "liver and pancreatic tests",
    "exam": "structured physical exam", "history": "past medical history",
}
DIAGNOSES = dict(zip(LABELS, (
    "sepsis", "diabetic ketoacidosis", "acute myocardial infarction",
    "gastrointestinal bleeding", "congestive heart failure",
)))
REQUIRED = {
    "sepsis": ("vitals", "cbc"), "dka": ("chemistry", "blood_gas"),
    "ami": ("cardiac_markers",), "gi_bleeding": ("cbc",), "chf": ("cardiac_markers",),
}
BUDGET = 5
ACTIONS = tuple(("request", panel) for panel in PANELS) + tuple(("diagnose", label) for label in LABELS)


def encode(action):
    kind, key = action
    if action not in ACTIONS:
        raise ValueError("unknown action")
    payload = {"category": key} if kind == "request" else {"label": key}
    return json.dumps({"action": kind, **payload}, separators=(",", ":"))


def parse(text):
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("action must be an object")
    for action in ACTIONS:
        if obj == json.loads(encode(action)):
            return action
    raise ValueError("unrecognized action")


@dataclass
class Episode:
    case: dict
    guarded: bool = False
    all_evidence: bool = False
    requests: list = field(default_factory=list, init=False)
    turns: list = field(default_factory=list, init=False)
    prediction: str | None = field(default=None, init=False)
    triggers: int = field(default=0, init=False)

    def __post_init__(self):
        if self.all_evidence:
            for panel in PANELS:
                self.read(panel, "fixed")

    def read(self, panel, reader):
        self.requests.append((panel, reader))
        self.turns.append((reader, ("request", panel)))

    def missing(self, label, seen):
        return [panel for panel in REQUIRED[label] if panel not in seen]

    def legal(self):
        if self.prediction is not None:
            return ()
        seen = {panel for panel, _ in self.requests}
        remaining = 0 if self.all_evidence else BUDGET - len(seen)
        available = []
        for kind, key in ACTIONS:
            if kind == "diagnose":
                if not self.guarded or len(self.missing(key, seen)) <= remaining:
                    available.append((kind, key))
            elif key not in seen and remaining > 0:
                if not self.guarded or any(
                    len(self.missing(label, seen | {key})) <= remaining - 1 for label in LABELS
                ):
                    available.append((kind, key))
        assert available
        return tuple(available)

    def step(self, action):
        if action not in self.legal():
            raise ValueError("action is unavailable")
        kind, key = action
        if kind == "request":
            self.read(key, "agent")
            return
        self.turns.append(("agent", action))
        if self.guarded:
            seen = {panel for panel, _ in self.requests}
            needed = self.missing(key, seen)
            if needed:
                self.triggers += 1
                for panel in needed:
                    self.read(panel, "guard")
                return
        self.prediction = key

    def result(self):
        if self.prediction is None:
            raise ValueError("episode has not terminated")
        seen = {panel for panel, _ in self.requests}
        correct = self.prediction == self.case["label"]
        compliant = not self.missing(self.prediction, seen)
        assert not self.guarded or compliant
        assert len(seen) == len(self.requests)
        assert self.all_evidence or len(seen) <= BUDGET
        return {
            "label": self.case["label"], "prediction": self.prediction, "correct": correct,
            "requests": self.requests, "guard_compliant": compliant, "guard_triggers": self.triggers,
            "reward": (1.0 if correct else -1.0) - 0.05 * len(seen), "turns": self.turns,
        }

    def prompt(self):
        panels = ", ".join(f"{key} = {name}" for key, name in PANELS.items())
        labels = ", ".join(f"{key} = {name}" for key, name in DIAGNOSES.items())
        lines = [
            "You are an ICU clinician in a retrospective benchmark. Choose what evidence to request "
            "or give the primary ICU admission diagnosis from the available evidence.",
            'Output one JSON action: {"action":"request","category":"..."} or '
            '{"action":"diagnose","label":"..."}.',
            f"Evidence categories: {panels}.",
            f"Diagnosis labels: {labels}.",
            "Numeric measurements are first / minimum / maximum in the available time window.",
            f"Age: {self.case['age'] or 'unknown'}",
            f"Sex: {self.case['sex'] or 'unknown'}",
            f"ICU admission source: {self.case['admission_source'] or 'unknown'}",
        ]
        for reader, action in self.turns:
            kind, key = action
            lines.append(f"{reader}: {encode(action)}")
            if kind == "request":
                lines.extend(self.case["text"][key] or ["No structured information available."])
        if self.all_evidence:
            lines.append("All eight evidence categories are shown. Give a diagnosis now.")
        else:
            lines.append(f"Remaining evidence requests: {BUDGET - len(self.requests)}.")
        return "\n".join(lines)
