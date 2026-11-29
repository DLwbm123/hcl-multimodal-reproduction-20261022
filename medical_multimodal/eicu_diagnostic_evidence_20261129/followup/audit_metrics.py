"""Paired summaries with only aggregate output."""
from collections import defaultdict
from pathlib import Path
import json
import random
from statistics import mean


def save(name, obj):
    path = Path(name)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def score(rows, indices):
    numerator = sum(rows[i]["parts"][0] for i in indices)
    denominator = sum(rows[i]["parts"][1] for i in indices)
    return numerator / denominator if denominator else 0.0


def compare(arms, clusters, seed, draws=1000):
    n = len(clusters)
    a, b, c = [arms[name] for name in ("A", "B", "C")]
    assert n and all(len(rows) == n for rows in (a,b,c))
    groups = defaultdict(list)
    for i, original in enumerate(clusters):
        groups[original].append(i)
    blocks = tuple(groups.values())
    rng = random.Random(seed)
    differences = []
    absolute = {mode:[] for mode in arms}
    for _ in range(draws):
        sample = [i for block in rng.choices(blocks, k=len(blocks)) for i in block]
        values = {mode:score(rows,sample) for mode,rows in arms.items()}
        differences.append(values["B"]-values["A"])
        for mode, value in values.items():
            absolute[mode].append(value)
    def central(values):
        values = sorted(values)
        return [values[int(0.025*draws)],values[int(0.975*draws)-1]]
    outcomes = {}
    for mode, rows in arms.items():
        outcomes[mode] = {
            "score":score(rows,range(n)), "score_ci95":central(absolute[mode]),
            "format_rate":mean(row["format"] for row in rows),
            "correct_count":sum(row["correct"] for row in rows),
        }
    return {
        "samples":n,"clusters":len(blocks),"arms":outcomes,
        "B_minus_A":outcomes["B"]["score"]-outcomes["A"]["score"],
        "B_minus_A_ci95":central(differences),
        "B_lost":sum(x["correct"] and not y["correct"] for x,y in zip(a,b)),
        "B_gained":sum(not x["correct"] and y["correct"] for x,y in zip(a,b)),
        "C_output_match":sum(x["output"]==y["output"] for x,y in zip(a,c)),
        "C_row_match":sum(x==y for x,y in zip(a,c)),
        "C_exact":a==c,
    }


def attach(base, adapter):
    from peft import PeftModel
    from peft.tuners.lora import model as lora_backend
    from unittest.mock import patch
    with patch.object(lora_backend, "is_bnb_available", return_value=False), \
            patch.object(lora_backend, "is_bnb_4bit_available", return_value=False):
        wrapped=PeftModel.from_pretrained(base,adapter,is_trainable=False)
    wrapped.requires_grad_(False)
    wrapped.eval()
    assert not any(t.requires_grad for t in wrapped.parameters())
    return wrapped
