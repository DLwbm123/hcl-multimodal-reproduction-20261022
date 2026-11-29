"""Run the frozen gate, then conditionally train and evaluate the diagnostic policy."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
from peft import load_peft_weights, set_peft_model_state_dict
import torch
from sklearn.metrics import confusion_matrix, f1_score

from audit import LABELS
from cohort import SEED, save
from diagnostic_env import ACTIONS, Episode
from policy import Policy
from prepare import prepare, table_model, targets

ACTIONS_TO_INDEX = {action: index for index, action in enumerate(ACTIONS)}
GROUP_SIZE = 8
STEPS = 150
REPORT_EVERY = 25
CHUNK = 4


def load(name):
    return json.loads(Path(name).read_text())


@dataclass
class Trace:
    episode: Episode
    actions: list = field(default_factory=list)


@torch.no_grad()
def rollout(policy, episodes, stochastic=False, generator=None, record=False):
    traces = [Trace(episode) for episode in episodes]
    active = traces
    while active:
        shared = defaultdict(list)
        for trace in active:
            legal = tuple(ACTIONS_TO_INDEX[action] for action in trace.episode.legal())
            shared[(policy.prefix(trace.episode), legal)].append(trace)
        states = list(shared)
        for start in range(0, len(states), CHUNK):
            chunk = states[start:start + CHUNK]
            for state, logprobs in zip(chunk, policy.scores(chunk), strict=True):
                group = shared[state]
                if stochastic:
                    picks = torch.multinomial(logprobs.exp(), len(group), replacement=True, generator=generator)
                else:
                    picks = logprobs.argmax().expand(len(group))
                for trace, choice, old in zip(group, picks.tolist(), logprobs[picks].tolist(), strict=True):
                    trace.episode.step(ACTIONS[state[1][choice]])
                    if record:
                        trace.actions.append((state, choice, old))
        active = [trace for trace in active if trace.episode.prediction is None]
    return [(trace.episode.result(), trace.actions) for trace in traces]


def evaluate(policy, cases, guarded=False, all_evidence=False):
    rows = []
    for i in range(0, len(cases), CHUNK):
        group = [Episode(case, guarded, all_evidence) for case in cases[i:i + CHUNK]]
        rows.extend(row for row, _ in rollout(policy, group))
    return rows


def macro(labels, predictions):
    return float(f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0))


def summarize(rows):
    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    matrix = confusion_matrix(labels, predictions, labels=LABELS)
    summary = {
        "n": len(rows), "macro_f1": macro(labels, predictions),
        "accuracy": mean(a == b for a, b in zip(labels, predictions, strict=True)),
        "confusion_matrix_label_order": LABELS, "confusion_matrix": matrix.tolist(),
        "recall_by_label": {label: float(matrix[i, i] / matrix[i].sum()) for i, label in enumerate(LABELS)},
        "prediction_counts": dict(Counter(predictions)),
    }
    if "requests" in rows[0]:
        requests = [row["requests"] for row in rows]
        summary.update(
            mean_requests=mean(map(len, requests)), no_request_rate=mean(not calls for calls in requests),
            guard_compliance=mean(row["guard_compliant"] for row in rows),
            guard_triggers=sum(row["guard_triggers"] for row in rows),
            requests_by_label={
                label: dict(Counter(panel for row in rows if row["label"] == label
                                    for panel, _ in row["requests"])) for label in LABELS
            },
            requests_by_position={
                label: {str(i + 1): dict(Counter(row["requests"][i][0] for row in rows
                                                if row["label"] == label and len(row["requests"]) > i))
                        for i in range(max(map(len, requests)))}
                for label in LABELS
            },
        )
    return summary


def checkpoint_key(report):
    guarded = report["guarded"]
    return guarded["macro_f1"], -guarded["mean_requests"], -report["step"]


def frozen_panel(policy, cases):
    return {
        "frozen": evaluate(policy, cases),
        "frozen_guarded": evaluate(policy, cases, guarded=True),
        "all_evidence": evaluate(policy, cases, all_evidence=True),
    }


def gate1(policy, dev, tabular):
    generator = torch.Generator(device="cuda").manual_seed(SEED + 1)
    with policy.model.disable_adapter():
        frozen = {}
        for name, settings in (("frozen", {}), ("frozen_guarded", {"guarded": True}),
                               ("all_evidence", {"all_evidence": True})):
            frozen[name] = summarize(evaluate(policy, dev, **settings))
            print(f"{name}: {frozen[name]['macro_f1']:.4f}", flush=True)
        sampled = [
            [row["correct"] for row, _ in rollout(policy, [Episode(case) for _ in range(GROUP_SIZE)],
                                                  stochastic=True, generator=generator)]
            for case in dev
        ]
    first, any_correct = sum(row[0] for row in sampled), sum(any(row) for row in sampled)
    report = {
        **frozen, "cases": len(sampled), "pass1_count": first, "pass8_count": any_correct,
        "pass1": first / len(sampled), "pass8": any_correct / len(sampled),
        "pass_gap": (any_correct - first) / len(sampled), "table_macro_f1": tabular,
        "headroom": tabular - frozen["frozen"]["macro_f1"],
    }
    report["gate1_passed"] = report["pass_gap"] >= 0.10 and report["headroom"] >= 0.10
    return report


def optimize(policy, train, dev, initial):
    rng = random.Random(SEED)
    generator = torch.Generator(device="cuda").manual_seed(SEED + 2)
    groups_by_label = {label: [case for case in train if case["label"] == label] for label in LABELS}
    optimizer = torch.optim.AdamW(policy.trainable, lr=2e-5)
    history = [{"step": 0, "plain": initial["frozen"], "guarded": initial["frozen_guarded"]}]
    for step in range(1, STEPS + 1):
        selected = defaultdict(list)
        accepted = 0
        rewards = []
        attempts = 0
        for _ in range(32):
            attempts += 1
            case = rng.choice(groups_by_label[rng.choice(LABELS)])
            group = rollout(policy, [Episode(case) for _ in range(GROUP_SIZE)], stochastic=True,
                            generator=generator, record=True)
            group_rewards = [row["reward"] for row, _ in group]
            rewards.extend(group_rewards)
            if len(set(group_rewards)) == 1:
                continue
            accepted += 1
            center = mean(group_rewards)
            for row, actions in group:
                for state, choice, old in actions:
                    selected[state].append((choice, old, row["reward"] - center))
            if accepted == 8:
                break
        total = sum(len(actions) for actions in selected.values())
        optimizer.zero_grad(set_to_none=True)
        states = list(selected)
        loss_total = 0.0
        for start in range(0, len(states), CHUNK):
            chunk = states[start:start + CHUNK]
            with torch.no_grad(), policy.model.disable_adapter():
                reference = policy.scores(chunk)
            # LoRA and language attention use zero dropout. Train mode enables activation checkpointing.
            policy.model.train()
            distributions = policy.scores(chunk)
            losses = []
            for state, scores, ref in zip(chunk, distributions, reference, strict=True):
                choice, old, advantage = zip(*selected[state], strict=True)
                choice = torch.tensor(choice, device="cuda")
                current = scores[choice]
                delta = ref[choice] - current
                ratio = (current - current.new_tensor(old)).exp()
                advantage = current.new_tensor(advantage)
                kl = torch.expm1(delta) - delta
                losses.append((0.02 * kl - torch.minimum(ratio * advantage,
                               ratio.clamp(0.8, 1.2) * advantage)).sum())
            loss = torch.stack(losses).sum() / total
            loss.backward()
            policy.model.eval()
            loss_total += loss.item()
        if total:
            torch.nn.utils.clip_grad_norm_(policy.trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
        with Path("training.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(step=step, accepted=accepted, attempts=attempts, actions=total,
                                         mean_reward=mean(rewards), loss=loss_total)) + "\n")
        if step % REPORT_EVERY == 0:
            policy.save(f"checkpoints/{step:03d}")
            history.append(dict(step=step, plain=summarize(evaluate(policy, dev)),
                                guarded=summarize(evaluate(policy, dev, guarded=True))))
            save("development.json", history)
            print(f"step {step} dev guarded F1 {history[-1]['guarded']['macro_f1']:.4f}", flush=True)
    return max(history, key=checkpoint_key)["step"]


def interval(rows, control=None):
    labels = np.array([r["label"] for r in rows])
    predictions = np.array([r["prediction"] for r in rows])
    reference = None if control is None else np.array([r["prediction"] for r in control])
    groups = [np.flatnonzero(labels == label) for label in LABELS]
    rng = np.random.default_rng(SEED)
    sampled = []
    for _ in range(1000):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        score = macro(labels[indices], predictions[indices])
        if reference is not None:
            score -= macro(labels[indices], reference[indices])
        sampled.append(score)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def holdout(policy, train, best):
    Path("holdout.started").touch(exist_ok=False)
    bundle, removals = prepare(("holdout",))
    cases = bundle["holdout"]
    with policy.model.disable_adapter():
        rows = frozen_panel(policy, cases)
    table = table_model().fit(train, targets(train))
    rows["table"] = [dict(label=case["label"], prediction=prediction)
                     for case, prediction in zip(cases, table.predict(cases), strict=True)]
    for name, step in (("selected", best), ("final", STEPS)):
        if step == 0:
            rows[name], rows[name + "_guarded"] = rows["frozen"], rows["frozen_guarded"]
        elif name == "final" and step == best:
            rows[name], rows[name + "_guarded"] = rows["selected"], rows["selected_guarded"]
        else:
            set_peft_model_state_dict(policy.model, load_peft_weights(f"checkpoints/{step:03d}", device="cpu"))
            rows[name] = evaluate(policy, cases)
            rows[name + "_guarded"] = evaluate(policy, cases, guarded=True)
    save("holdout_trajectories.private.json", rows)
    summaries = {name: {**summarize(values), "macro_f1_ci95": interval(values)}
                 for name, values in rows.items()}
    selected = summaries["selected_guarded"]
    gain = selected["macro_f1"] - summaries["frozen_guarded"]["macro_f1"]
    save("result.json", dict(
        best_step=best, final_step=STEPS, holdout_removals=removals, holdout=summaries,
        guarded_macro_f1_gain=gain,
        guarded_gain_ci95=interval(rows["selected_guarded"], rows["frozen_guarded"]),
        accepted=dict(f1_gain=gain >= 0.10,
                      fewer_requests=selected["mean_requests"] < summaries["all_evidence"]["mean_requests"],
                      all_guard_compliant=selected["guard_compliance"] == 1.0),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))


def main():
    cpu = load("gate0.json")
    if not cpu["gate0_passed"]:
        raise RuntimeError("CPU gate must pass before GPU startup")
    torch.manual_seed(SEED)
    policy = Policy()
    print("Model ready", flush=True)
    dev = load("dev.private.json")
    gate = gate1(policy, dev, cpu["dev_table_macro_f1"])
    save("gate1.json", gate)
    print(f"Frozen gate {'passed' if gate['gate1_passed'] else 'stopped'}, "
          f"pass@1={gate['pass1']:.4f}, pass@8={gate['pass8']:.4f}, "
          f"headroom={gate['headroom']:.4f}", flush=True)
    if gate["gate1_passed"]:
        train = load("train.private.json")
        best = optimize(policy, train, dev, gate)
        save("selection.json", dict(best_step=best, final_step=STEPS))
        holdout(policy, train, best)


if __name__ == "__main__":
    main()
