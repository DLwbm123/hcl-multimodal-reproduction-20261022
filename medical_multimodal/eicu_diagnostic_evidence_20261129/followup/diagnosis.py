"""Post-hoc diagnosis controls. Model weights remain frozen throughout."""
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from peft import load_peft_weights, set_peft_model_state_dict

from audit import LABELS
from cohort import SEED, save
from diagnostic_env import ACTIONS, Episode, REQUIRED
from policy import Policy
from prepare import table_model, targets
from run_v2 import CHUNK, evaluate, interval, load, rollout, summarize

GRID = tuple(i / 2 for i in range(-8, 9))
ZERO = (0.0,) * len(LABELS)
ALWAYS_PASS = "You are a helpful assistant."


class ReplayScores:
    """Reuse raw frozen model scores when code revisits an identical state."""
    def __init__(self, model):
        self.model = model
        self.cache = {}

    @lru_cache(maxsize=16000)
    def prefix(self, text, guidance):
        messages = []
        if guidance:
            messages.append({"role":"system", "content":ALWAYS_PASS + "\n\n" + guidance})
        messages.append({"role":"user", "content":text})
        prompt = self.model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tuple(self.model.tokenizer.encode(prompt, add_special_tokens=False))

    def scores(self, states):
        missing = [state for state in states if state not in self.cache]
        if missing:
            for state, raw in zip(missing, self.model.scores(missing), strict=True):
                self.cache[state] = raw.cpu()
        return [self.cache[state] for state in states]


class Configured:
    def __init__(self, replay, bias=ZERO, guidance=""):
        self.replay, self.bias, self.guidance = replay, bias, guidance

    def prefix(self, episode):
        return self.replay.prefix(episode.prompt(), self.guidance)

    def scores(self, states):
        raw = self.replay.scores(states)
        if self.bias == ZERO:
            return raw
        return [correct(score, state[1], self.bias) for state, score in zip(states, raw, strict=True)]


def correct(scores, legal, bias):
    """Change only the selected legal diagnosis, after the original kind decision."""
    greedy = int(scores.argmax())
    if ACTIONS[legal[greedy]][0] == "request":
        return scores
    choices = [(i, LABELS.index(ACTIONS[a][1])) for i, a in enumerate(legal)
               if ACTIONS[a][0] == "diagnose"]
    indices, labels = tuple(zip(*choices))
    scores_with_bias = scores[list(indices)] + scores.new_tensor([bias[i] for i in labels])
    winner = indices[int(scores_with_bias.argmax())]
    if winner == greedy:
        return scores
    # Evaluation uses argmax; retain the winning raw score and all request scores.
    out = scores.clone()
    original_max = scores[greedy]
    for index in indices:
        if index != winner and out[index] == original_max:
            out[index] = torch.nextafter(original_max, original_max.new_tensor(float("-inf")))
    out[winner] = original_max
    return out


def fit_bias(replay, dev, label):
    history = []
    scores = {}
    bias = ZERO
    for cycle in range(3):
        for axis in range(1, len(LABELS)):
            current = bias
            candidates = []
            for value in GRID:
                trial = current[:axis] + (value,) + current[axis+1:]
                if trial not in scores:
                    policy = Configured(replay, trial)
                    scores[trial] = summarize(evaluate(policy, dev, guarded=True))
                candidates.append(trial)
            def key(x):
                return (scores[x]["macro_f1"], -sum(map(abs, x)), x == current)
            bias = max(candidates, key=key)
            history.append({"round":cycle+1, "coordinate":LABELS[axis], "bias":list(bias),
                            "macro_f1":scores[bias]["macro_f1"]})
            print(f"{label} round {cycle+1} {LABELS[axis]}: {scores[bias]['macro_f1']:.4f}, "
                  f"{len(replay.cache)} scored states", flush=True)
            save(label + "_progress.json", {"history":history})
    assert bias[0] == 0
    return bias, scores[bias], history


def demos(train):
    model = table_model().fit(train, targets(train))
    labels = list(model.classes_)
    probabilities = model.predict_proba(train)
    predicted = model.predict(train)
    chosen = []
    for label in LABELS:
        correct_indices = [i for i, case in enumerate(train)
                           if case["label"] == label and predicted[i] == label]
        correct_indices.sort(key=lambda i: -probabilities[i, labels.index(label)])
        assert len(correct_indices) >= 2
        chosen.extend(correct_indices[:2])
    sections = ["Reference examples from the training split. Diagnose only the current patient."]
    for index in chosen:
        row = train[index]
        sections.append(" ".join(
            [line for panel in REQUIRED[row["label"]] for line in row["text"][panel]
             if not line.endswith("not measured")]) + f" Reference diagnosis: {row['label']}.")
    return "\n".join(sections), chosen


def approve(candidate, current):
    return (candidate["macro_f1"] > current["macro_f1"] and
            candidate["guard_compliance"] >= current["guard_compliance"])


def failed_examples(current, train):
    rows = evaluate(current, train, guarded=True)
    randomizer = random.Random(SEED)
    counts, examples = {}, []
    for label in LABELS:
        candidates = [(case, row) for case, row in zip(train, rows, strict=True)
                      if case["label"] == label and not row["correct"]]
        counts[label] = len(candidates)
        if len(candidates) < 4:
            continue
        for case, row in randomizer.sample(candidates, 4):
            evidence = {panel: [line[:130] for line in case["text"][panel]
                                if not line.endswith("not measured")][:5]
                        for panel, _ in row["requests"]}
            examples.append({"reference":label, "predicted":row["prediction"],
                             "request_order":[p for p, _ in row["requests"]], "evidence":evidence})
    return examples, counts


def propose(policy, failures, focus):
    text = ("Develop one reusable diagnostic note of at most 150 English words for a retrospective "
            "five-class ICU evidence-seeking benchmark. Return plain text only. Summarize "
            "general patterns across the training mistakes. Omit exact patient values, "
            "identifiers, diagnosis instructions outside the five labels, and treatment advice. "
            f"Focus on {focus}.\nTraining errors:\n" + json.dumps(failures))
    model = policy.base
    user = [{"role":"user","content":text}]
    tokens = policy.tokenizer.apply_chat_template(user, add_generation_prompt=True, return_tensors="pt").cuda()
    output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                            do_sample=False, max_new_tokens=300, pad_token_id=policy.tokenizer.pad_token_id)
    return policy.tokenizer.decode(output[0, tokens.shape[1]:], skip_special_tokens=True).strip()


def configure_frozen(policy, replay, train, dev):
    original = Configured(replay)
    start = summarize(evaluate(original, dev, guarded=True))
    bias, h1, trace = fit_bias(replay, dev, "H1")
    gates = [{"component":"H1", "metrics":h1, "accepted":approve(h1,start)}]
    active_bias, current = (bias, h1) if approve(h1,start) else (ZERO, start)
    demo, indices = demos(train)
    token_count = len(policy.tokenizer.encode(demo, add_special_tokens=False))
    assert token_count <= 3000
    save("demonstrations.private.json", {"indices":indices, "text":demo, "tokens":token_count})
    h2 = summarize(evaluate(Configured(replay, active_bias, demo), dev, guarded=True))
    gates.append({"component":"H2", "metrics":h2, "accepted":approve(h2,current),
                  "demonstration_tokens":token_count})
    active_text = ""
    if approve(h2,current):
        active_text, current = demo, h2

    failures, counts = failed_examples(Configured(replay, active_bias, active_text), train)
    save("failure_feedback.private.json", failures)
    chosen = None
    candidates = []
    if len(failures) == 20 and set(Counter(row["reference"] for row in failures).values()) == {4}:
        for index, focus in enumerate(("distinguishing similar presentations", "choosing informative evidence",
                                       "common label confusions and missing evidence"), 1):
            proposal = propose(policy, failures, focus)
            words = len(proposal.split())
            save(f"proposal_{index}.private.json", {"text":proposal, "word_count":words})
            result = {"id":index, "words":words, "valid":0 < words <= 150}
            if result["valid"]:
                guidance = "\n\n".join(filter(None,(active_text, "Diagnostic notes:\n" + proposal)))
                metrics = summarize(evaluate(Configured(replay, active_bias, guidance), dev, guarded=True))
                result.update(metrics=metrics, eligible=approve(metrics,current))
                if result["eligible"] and (chosen is None or metrics["macro_f1"] > chosen[1]["macro_f1"]):
                    chosen = index, metrics, guidance
            candidates.append(result)
    if chosen:
        active_text, current = chosen[2], chosen[1]
    gates.append({"component":"H3", "accepted":chosen is not None,
                  "available_training_failures":counts,"candidates":candidates,
                  "selected":chosen[0] if chosen else None})
    report = {"frozen":start, "H1_bias":list(bias), "Harness_bias":list(active_bias),
              "H1_history":trace,"gates":gates, "selected_harness_dev":current}
    save("harness.private.json", active_text)
    save("frozen_locked.json", report)
    print("H1/H2/H3 frozen configuration locked", flush=True)
    return report, active_text


def load_lora(policy):
    folder = os.environ["DIAGNOSTIC_ADAPTER"]
    set_peft_model_state_dict(policy.model, load_peft_weights(folder, device="cpu"))
    policy.model.requires_grad_(False)
    policy.model.eval()


def panel(policy, replay, cases, arms, predictions):
    configs = {}
    for name, bias, text in arms:
        for guarded in (False, True):
            key = bias, text, guarded
            path = f"{name}_{'guarded' if guarded else 'plain'}.private.json"
            if Path(path).is_file():
                rows = load(path)
            elif key in configs:
                rows = configs[key]
            else:
                evaluator = policy if bias==ZERO and not text else Configured(replay,bias,text)
                rows = evaluate(evaluator,cases,guarded=guarded)
            assert [r["label"] for r in rows] == targets(cases)
            assert all(len(row["requests"])<=5 for row in rows)
            assert not guarded or all(row["guard_compliant"] for row in rows)
            configs[key] = predictions[path.split(".")[0]] = rows
            save(path,rows)
            print(f"Holdout {path.split('.')[0]} {summarize(rows)['macro_f1']:.4f}",flush=True)


def replay_check(predictions, historical):
    keys = {"frozen_plain":"frozen","frozen_guarded":"frozen_guarded",
            "grpo_plain":"selected","grpo_guarded":"selected_guarded"}
    report={}
    for current, archived in keys.items():
        a,b=predictions[current],historical[archived]
        assert len(a)==len(b)==124 and [r["label"] for r in a]==[r["label"] for r in b]
        report[current] = {"predictions_match":sum(x["prediction"]==y["prediction"] for x,y in zip(a,b)),
                           "request_sequences_match":sum(
                               list(map(tuple,x["requests"]))==list(map(tuple,y["requests"]))
                               for x,y in zip(a,b))}
    return report


def main():
    torch.manual_seed(SEED)
    train,dev=load("train.private.json"),load("dev.private.json")
    assert (len(train),len(dev))==(297,74)
    policy=Policy()
    policy.model.requires_grad_(False)
    with torch.inference_mode():
        with policy.model.disable_adapter():
            frozen_scores=ReplayScores(policy)
            if Path("frozen_locked.json").is_file():
                frozen, guidance=load("frozen_locked.json"),load("harness.private.json")
            else:
                frozen,guidance=configure_frozen(policy,frozen_scores,train,dev)
        load_lora(policy)
        trained_scores=ReplayScores(policy)
        if Path("r1_locked.json").is_file():
            r1=load("r1_locked.json")
        else:
            bias,metrics,history=fit_bias(trained_scores,dev,"R1")
            r1={"bias":list(bias),"dev":metrics,"history":history}
            save("r1_locked.json",r1)
        print("All diagnosis configurations locked",flush=True)
        Path("holdout.started").touch(exist_ok=True)
        cases=load("holdout.private.json")
        assert len(cases)==124
        predictions={}
        with policy.model.disable_adapter():
            panel(policy,frozen_scores,cases,
                  (("frozen",ZERO,""),("H1",tuple(frozen["H1_bias"]),""),
                   ("Harness",tuple(frozen["Harness_bias"]),guidance)),predictions)
        panel(policy,trained_scores,cases,
              (("grpo",ZERO,""),("R1",tuple(r1["bias"]),"")),predictions)
        stats={k:{**summarize(rows),"macro_f1_ci95":interval(rows)}
               for k,rows in predictions.items()}
        paired={}
        for kind in ("plain","guarded"):
            for arm,reference in (("grpo","H1"),("grpo","Harness"),("R1","grpo")):
                a,b=f"{arm}_{kind}",f"{reference}_{kind}"
                paired[f"{a}_minus_{b}"]={"delta":stats[a]["macro_f1"]-stats[b]["macro_f1"],
                                           "ci95":interval(predictions[a],predictions[b])}
        archived=replay_check(predictions,load("source_traces.private.json"))
        save("diagnosis_result.json",{"post_hoc":True,"development":frozen,"R1":r1,
                                      "holdout":stats,"paired":paired,"archive_reproduction":archived})
        print("Diagnosis comparison complete",flush=True)


if __name__ == "__main__":
    main()
