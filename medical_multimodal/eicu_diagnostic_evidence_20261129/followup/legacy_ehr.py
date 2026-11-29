"""Replay the locked EHR pipelines with a newly generated VitalDB first query."""
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from audit_metrics import attach, compare, save

SOURCE = Path(os.environ["EHR_ORIGINAL"])
RETENTION = Path(os.environ["RETENTION_ORIGINAL"])
SEED = 26112722
INSTRUCTION = (
    "Generate the first GET request for this question. The read-only tool is "
    "GET /fhir/Observation?patient=<identifier>&code=<abbreviation>. "
    "Laboratory abbreviations are MG for magnesium, GLU for glucose, K for potassium, A1C for hemoglobin A1c. "
    "Use precisely the current patient identifier and lab. Output only the GET line.\n"
)


def observation_rows(panel_path, workflow):
    resources = {}
    for item in json.loads((panel_path/"resources.json").read_text()):
        if item["resourceType"]=="Observation":
            resources.setdefault(item["subject"]["reference"],[]).append(item)
    cases = json.loads((panel_path/"cases.json").read_text())
    return [(case,workflow.observation(case, resources.get("Patient/"+case["eval_MRN"],[])))
            for case in cases]


def assessed(w, model, case, observation, valid, output=None):
    _, truth = w.b.expected(case,observation)
    assert w.b.score(case,observation,truth,truth)["full"]
    _, outcome = w.execute(model,case,observation,"induction") if valid else (None,None)
    score = w.b.score(case,observation,outcome,truth)
    return {
        "parts":[int(score["full"]),1], "correct":bool(score["full"]),
        "format":valid and outcome is not None and not score["rejected"],
        "output":[output,outcome],
    }


def main():
    sys.path.insert(0,str(SOURCE))
    import workflow as w
    from tools import action_for
    w.p.ref=w.p.scorer()
    old = observation_rows(RETENTION/"secondary",w)
    new = observation_rows(RETENTION/"later",w)
    old_build=[x for x in old if x[0]["stage"]=="build"]
    seen=Counter()
    add=[]
    for c,o in new:
        if c["stage"]=="build" and seen[c["group"]]<16:
            seen[c["group"]]+=1
            add.append((c,o))
    assert len(old_build)==len(add)==48
    model=w.fit(old_build+add)
    result={}
    for name, cases, count, correct in (
        ("eicu_potassium",old,72,72),("eicu_magnesium",new,144,140),
    ):
        tests=[x for x in cases if x[0]["stage"]=="test"]
        assert len(tests)==count
        arms={mode:[assessed(w,model,c,o,True) for c,o in tests] for mode in ("A","B","C")}
        result[name]=compare(arms,[c["eval_MRN"] for c,_ in tests],SEED)
        assert result[name]["arms"]["A"]["correct_count"]==correct
        result[name]["model_decision"]="none; supplied-receipt replay"
        save("ehr_partial.json",result)
        print(f"CPU {name} reproduction {correct}/{count}",flush=True)

    people=json.loads((SOURCE/"external_cases.json").read_text())
    assert len(people)==120 and all(len(x)==2 for x in people)
    tests=[pair for subject in people for pair in subject]
    # Preserve the original two subpanels and within-panel ordering.
    order=[k for j in range(2) for i in range(j,len(people),2) for k in (2*i,2*i+1)]
    baseline=w.fit(w.bank_rows()[0])
    import torch
    arms={}
    w.v.setup_model()
    base=w.p.model
    for mode in ("A","B","C"):
        if mode=="B":
            w.p.model=attach(base,os.environ["DIAGNOSTIC_ADAPTER"])
        context=w.p.model.disable_adapter() if mode=="C" else nullcontext()
        checkpoint=Path(f"{mode}.private.json")
        saved=json.loads(checkpoint.read_text()) if checkpoint.is_file() else []
        torch.manual_seed(w.p.SEED)
        with context,torch.inference_mode():
            for position, index in enumerate(order[len(saved):],len(saved)+1):
                case,obs=tests[index]
                messages=[dict(role="user",content=INSTRUCTION+case["instruction"])]
                actions=[]
                for _ in range(2):
                    passed,text=action_for(case,messages)
                    actions.append(text)
                    if passed:
                        break
                    messages.extend([dict(role="assistant",content=text),
                                     dict(role="user",content="Invalid or wrong query. Try again with the documented GET syntax.")])
                row=assessed(w,baseline,case,obs,passed,actions)
                row["format"]=bool(passed)  # The source protocol checks the final first-query attempt.
                saved.append(row)
                save(checkpoint,saved)
                if position%40==0:
                    print(f"VitalDB {mode} {position}/240",flush=True)
        arms[mode]=[row for _,row in sorted(zip(order,saved),key=lambda pair:pair[0])]
    result["vitaldb"]=compare(arms,[c["eval_MRN"] for c,_ in tests],SEED,draws=4000)
    for n,kind in (("vitaldb_potassium",9),("vitaldb_glucose_mean",6)):
        indices=[i for i,(case,_) in enumerate(tests) if w.d.kind(case)==kind]
        result[n]=compare({mode:[r[i] for i in indices] for mode,r in arms.items()},
                          [tests[i][0]["eval_MRN"] for i in indices],SEED,draws=4000)
    save("ehr_result.json",result)


if __name__=="__main__":
    main()
