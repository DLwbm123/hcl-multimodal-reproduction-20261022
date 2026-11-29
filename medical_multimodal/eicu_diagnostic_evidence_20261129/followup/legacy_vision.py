"""Read-only replay of the final Stability-HCL snapshot with adapter switches."""
from contextlib import nullcontext
import os
from pathlib import Path
import random
from statistics import mean

import torch

from audit_metrics import attach, compare, save
from hcl import cli
from hcl.evaluator import (answer_score, answer_format_compliant, _compute_coco_caption_metrics,
                           _correct_threshold, _detection_match_counts, _ptb_tokenize, _strip_answer_wrapper)
from hcl.native_geometry import NativePixelModel
from hcl.pipeline import HCLPipeline
from hcl.runtime_fail_closed import install_memory_selector_fail_closed
from screen import groups, metric, predictions_by_id, read

SOURCE = Path(os.environ["VISION_ORIGINAL"])
SEED = 26112894


def image_parts(task, examples, predictions):
    answers=predictions_by_id(predictions)
    if task=="coco_detection":
        counts=[_detection_match_counts(answers[e["task_id"]], e["answer"], e) for e in examples]
        parts=[(2*matched,predicted+gold) for matched,predicted,gold in counts]
        return parts,[answer_score(answers[e["task_id"]],e) for e in examples]
    if task=="coco_caption":
        gold={e["task_id"]:[{"caption":str(s)} for s in e["metadata"]["answers"] if str(s).strip()]
              for e in examples}
        predicted={key:[{"caption":_strip_answer_wrapper(str(value or ""))}]
                   for key,value in answers.items()}
        scores,_=_compute_coco_caption_metrics(_ptb_tokenize(gold),_ptb_tokenize(predicted))
        scorers=[scores[k] for k in ("Bleu_4","METEOR","ROUGE_L","CIDEr","SPICE") if k in scores]
        parts=[(mean(min(max(s[e["task_id"]],0.),1.) for s in scorers if e["task_id"] in s),1)
               for e in examples]
        anchor_scores=[min(max(float(scores["CIDEr"].get(e["task_id"],0.)),0.),1.) for e in examples]
        return parts,anchor_scores
    scores=[answer_score(answers[e["task_id"]],e) for e in examples]
    return [(score,1) for score in scores],scores


def rows_for(cases, predictions, parts, anchor_scores):
    answers=predictions_by_id(predictions)
    rows=[]
    for case,pair,score in zip(cases,parts,anchor_scores,strict=True):
        answer=answers[case["task_id"]]
        fmt=answer_format_compliant(answer,case["answer"],example=case)
        rows.append({"parts":list(pair),"output":answer,"format":bool(fmt),
                     "correct":bool(fmt and score>=_correct_threshold(case))})
    return rows


def main():
    original_config=read(SOURCE/"configs/fail_closed_stability_hcl.json")
    old=SOURCE/"storage/experiments/native_fail_closed_v1/stability_hcl"
    checkpoint_file=old/"checkpoint.json"
    checkpoint=read(checkpoint_file)
    assert checkpoint["continual"]["completed_stages"]==4
    assert original_config["model"]["temperature"]==0.0
    cases=groups(SOURCE/original_config["task_stream_path"],"test",100)
    assert len(cases)==4 and all(len(rows)==100 for rows in cases.values())
    for task,rows in cases.items():
        archived=checkpoint["test"][f"test:after_vqav2:{task}"]["result"]["predictions"]
        assert {x["task_id"] for x in archived}=={x["task_id"] for x in rows}
    install_memory_selector_fail_closed(HCLPipeline)
    model_config={k:v for k,v in original_config["model"].items() if k!="class_path"}
    model_config["log_path"]="model.private.log"
    model=NativePixelModel(**model_config)
    model._load()
    base=model._model
    base.requires_grad_(False)
    results={}
    aggregate_by_mode={}
    seed=int(original_config.get("seed",42))
    for mode in ("A","B","C"):
        if mode=="B":
            model._model=attach(base,os.environ["DIAGNOSTIC_ADAPTER"])
        context=model._model.disable_adapter() if mode=="C" else nullcontext()
        config=dict(original_config,storage_dir=str(Path(mode).resolve()),reset_run_on_start=False,
                    checkpoint=dict(enabled=True,resume=True,path=str(checkpoint_file)),
                    prediction_cache=dict(enabled=False))
        pipeline=cli._build_pipeline(config,model=model,base_dir=Path.cwd())
        assert pipeline.harness_version==3 and pipeline.memory.snapshot()==checkpoint["memory_snapshot"]
        version=pipeline._component_version_snapshot()
        random.seed(seed)
        torch.manual_seed(seed)
        completed={}
        with context,torch.no_grad():
            for task,items in cases.items():
                path=Path(f"{mode}.{task}.private.json")
                if path.is_file():
                    predictions=read(path)
                else:
                    predictions=pipeline._predict(items,progress_label=f"test:{task}")
                    save(path,predictions)
                parts,anchor_scores=image_parts(task,items,predictions)
                stock=metric(items,predictions)
                assert task!="coco_caption" or stock["caption_metric_source"]=="pycocoevalcap"
                assert abs(sum(n for n,_ in parts)/max(1,sum(d for _,d in parts))-stock["primary_score"])<1e-7
                completed[task]=rows_for(items,predictions,parts,anchor_scores)
                assert sum(r["correct"] for r in completed[task])==stock["correct"]
                print(f"Vision {mode} {task} {stock['primary_score']:.4f}",flush=True)
        assert pipeline._component_version_snapshot()==version and pipeline.memory.snapshot()==checkpoint["memory_snapshot"]
        aggregate_by_mode[mode]=completed
    for task,items in cases.items():
        clusters=[item["metadata"].get("image_id") or item["task_id"] for item in items]
        results[task]=compare({mode:tasks[task] for mode,tasks in aggregate_by_mode.items()},clusters,SEED,draws=2000)
        results[task]["archived_A_score"]=checkpoint["continual"]["primary_score_rows"][-1][list(cases).index(task)]
    save("vision_result.json",results)


if __name__=="__main__":
    main()
