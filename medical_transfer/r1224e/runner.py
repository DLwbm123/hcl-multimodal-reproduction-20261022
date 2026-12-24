"""Route user requests semantically, without supplying source intent or correct answers."""
import sys,time,contextlib,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor
from toolspec import prompt,validate,NAMES,FALLBACK
R=Path.cwd()
B=R.parent/'r1224b'
sys.path.insert(0,str(B))
import importlib.util
spec=importlib.util.spec_from_file_location('base',B/'runner.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from queries import QUESTIONS,SEED
from memory import route
from vision_tools import VisionTools
from agent_adapter import connect
from adapter import build,snapshot,SHORT_ANSWER
from hcl.models import LocalTransformersModel
from episodic import ReferenceBackend
A=base.A;P=base.P;read=base.read;write=base.write
def main():
    torch.manual_seed(241227)
    inputs=read('inputs.json')
    assert len(inputs)==240 and all(set(x)=={'id','image','visible_context','question'} and x['question'] not in QUESTIONS for x in inputs)
    backend=LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    model=backend._model
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    support=read(B/'support.json')
    with np.load(R.parent/'r1224d/bank.npz') as data:
        bank={t:data[str(t)] for t in range(len(QUESTIONS))}
    for t in range(len(QUESTIONS)):
        assert len(support[t])==len(bank[t])==96 and all(x['question']==QUESTIONS[t] for x in support[t])
    boundary=base.Boundary(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    pipe=build(R,out,boundary,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']} for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,boundary,out/'trace.jsonl',VisionTools(out/'artifacts'),P,registry=registry)
    state=snapshot(pipe)
    @torch.inference_mode()
    def acquire(v,name):
        if name not in NAMES:return {}
        t=NAMES.index(name)
        with Image.open(v['image']) as im:
            b=proc.image_processor(images=[im.convert('RGB')],return_tensors='pt').to(model.device)
        z=model.visual(b.pixel_values.to(model.dtype),grid_thw=b.image_grid_thw).float().mean(0).cpu().numpy()[None,:]
        results={}
        for n in [24,96]:
            gate,rows=route(t,bank[t][:n],[x['answer'] for x in support[t][:n]],z)
            results[str(n)]=rows[0]
        return results
    queries=list(dict.fromkeys(x['question'] for x in inputs))
    assert len(queries)==28
    if not Path('actions.json').exists():
        actions={}
        for i,q in enumerate(queries):
            with (out/'private.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
                raw=boundary.generate(prompt(q,QUESTIONS),state={'router_phase':'graph_controller','max_new_tokens':128})
            actions[q]=dict(raw=raw,name=validate(raw))
        write('actions.json',actions)
    actions=read('actions.json')
    assert list(actions)==queries
    print('text actions ready',len(actions),'invalid',sum(r['name'] is None for r in actions.values()),flush=True)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            assert read(dest)['id']==v['id']
            continue
        started=time.monotonic();name=actions[v['question']]['name']
        memory=acquire(v,name)
        auto=bool(memory and memory['96']['auto'])
        e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        n=len(graph.episodes)
        with (out/'private.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
            direct=boundary.generate(v['question']+'\n'+SHORT_ANSWER,state={'router_phase':'graph_finalize','max_new_tokens':512,'image':v['image']}).strip()
            boundary.calls.clear()
            pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        assert len(graph.episodes)==n+1
        trace=graph.episodes[-1]
        assert trace['sample_id']==v['id']
        gn=pred.get('answer') or ''
        write(dest,dict(id=v['id'],selected=name,memory=memory,direct=direct,
                        graph=gn,answer=memory['96']['memory'] if auto else gn,
                        phases=boundary.calls,trace=trace,seconds=time.monotonic()-started))
        print('episode',i+1,trace['status'],len(boundary.calls),round(time.monotonic()-started,1),flush=True)
    assert state==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
