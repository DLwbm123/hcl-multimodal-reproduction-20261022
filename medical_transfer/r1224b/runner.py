"""Locked early return or escalation to the prior read-only graph. Also collect paired counterfactuals."""
import os,sys,json,time,contextlib
from pathlib import Path
from queries import QUESTIONS,SEED
from memory import route
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    dest=Path(p);tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False))
    tmp.replace(dest)
R=Path.cwd();A=R.parent/'agent_visual_20261115'
P=read(A/'protocol.json')
sys.path[:0]=[str(A/'code')]+P['python_paths']
from adapter import build,snapshot,SHORT_ANSWER
from integration import CoordinateBoundary
from agent_adapter import connect
from vision_tools import VisionTools
from episodic import ReferenceBackend
from hcl.models import LocalTransformersModel,_state_phase

class Boundary(CoordinateBoundary):
    scope='evaluation'
    def __init__(self,*args):
        super().__init__(*args)
        self.vqa_ids=set();self.calls=[]
    def prepare_example(self,e):
        v=super().prepare_example(e)
        if e['task_name']=='visual_qa':
            self.vqa_ids.add(str(e['task_id']))
            v['question']+='\n'+SHORT_ANSWER
        return v
    def generate(self,prompt,*,state):
        phase=_state_phase(state)
        self.calls.append(phase)
        original=self.config.system_prompt
        if phase=='graph_controller':
            self.config.system_prompt='You select a tool action. Output exactly one JSON object matching the provided action contract. Never answer the medical question in this role.'
        elif phase=='graph_finalize':
            self.config.system_prompt='You answer medical visual questions concisely in the requested answer format. Do not output tool calls or JSON action wrappers.'
        try:return super().generate(prompt,state=state)
        finally:self.config.system_prompt=original

def precompute(model,inputs):
    if Path('decisions.json').exists():
        rows=read('decisions.json')
        assert list(rows)==[x['id'] for x in inputs]
        return rows
    bank=read('support.json')
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    cache={}
    @torch.inference_mode()
    def feature(x):
        path=x['image']
        if path not in cache:
            with Image.open(path) as im:
                b=proc.image_processor(images=[im.convert('RGB')],return_tensors='pt').to(model.device)
            f=model.visual(b.pixel_values.to(model.dtype),grid_thw=b.image_grid_thw)
            cache[path]=f.float().mean(0).cpu().numpy()
        return cache[path]
    decisions={x['id']:{} for x in inputs}
    gates=[]
    for t,q in enumerate(QUESTIONS):
        support=bank[t]
        assert len(support)==96 and all(x['question']==q for x in support)
        evaluation=[x for x in inputs if x['question']==q]
        X=np.stack([feature(x) for x in support])
        Z=np.stack([feature(x) for x in evaluation])
        labels=[x['answer'] for x in support]
        for n in [24,96]:
            gate,results=route(t,X[:n],labels[:n],Z)
            gates.append(dict(task=t,n=n,**gate))
            for v,row in zip(evaluation,results):decisions[v['id']][str(n)]=row
            print('rule',t,n,gate,flush=True)
    write('rules.json',gates)
    write('decisions.json',decisions)
    return decisions

def main():
    inputs=read('inputs.json')
    assert len(inputs)==256 and all(set(x)=={'image','id','question','visible_context'} for x in inputs)
    torch.manual_seed(SEED)
    backend=LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not x.requires_grad for x in backend._model.parameters())
    print('model loaded',flush=True)
    decisions=precompute(backend._model,inputs)
    print('all routing choices locked',flush=True)
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    boundary=Boundary(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    pipe=build(R,out,boundary,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']} for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,boundary,out/'trace.jsonl',VisionTools(out/'artifacts'),P,registry=registry)
    state=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            assert read(dest)['id']==v['id']
            continue
        # The old graph is shadow execution on automatic cases, online fallback otherwise.
        choice=decisions[v['id']]['96']
        action='return_memory' if choice['auto'] else 'call_graph'
        episode_input={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        boundary.calls.clear();n=len(graph.episodes);start=time.monotonic()
        with (out/'private.log').open('a') as f, contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
            pred=pipe._predict([episode_input],update_memory=False,progress_label='confirmation')[0]
        assert len(graph.episodes)==n+1
        trace=graph.episodes[-1]
        ans=pred.get('answer') or ''
        assert trace['sample_id']==v['id']
        write(dest,dict(id=v['id'],t=QUESTIONS.index(v['question']),action=action,
                        graph=ans,answer=choice['memory'] if choice['auto'] else ans,
                        phases=boundary.calls,trace=trace,seconds=time.monotonic()-start))
        print('episode',i+1,trace['status'],len(boundary.calls),round(time.monotonic()-start,1),flush=True)
    assert state==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
