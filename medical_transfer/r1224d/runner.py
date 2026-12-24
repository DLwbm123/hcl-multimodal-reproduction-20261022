"""Replay the same HCL graph with graded, model-requested feedback access."""
import sys,contextlib,time,os
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
R=Path.cwd()
B=R.parent/'r1224b'
# runner.py also exists here. Load only the shared frozen-graph adapter by path.
import importlib.util
sys.path.insert(0,str(B))
spec=importlib.util.spec_from_file_location('frozen_base',B/'runner.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from queries import QUESTIONS,SEED
from memory import route
from graph_agent import GraphAgentModel
from vision_tools import VisionTools
from agent_adapter import connect
from adapter import build,snapshot
from hcl.models import LocalTransformersModel
from episodic import ReferenceBackend
A=base.A;P=base.P;read=base.read;write=base.write
TOOL='inspect_with_feedback'
DESCRIPTION=('Specialist image tool for the CURRENT question. It examines the current image using a visual classifier fitted on corrected prior cases for this question. '
             'Returns a short proposed answer or abstains when unreliable. If it abstains, use another tool as needed. Do not repeat it. arguments: {}.')
EMPTY={'status':'abstain'}
def response(item):
    if not item['auto']:return EMPTY
    return {'status':'ok','answer':item['memory']}

class FeedbackTool(VisionTools):
    def __init__(self,path,model,proc,support):
        super().__init__(path)
        self.descriptions={TOOL:DESCRIPTION,**VisionTools.descriptions}
        self.model=model;self.proc=proc;self.support=support
        self.bank={};self.clock=0;self.training_feats={}
    @torch.inference_mode()
    def encode(self,img):
        b=self.proc.image_processor(images=[img],return_tensors='pt').to(self.model.device)
        f=self.model.visual(b.pixel_values.to(self.model.dtype),grid_thw=b.image_grid_thw)
        return f.float().mean(0).cpu().numpy()
    def train_feature(self,x):
        p=x['image']
        if p not in self.training_feats:
            with Image.open(p) as im:self.training_feats[p]=self.encode(im.convert('RGB'))
        return self.training_feats[p]
    def prepare(self):
        save=R/'bank.npz'
        if save.exists():
            with np.load(save) as old:
                self.bank={t:old[str(t)] for t in range(len(QUESTIONS))}
            return
        for t,examples in enumerate(self.support):
            assert len(examples)==96 and all(x['question']==QUESTIONS[t] for x in examples)
            self.bank[t]=np.stack([self.train_feature(x) for x in examples])
            print('prepared',t,flush=True)
        np.savez('bank_tmp.npz',**{str(t):z for t,z in self.bank.items()})
        Path('bank_tmp.npz').replace(save)
        self.training_feats.clear()
    def bind(self,v):
        self.v=v;self.t=QUESTIONS.index(v['question'])
        self.results=None;self.condition='full';self.requests=0
    def validate(self,name,args):
        if name!=TOOL:return super().validate(name,args)
        if args!={}:raise ValueError('inspect_with_feedback takes empty arguments')
    def execute(self,name,args,state,backend):
        if name!=TOOL:return super().execute(name,args,state,backend)
        self.validate(name,args)
        self.requests+=1
        paths=[x['path'] for x in state['task_context']['files'] if x.get('type')=='image']
        assert len(paths)==1 and Path(paths[0]).resolve()==Path(self.v['image']).resolve()
        assert state['question'].splitlines()[0].strip()==self.v['question']
        if self.results is None:
            x=self.encode(self.load_image(state))[None,:]
            self.results={'masked':EMPTY}
            for n,arm in [(96,'full'),(24,'small')]:
                labels=[a['answer'] for a in self.support[self.t][:n]]
                gate,rows=route(self.t,self.bank[self.t][:n],labels,x)
                self.results[arm]=response(rows[0])
        return self.results[self.condition]

def actions(episode):
    return [(e['tool'],e['args']) for e in episode['events'] if e['node']=='execute']
def causal_prefix(episode):
    seen=[]
    for e in episode['events']:
        if e['node']=='process':seen.append(e['raw'])
        if e['node']=='execute':
            seen.append([e['tool'],e['args']])
            if e['tool']==TOOL:break
            seen.append(e['result'])
    return seen

class Fork:
    """One upstream HCL call; only the observation differs across downstream executions."""
    def __init__(self,graph,runtime,boundary):
        self.graph=graph;self.runtime=runtime;self.boundary=boundary
        self.trace_path=graph.trace_path
    def generate(self,prompt,*,state):
        branches={};start=len(self.boundary.calls);upstream=self.boundary.calls[:]
        def run(arm):
            self.runtime.condition=arm
            n=len(self.boundary.calls)
            answer=self.graph.generate(prompt,state=deepcopy(state))
            ep=self.graph.episodes[-1]
            assert ep['sample_id']==self.runtime.v['id']
            return dict(answer=answer,trace=ep,phases=upstream+self.boundary.calls[n:],source=arm)
        branches['full']=run('full')
        assert bool(self.runtime.results)==any(n==TOOL for n,a in actions(branches['full']['trace']))
        for arm in ('small','masked'):
            match=next((k for k in branches if not self.runtime.results or self.runtime.results[arm]==self.runtime.results[k]),None)
            if match is not None:
                branches[arm]=branches[match]
            else:
                branches[arm]=run(arm)
        self.data=dict(branches=branches,actual_calls=len(self.boundary.calls),
                       results=self.runtime.results,
                       same_prefix=all(causal_prefix(b['trace'])==causal_prefix(branches['full']['trace']) for b in branches.values()))
        return branches['full']['answer']

def main():
    torch.manual_seed(SEED)
    inputs=read(B/'inputs.json')
    assert len(inputs)==256 and all(set(x)=={'image','id','question','visible_context'} for x in inputs)
    backend=LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not x.requires_grad for x in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=FeedbackTool(out/'artifacts',backend._model,proc,read(B/'support.json'))
    runtime.prepare()
    boundary=base.Boundary(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    pipe=build(R,out,boundary,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']} for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,boundary,out/'trace.jsonl',runtime,P,registry=registry)
    assert isinstance(graph,GraphAgentModel)
    graph.tools={TOOL:DESCRIPTION,**graph.tools}
    assert len(graph.tools)==7 and list(graph.tools)[0]==TOOL
    fork=Fork(graph,runtime,boundary);pipe.model.graph=fork
    state=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            assert read(dest)['id']==v['id']
            continue
        runtime.bind(v);fork.data=None
        e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        boundary.calls.clear();start=time.monotonic()
        with (out/'private.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
            pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        d=fork.data
        assert d and d['branches']['full']['answer']==(pred.get('answer') or '')
        write(dest,dict(id=v['id'],t=runtime.t,seconds=time.monotonic()-start,**d))
        print('episode',i+1,'requested',int(bool(d['results'])),'matched',int(d['same_prefix']),'calls',len(boundary.calls),'sec',round(time.monotonic()-start,2),flush=True)
    assert state==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
