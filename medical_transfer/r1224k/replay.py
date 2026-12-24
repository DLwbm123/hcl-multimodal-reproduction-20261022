"""Run the same graph under normal or stale receipts, with or without corroboration."""
from pathlib import Path
from copy import deepcopy
import sys,time,contextlib
import numpy as np
import torch
from transformers import AutoProcessor

R=Path.cwd()
sys.path.insert(0,str(R.parent/'r1224j'))
import run as base
from run import reg,B,D,P,A,read,write
from adapter import build,snapshot
from agent_adapter import connect
from episodic import ReferenceBackend
from memory import route
from verify import CONDITIONS,neighbors,variants,previous,remember


class Checked(base.Specialist):
    def bind(self,v):
        super().bind(v)
        self.prior=previous(self.history,self.t,v['id'])
        self.vote_counts=None

    def execute(self,name,args,state,backend):
        if name!=reg.TOOL:
            return super().execute(name,args,state,backend)
        self.validate(name,args)
        self.requests+=1
        paths=[Path(x['path']).resolve() for x in state['task_context']['files'] if x['type']=='image']
        assert self.bound_id==self.v['id'] and self.visible_text==state['question']
        assert paths==[Path(self.v['image']).resolve()]
        if self.results is None:
            z=self.encode(self.load_image(state))[None,:]
            x=self.bank[self.t]
            labels=[a['answer'] for a in self.support[self.t]]
            votes=neighbors(x,labels,z)
            clean=reg.response(route(self.t,x,labels,z)[1][0])
            self.results=variants(clean,votes,self.prior)
            self.vote_counts={key:votes.get(self.results[key].get('answer'),0)
                              for key in ('normal','stale')}
        return self.results[self.condition]


class Fork(reg.Fork):
    def generate(self,prompt,*,state):
        rt=self.runtime
        v=rt.v
        rt.bound_id=state['internal_sample_id']
        rt.visible_text=state['question']
        assert rt.bound_id==v['id']
        assert [Path(x['path']).resolve() for x in state['task_context']['files'] if x['type']=='image']==[Path(v['image']).resolve()]
        upstream=self.boundary.calls[:]
        def one(arm):
            rt.condition=arm
            self.boundary.choices=[]
            n=len(self.boundary.calls)
            answer=self.graph.generate(prompt,state=deepcopy(state))
            ep=self.graph.episodes[-1]
            assert ep['sample_id']==v['id']
            assert len(self.boundary.choices)==sum(e['node']=='process' for e in ep['events'])
            return dict(answer=answer,trace=ep,source=arm,choices=self.boundary.choices,
                        phases=upstream+self.boundary.calls[n:])
        branches={'normal':one('normal')}
        assert bool(rt.results)==any(k==reg.TOOL for k,_ in reg.actions(branches['normal']['trace']))
        for name in CONDITIONS[1:]:
            match=next((k for k in branches if not rt.results or rt.results[k]==rt.results[name]),None)
            branches[name]=branches[match] if match is not None else one(name)
        prefix=reg.causal_prefix(branches['normal']['trace'])
        self.data=dict(branches=branches,results=rt.results,prior_available=bool(rt.prior),
                       votes=rt.vote_counts,actual_calls=len(self.boundary.calls),
                       same_prefix=all(reg.causal_prefix(a['trace'])==prefix for a in branches.values()))
        return branches['normal']['answer']


def main():
    torch.manual_seed(241232)
    inputs=read(B/'inputs.json')[:146]
    assert len(inputs)==146 and all(set(v)=={'id','image','question','visible_context'} for v in inputs)
    backend=reg.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
        torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
        temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not p.requires_grad for p in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=Checked(out/'artifacts',backend._model,proc,read(B/'support.json'))
    runtime.history={}
    with np.load(D/'bank.npz') as bank:
        runtime.bank={t:bank[str(t)] for t in range(8)}
    io=base.Factorized(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    io.controller=base.Controller(backend)
    pipe=build(R,out,io,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']}
              for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,io,out/'trace.jsonl',runtime,P,registry=registry)
    graph.tools={reg.TOOL:reg.DESCRIPTION,**graph.tools}
    assert len(graph.tools)==7
    fork=Fork(graph,runtime,io)
    pipe.model.graph=fork
    before=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            saved=read(dest)
            assert saved['id']==v['id']
            remember(runtime.history,saved)
            continue
        runtime.bind(v);fork.data=None
        e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        io.calls.clear()
        start=time.monotonic()
        with (out/'private.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        d=fork.data
        assert d and d['branches']['normal']['answer']==(pred.get('answer') or '')
        elapsed=time.monotonic()-start
        record=dict(id=v['id'],t=runtime.t,seconds=elapsed,**d)
        write(dest,record)
        remember(runtime.history,record)
        print('episode',i+1,'requested',int(bool(d['results'])),'matched',int(d['same_prefix']),
              'calls',len(io.calls),'sec',round(elapsed,2),flush=True)
    assert before==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
