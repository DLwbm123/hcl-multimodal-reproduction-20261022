"""Shared upstream planning, three action scores, one graph per distinct selected tool."""
from pathlib import Path
from copy import deepcopy
import contextlib, time
import torch, numpy as np
from transformers import AutoProcessor
from evidence import VARIANTS, WithHistory, SPECIALIST
from run import reg, Factorized, Specialist, B, D, P, A, read, write
from adapter import build,snapshot
from agent_adapter import connect
from episodic import ReferenceBackend
from memory import route
from queries import QUESTIONS

R=Path.cwd()


class RequestTool(Specialist):
    def bind(self,v):
        super().bind(v)
        self.readout=None

    def execute(self,name,args,state,backend):
        if name!=SPECIALIST:
            return super().execute(name,args,state,backend)
        self.validate(name,args)
        paths=[Path(x['path']).resolve() for x in state['task_context']['files'] if x['type']=='image']
        assert self.bound_id==self.v['id'] and self.visible_text==state['question']
        assert paths==[Path(self.v['image']).resolve()]
        self.requests+=1
        if self.readout is None:
            x=self.encode(self.load_image(state))[None,:]
            labels=[a['answer'] for a in self.support[self.t]]
            self.readout=route(self.t,self.bank[self.t],labels,x)[1][0]
        return reg.response(self.readout)


class Fork(reg.Fork):
    def generate(self,prompt,*,state):
        rt=self.runtime
        v=rt.v
        rt.bound_id=state['internal_sample_id']
        rt.visible_text=state['question']
        assert rt.bound_id==v['id']
        assert [Path(x['path']).resolve() for x in state['task_context']['files'] if x['type']=='image']==[Path(v['image']).resolve()]
        visible={'question':state['question'],'task_context':{'files':state['task_context']['files']}}
        table=self.boundary.controller.compare(visible,self.cards[rt.t],self.shift)
        assert tuple(table)==VARIANTS and table['forced']['tool']==SPECIALIST
        upstream=self.boundary.calls[:]
        branches={}
        reuse={}
        first_slots=0
        physical_acts=0
        for arm,choice in table.items():
            name=choice['tool']
            if name in reuse:
                branches[arm]=branches[reuse[name]]
                continue
            reuse[name]=arm
            self.boundary.choices=[]
            self.boundary.controller.first=choice
            n=len(self.boundary.calls)
            answer=self.graph.generate(prompt,state=deepcopy(state))
            ep=self.graph.episodes[-1]
            assert ep['sample_id']==v['id']
            choices=self.boundary.choices
            assert len(choices)==sum(e['node']=='process' for e in ep['events'])
            first_slots+=sum(c is choice for c in choices)
            physical_acts+=len(choices)
            if reg.actions(ep):
                assert reg.actions(ep)[0][0]==name
            branches[arm]=dict(answer=answer,trace=ep,source=arm,
                               phases=upstream+self.boundary.calls[n:])
        assert rt.readout is not None
        self.data=dict(branches=branches,first=table,visual=rt.readout,
            prefill=3+physical_acts-first_slots,generations=len(self.boundary.calls)-physical_acts,
            executed=len(reuse),shift=self.shift)
        return branches['history']['answer']


def main():
    torch.manual_seed(241236)
    inputs=read('inputs.json')
    shifts=read('shifts.json')
    assert len(inputs)==len(shifts)==164
    assert all(set(v)=={'id','image','question','visible_context'} for v in inputs)
    backend=reg.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
        torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
        temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not p.requires_grad for p in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=RequestTool(out/'artifacts',backend._model,proc,read(B/'support.json'))
    with np.load(D/'bank.npz') as bank:
        runtime.bank={t:bank[str(t)] for t in range(8)}
    io=Factorized(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    io.controller=WithHistory(backend)
    pipe=build(R,out,io,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']}
              for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,io,out/'trace.jsonl',runtime,P,registry=registry)
    graph.tools={reg.TOOL:reg.DESCRIPTION,**graph.tools}
    assert len(graph.tools)==7 and reg.TOOL==SPECIALIST
    fork=Fork(graph,runtime,io)
    fork.cards=read('cards.json')
    pipe.model.graph=fork
    before=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            prior=read(dest)
            assert prior['id']==v['id'] and prior['shift']==shifts[i]
            continue
        runtime.bind(v);fork.data=None;fork.shift=shifts[i]
        assert runtime.t==QUESTIONS.index(v['question'])
        e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        io.calls.clear()
        start=time.monotonic()
        with (out/'private.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        d=fork.data
        assert d and d['branches']['history']['answer']==(pred.get('answer') or '')
        elapsed=time.monotonic()-start
        write(dest,dict(id=v['id'],t=runtime.t,seconds=elapsed,**d))
        print('episode',i+1,'branches',d['executed'],'seconds',round(elapsed,2),flush=True)
    assert before==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
