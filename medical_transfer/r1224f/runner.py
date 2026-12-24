"""Learn when to make a procedural tool suggestion, then collect blinded forked actions."""
from pathlib import Path
import importlib.util,sys,contextlib,time,json
import torch,numpy as np
from PIL import Image
from transformers import AutoProcessor
R=Path.cwd();D=R.parent/'r1224d';B=R.parent/'r1224b'
sys.path.insert(0,str(B))
spec=importlib.util.spec_from_file_location('registered',D/'runner.py')
reg=importlib.util.module_from_spec(spec);spec.loader.exec_module(reg)
from adapter import build,SHORT_ANSWER,snapshot
from agent_adapter import connect
from episodic import ReferenceBackend
from medical_hcl.evaluation import score_case
from memory import route
from advice import train,choose
from queries import QUESTIONS
A=reg.A;P=reg.P;read=reg.read;write=reg.write

GUIDE="""
Procedure from earlier tool-use feedback, not a fact about this image:
The specialist can check the exact current question. Recommended first action:
{"tool":"inspect_with_feedback","arguments":{}}
If the specialist returns status ok and a sufficient answer, prefer {"finish":true} without repeating the query. If it abstains, use an appropriate general image tool. Choose the action that best addresses the request, using the exact JSON contract.
"""
class BoundTool(reg.FeedbackTool):
    """Keep both identities intact when the interface edits punctuation or spelling."""
    def execute(self,name,args,state,backend):
        if name==reg.TOOL:
            assert self.bound_id==self.v['id']
            assert state['question']==self.visible_text
            # The classifier always belongs to the original request. Only its private
            # state copy receives that key. The controller still sees its prior text.
            state={**state,'question':self.v['question']}
        return super().execute(name,args,state,backend)


class BoundFork(reg.Fork):
    def generate(self,prompt,*,state):
        v=self.runtime.v
        assert state['internal_sample_id']==v['id']
        assert [Path(x['path']).resolve() for x in state['task_context']['files'] if x['type']=='image']==[Path(v['image']).resolve()]
        self.runtime.bound_id=state['internal_sample_id']
        self.runtime.visible_text=state['question']
        answer=super().generate(prompt,state=state)
        self.data['changed_surface']=state['question'].splitlines()[0].strip()!=v['question']
        return answer


class Guided(reg.base.Boundary):
    def generate(self,prompt,*,state):
        phase=state.get('router_phase')
        if phase=='graph_controller':prompt+=GUIDE
        if phase=='graph_finalize':
            prompt+='\nAn ok result from inspect_with_feedback is a specialist assessment of the CURRENT image. Give it priority over historical cases. An abstention conveys no finding. Return only the requested short answer.'
        return super().generate(prompt,state=state)

def fit(boundary,runtime,inputs,out):
    if Path('locked.json').exists():
        locked=read('locked.json')
        assert list(locked)==[e['id'] for e in inputs]
        return locked
    dest=R/'training';dest.mkdir(exist_ok=True)
    trained=[];advice={}
    for t,rows in enumerate(runtime.support):
        direct=[];X=runtime.bank[t]
        for j,x in enumerate(rows):
            path=dest/f'{t}_{j:02d}.json'
            if not path.exists():
                with (out/'fit.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
                    answer=boundary.generate(x['question']+'\n'+SHORT_ANSWER,
                             state={'router_phase':'direct_support','image':x['image'],'max_new_tokens':512}).strip()
                write(path,{'id':x['id'],'answer':answer})
            record=read(path);assert record['id']==x['id'];direct.append(record['answer'])
            if j%24==0:print('support',t,j,flush=True)
        def grade(i,answer):
            return score_case({**rows[i],'task_name':'visual_qa'},answer,())[1]
        gains,details=train(X,[x['answer'] for x in rows],direct,grade)
        trained.append(details)
        batch=[v for v in inputs if v['question']==QUESTIONS[t]]
        if batch:
            features=[]
            for v in batch:
                with Image.open(v['image']) as im:features.append(runtime.encode(im.convert('RGB')))
            decisions=choose(X,np.stack(features),gains)
            for v,d in zip(batch,decisions):advice[v['id']]=d
        print('fit',t,details,flush=True)
    locked={e['id']:advice[e['id']] for e in inputs}
    write('fit.json',trained)
    write('locked.json',locked)
    return locked

def main():
    inputs=read(B/'inputs.json')[128:]
    assert len(inputs)==128 and all(set(x)=={'image','id','question','visible_context'} for x in inputs)
    torch.manual_seed(241228)
    backend=reg.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not x.requires_grad for x in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=BoundTool(out/'artifacts',backend._model,proc,read(B/'support.json'))
    with np.load(D/'bank.npz') as data:runtime.bank={t:data[str(t)] for t in range(len(QUESTIONS))}
    boundary=Guided(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    locked=fit(boundary,runtime,inputs,out)
    print('locked recommendations',sum(a['local'] for a in locked.values()),flush=True)
    pipe=build(R,out,boundary,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']} for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,boundary,out/'trace.jsonl',runtime,P,registry=registry)
    graph.tools={reg.TOOL:reg.DESCRIPTION,**graph.tools}
    assert len(graph.tools)==7
    fork=BoundFork(graph,runtime,boundary);pipe.model.graph=fork
    state=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,v in enumerate(inputs,start=128):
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
