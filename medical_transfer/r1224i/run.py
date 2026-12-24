"""Replay the original state up to finalization. Vary only attached references."""
import contextlib,sys,time
from pathlib import Path
from binding import Request, build_plan, history, ids, read, ORIGIN
R=Path.cwd()
sys.path.insert(0,str(R.parent/'r1224b'))
import runner as base
import torch
from adapter import build,snapshot
from episodic import ReferenceBackend
from agent_adapter import connect
from vision_tools import VisionTools

P=base.P
write=base.write


class Paired(base.Boundary):
    def bind(self, row, records, registry):
        self.row=row
        self.records=records
        self.registry=registry
        v=row['input']
        self.request=Request(v['task_id'],v['question'],v['image'])
        self.outputs=None

    def generate(self,prompt,*,state):
        if state.get('router_phase')!='graph_finalize':
            return super().generate(prompt,state=state)
        assert self.outputs is None
        old=state.get('reference_examples',[])
        new=self.request.lookup(state,self.records,self.registry)
        assert ids(old)==self.row['old'] and ids(new)==self.row['new']
        self.outputs={}
        for key,refs,images in [('original',old,True),('bound',new,True),('text',new,False)]:
            branch={**state,'reference_examples':refs,'reference_images_enabled':images}
            self.outputs[key]=super().generate(prompt,state=branch).strip()
        return self.outputs['original']


def main():
    torch.manual_seed(241231)
    audit,plan=build_plan()
    assert audit['matched']==100 and len(plan)==19
    saved,registry=history()
    backend=base.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
            torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
            temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not x.requires_grad for x in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    io=Paired(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    pipe=build(R,out,io,'N',P,read(P['old_state']),saved=saved)
    graph=connect(pipe,io,out/'trace.jsonl',VisionTools(out/'artifacts'),P,registry=registry)
    initial=snapshot(pipe)
    store=R/'episodes';store.mkdir(exist_ok=True)
    for i,row in enumerate(plan):
        v=row['input'];dest=store/f'{i:03d}.json'
        if dest.exists():
            assert read(dest)['id']==v['id']
            continue
        io.bind(row,pipe.memory.raw.records,registry)
        io.calls.clear()
        start=time.monotonic()
        with (out/'private.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            pred=pipe._predict([v],update_memory=False,progress_label='confirmation')[0]
        ep=graph.episodes[-1]
        assert ep['sample_id']==v['task_id']
        if io.outputs is None:
            assert ep['status']!='completed'
            io.outputs={k:'' for k in ('original','bound','text')}
        assert (pred.get('answer') or '')==io.outputs['original']
        sec=time.monotonic()-start
        write(dest,dict(id=v['id'],answers=io.outputs,trace=ep,seconds=sec,phases=io.calls))
        print('episode',i+1,'status',ep['status'],'calls',len(io.calls),'sec',round(sec,2),flush=True)
    assert initial==snapshot(pipe)
    write('done.json',dict(unchanged=True,episodes=len(plan),lookup=audit,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
