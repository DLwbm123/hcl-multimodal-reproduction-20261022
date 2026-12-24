"""Same seven-tool graph with a position-balanced action controller."""
from pathlib import Path
import sys, contextlib, time
import torch, numpy as np
from transformers import AutoProcessor
from rotation import J, Balanced
from run import Fork as OriginalFork, Factorized, Specialist, reg, B, D, P, A, read, write
from adapter import build, snapshot
from agent_adapter import connect
from episodic import ReferenceBackend

R = Path.cwd()


class Fork(OriginalFork):
    def generate(self, prompt, *, state):
        # Freeze all real answers before reading any archived downstream choices.
        answer = super().generate(prompt, state=state)
        self.data['actual_prefills'] = self.boundary.calls.count('action_prefill') * 7
        prior = read(J / 'episodes' / f'{self.index:03d}.json')
        assert prior['id'] == self.runtime.v['id']
        probe = {}
        if prior['results'] and prior['results']['full']['status'] == 'ok':
            assert prior['same_prefix']
            visible = {'question': state['question'], 'task_context': {'files': state['task_context']['files']}}
            for key in ('full','masked'):
                events = prior['branches'][key]['trace']['events']
                a = next(e for e in events if e['node']=='execute')
                assert a['tool'] == reg.TOOL
                obs = [dict(tool=a['tool'], result=a['result'])]
                probe[key] = self.boundary.controller.decide(visible, obs)
        self.data['probe'] = probe
        return answer


def main():
    torch.manual_seed(241232)
    inputs=read(B/'inputs.json')[146:]
    assert len(inputs)==110 and all(set(v)=={'id','image','question','visible_context'} for v in inputs)
    backend=reg.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
        torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
        temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not p.requires_grad for p in backend._model.parameters())
    out=R/('attempt_'+str(int(time.time())));out.mkdir()
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=Specialist(out/'artifacts',backend._model,proc,read(B/'support.json'))
    with np.load(D/'bank.npz') as bank:
        runtime.bank={t:bank[str(t)] for t in range(8)}
    io=Factorized(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    io.controller=Balanced(backend)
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
    for i,v in enumerate(inputs,start=146):
        dest=store/f'{i:03d}.json'
        if dest.exists():
            assert read(dest)['id']==v['id']
            continue
        runtime.bind(v);fork.data=None;fork.index=i
        e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        io.calls.clear()
        start=time.monotonic()
        with (out/'private.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        d=fork.data
        assert d and d['branches']['full']['answer']==(pred.get('answer') or '')
        elapsed=time.monotonic()-start
        write(dest,dict(id=v['id'],t=runtime.t,seconds=elapsed,**d))
        print('episode',i+1,'requested',int(bool(d['results'])),'matched',int(d['same_prefix']),
              'calls',len(io.calls),'sec',round(elapsed,2),flush=True)
    assert before==snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
