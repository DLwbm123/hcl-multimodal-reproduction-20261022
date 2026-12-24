"""Inspect missing intermediate fields on the first paired gain with a switch. Never used to score."""
from pathlib import Path
import sys,contextlib,json
import torch,numpy as np
from transformers import AutoProcessor
from run import reg,B,A,D,P,read,write,Factorized,Fork,Specialist
from actions import Controller, observations, request, options
from agent_adapter import connect
from adapter import build,snapshot
from episodic import ReferenceBackend
from hcl.models import _state_phase

R=Path.cwd()
O=R/'probe'


class Record(ReferenceBackend):
    def generate(self,prompt,*,state):
        answer=super().generate(prompt,state=state)
        refs=state.get('reference_examples',[])
        item=dict(phase=_state_phase(state),system=self.config.system_prompt,prompt=prompt,
                  current_image=bool(self.backend._image_path_from_state(state)),
                  references=len(refs),output=answer)
        with (O/'private_io.jsonl').open('a') as f:
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
        return answer


class ActionLog(Controller):
    def choose(self, prompt, state):
        result, choice = super().choose(prompt, state)
        obs = observations(prompt)
        message = request(state['question'].splitlines()[0].strip(), obs, options(obs))
        item = dict(phase='action_prefill',prompt=message,output=choice,current_image=True,references=0)
        with (O/'private_io.jsonl').open('a') as f:
            print(json.dumps(item,ensure_ascii=False),file=f)
        return result,choice


def summary(x):
    events=x['trace']['events']
    return [x['answer'],x['phases'],[(e.get('node'),e.get('raw'),e.get('tool'),e.get('args'),
                                     e.get('result'),e.get('answer')) for e in events]]


def main():
    assert read('done.json')['unchanged'] and not (O/'private_io.jsonl').exists()
    # Use the already established order. The main runner receives visible fields only.
    index=read('private_cases.json')['masked_gain_switch']['index']
    v=read(B/'inputs.json')[index]
    assert set(v)=={'id','image','visible_context','question'}
    torch.manual_seed(241232)
    backend=reg.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
             torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
             temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    assert not backend._model.training and all(not p.requires_grad for p in backend._model.parameters())
    proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    runtime=Specialist(O/'artifacts',backend._model,proc,read(B/'support.json'))
    with np.load(D/'bank.npz') as bank:
        runtime.bank={t:bank[str(t)] for t in range(8)}
    io=Factorized(Record(backend,O/'ref.jsonl',P['method']['reference_max_side']),O/'coord.jsonl')
    io.controller=ActionLog(backend)
    pipe=build(R,O,io,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry={str(e['task_id']):{'question':e['question'],'image':e['image']}
              for e in read(A/'private_learning.json')['train']}
    graph=connect(pipe,io,O/'trace.jsonl',runtime,P,registry=registry)
    graph.tools={reg.TOOL:reg.DESCRIPTION,**graph.tools}
    fork=Fork(graph,runtime,io)
    pipe.model.graph=fork
    initial=snapshot(pipe)
    runtime.bind(v)
    e={**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
    io.calls.clear()
    with (O/'private.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        pred=pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
    write(O/'private_outer.json',pred['trace'])
    assert initial==snapshot(pipe)
    source=read(R/'episodes'/f'{index:03d}.json')
    replay=fork.data
    match={k:summary(b)==summary(replay['branches'][k]) for k,b in source['branches'].items()}
    scores={k:b['choices']==replay['branches'][k]['choices'] for k,b in source['branches'].items()}
    records=[json.loads(line) for line in (O/'private_io.jsonl').read_text().splitlines()]
    out=dict(branch_checks=match,scores=scores,unchanged=True,prefix=replay['same_prefix'],
             original_calls=source['actual_calls'],recorded_calls=len(records),phases=[r['phase'] for r in records],
             current_images=[int(r['current_image']) for r in records],historical_images=[r['references'] for r in records])
    write(O/'check.json',out)
    print('trace checked',len(records),match,flush=True)


if __name__=='__main__':
    main()
