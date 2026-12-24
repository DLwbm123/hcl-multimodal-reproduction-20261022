"""Interleave full, direct and dispatched answers on a single warm device."""
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from time import perf_counter, time
import os, random, subprocess, sys
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor

R = Path.cwd()
B, D, E = (R.parent / ('r1224' + suffix) for suffix in 'bde')
sys.path[:0] = [str(B), str(E)]
import importlib.util
spec = importlib.util.spec_from_file_location('frozen_base', B / 'runner.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from adapter import build, snapshot, SHORT_ANSWER
from agent_adapter import connect
from episodic import ReferenceBackend
from vision_tools import VisionTools
from online import Online, Readout, ShortActions
from toolspec import NAMES, prompt, validate
from queries import QUESTIONS

read, write, P, A = base.read, base.write, base.P, base.A
ARMS = ('gn', 'direct', 'guard', 'json', 'compact')
SEED = 241230


def other_processes():
    count = subprocess.run(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                            '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                           text=True, capture_output=True, timeout=10)
    ids = [int(k.strip()) for k in count.stdout.splitlines() if k.strip().isdigit()]
    return len(ids) - 1 if os.getpid() in ids else None


def make_readouts():
    start = perf_counter()
    support = read(B / 'support.json')
    heads, stats = {}, []
    with np.load(D / 'bank.npz') as bank:
        for t, name in enumerate(NAMES):
            rows = support[t]
            assert len(rows) == 96 and all(x['question'] == QUESTIONS[t] for x in rows)
            heads[name], stat = Readout.fit(bank[str(t)], [x['answer'] for x in rows])
            stats.append(stat)
    assert max(x['max_error'] for x in stats) < 1e-4 and not any(x['discrepancies'] for x in stats)
    warm = {k: support[0][0][k] for k in ('id', 'image', 'question', 'visible_context')}
    return heads, stats, warm, perf_counter() - start


def main():
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    inputs = read(E / 'inputs.json')
    assert len(inputs) == 240 and len({e['id'] for e in inputs}) == len(inputs)
    assert all(set(v) == {'id','image','question','visible_context'} for v in inputs)
    out = R / ('attempt_' + str(int(time())))
    out.mkdir()
    heads, summary, warm, seconds = make_readouts()
    write('readouts.json', dict(stats=summary, seconds=seconds))
    backend = base.LocalTransformersModel(name='Qwen2.5-VL-7B-Instruct',path=P['model_path'],
        torch_dtype='bfloat16', attn_implementation='sdpa',max_new_tokens=2048,answer_max_new_tokens=512,
        temperature=0.,enable_thinking=False,local_files_only=True)
    backend._load()
    net = backend._model
    assert not net.training and all(not p.requires_grad for p in net.parameters())
    enc = AutoProcessor.from_pretrained(P['model_path'],min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    short = ShortActions(net, backend._processor)
    io = base.Boundary(ReferenceBackend(backend,out/'ref.jsonl',P['method']['reference_max_side']),out/'coord.jsonl')
    pipe = build(R,out,io,'N',P,read(P['old_state']),saved=read(A/'fresh/private_final_state.json'))
    registry = {str(e['task_id']): {'question':e['question'],'image':e['image']}
                for e in read(A/'private_learning.json')['train']}
    agent = connect(pipe,io,out/'trace.jsonl',VisionTools(out/'artifacts'),P,registry=registry)
    state = snapshot(pipe)

    @torch.inference_mode()
    def encode(path):
        with Image.open(path) as im:
            b = enc.image_processor(images=[im.convert('RGB')],return_tensors='pt').to(net.device)
        return net.visual(b.pixel_values.to(net.dtype),grid_thw=b.image_grid_thw).float().mean(0).cpu().numpy()

    def json_route(q):
        return validate(io.generate(prompt(q, QUESTIONS),state={'router_phase':'graph_controller','max_new_tokens':128}))

    def direct(v):
        return io.generate(v['question']+'\n'+SHORT_ANSWER,
            state={'router_phase':'graph_finalize','max_new_tokens':512,'image':v['image']}).strip()

    def graph(v):
        e = {**v,'task_id':v['id'],'task_name':'visual_qa','task_type':'medical_visual_qa','split':'confirmation'}
        n = len(agent.episodes)
        pred = pipe._predict([e],update_memory=False,progress_label='confirmation')[0]
        assert len(agent.episodes) == n+1 and agent.episodes[-1]['sample_id'] == v['id']
        return pred.get('answer') or '', agent.episodes[-1]['status'] != 'completed'

    online = Online(heads, encode, json_route, short, direct, graph)
    store = R / 'episodes'
    store.mkdir(exist_ok=True)
    with (out / 'private.log').open('a') as log:
        with redirect_stdout(log), redirect_stderr(log):
            for arm in ARMS:
                online.answer(arm, warm)
        torch.cuda.synchronize()
        assert state == snapshot(pipe)
        print('warmup complete', flush=True)
        rng = random.Random(SEED)
        for i,v in enumerate(inputs):
            order = list(ARMS)
            rng.shuffle(order)
            dest = store / f'{i:03d}.json'
            if dest.exists():
                old = read(dest)
                assert old['id'] == v['id'] and list(old['answers']) == order
                continue
            answers = {}
            others = other_processes()
            for arm in order:
                io.calls.clear()
                with redirect_stdout(log), redirect_stderr(log):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    row = online.answer(arm, v)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - start
                answers[arm] = dict(**row, seconds=elapsed, generations=len(io.calls),
                                    action_prefill=int(arm=='compact'), extra_vision=int(row['visual'] is not None))
            total = sum(a['seconds'] for a in answers.values())
            write(dest,dict(id=v['id'],seconds=total,answers=answers,others=others))
            print('episode',i+1,'others',others,'sec',round(total,3), flush=True)
    assert state == snapshot(pipe)
    write('done.json',dict(episodes=len(inputs),unchanged=True,peak_bytes=torch.cuda.max_memory_allocated(),
                           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))


if __name__ == '__main__':
    main()
