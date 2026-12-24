"""Replay fixed expert decisions on archived episodes without using case labels for inference."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
ROOT=Path.cwd().parent
B=ROOT/'r1224b'
sys.path[:0]=[str(B),str(ROOT/'medical_transfer_v1/src')]
from queries import QUESTIONS
from memory import route
from medical_hcl.evaluation import score_case
V=ROOT/'agent_visual_20261115'
S=ROOT/'agent_stable_20261115'
def read(p):return json.loads(p.read_text())
def write(name,item):Path(name).write_text(json.dumps(item,indent=2,ensure_ascii=False))
def archive(p,arm):
    folder=p/('confirm_'+arm)
    rows=[i['prediction'] for i in map(json.loads,open(folder/'private_predictions.jsonl'))]
    return {r['task_id']:r.get('answer') or '' for r in rows}
def key(x):return {x['metadata']['group_id'],x['metadata']['pixel_id']}
def fits(panel,rows):
    forbidden=set().union(*[key(x) for x in rows])
    bank=read(B/'support.json')
    clean=[[x for x in l if forbidden.isdisjoint(key(x))] for l in bank]
    overlap=len({x['metadata']['group_id'] for l in bank for x in l if key(x)&forbidden})
    assert overlap==(74 if panel=='stable' else 0)
    assert all(forbidden.isdisjoint(key(x)) for l in clean for x in l)
    return clean,overlap
def build_encoder():
    path=read(V/'protocol.json')['model_path']
    proc=AutoProcessor.from_pretrained(path,min_pixels=256*784,max_pixels=256*784,local_files_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    cache={}
    @torch.inference_mode()
    def encode(path):
        if path not in cache:
            with Image.open(path) as im:
                batch=proc.image_processor(images=[im.convert('RGB')],return_tensors='pt').to(model.device)
            f=model.visual(batch.pixel_values.to(model.dtype),grid_thw=batch.image_grid_thw)
            cache[path]=f.float().mean(0).cpu().numpy()
        return cache[path]
    return encode
def decide(panel,bank,visible,encode):
    rules=read(B/'rules.json')
    chosen={};details=[]
    for t,q in enumerate(QUESTIONS):
        examples=[x for x in visible if x['question']==q and x['task_name']=='visual_qa']
        if not examples:continue
        support=bank[t]
        X=np.stack([encode(x['image']) for x in support])
        Z=np.stack([encode(x['image']) for x in examples])
        rule,items=route(t,X,[x['answer'] for x in support],Z)
        if panel!='stable':
            expected=next(r for r in rules if r['n']==96 and r['task']==t)
            assert all(v==expected[k] for k,v in rule.items()),(t,rule,expected)
        for e,r in zip(examples,items):chosen[e['task_id']]=r
        details.append(dict(task=t,n=len(support),queries=len(examples),**rule))
        print(panel,t,len(examples),flush=True)
    return chosen,details
def outcome(rows,initial,choices,expected):
    assert len(rows)==len(initial)
    groups={};observed=[];examples={};pairs={}
    vocab=read(ROOT/'medical_transfer_v1/prepared_data/class_vocabulary.json')
    for i,x in enumerate(rows):
        k=x['task_id'];gn=initial[k];a=choices.get(k,{});accept=a.get('auto',False)
        good=lambda answer:int(score_case(x,answer,vocab)[1])
        hits={'before':good(gn),'after':good(a['memory'] if accept else gn),
              'always':good(a.get('memory',gn)),
              'majority':good(a['majority'] if accept else gn),
              'knn':good(a['knn'] if accept else gn)}
        key=x['metadata']['group_id']
        groups.setdefault(key,[]).append(hits['after']-hits['before'])
        observed.append((x['question'],hits))
        new=hits['after']-hits['before']
        if accept:
            e=dict(index=i,question=x['question'],before=gn,truth=x['answer'],**a)
            if new:examples.setdefault('gain' if new==1 else 'loss',e)
            if hits['after']:
                z=pairs.setdefault(x['question'],{})
                z.setdefault(x['answer'],e)
                if len(z)>1:examples.setdefault('opposite',list(z.values())[:2])
    before=sum(h['before'] for q,h in observed)
    assert before==expected,(before,expected)
    size=np.array([len(x) for x in groups.values()])
    d=np.array([sum(x) for x in groups.values()])
    idx=np.random.default_rng(241226).integers(len(d),size=(5000,len(d)))
    delta=d[idx].sum(1)/size[idx].sum(1)
    def stats(values):
        return {'n':len(values),'correct':{k:sum(y[k] for x,y in values) for k in hits},
                'gain':sum(h['after']>h['before'] for q,h in values),
                'loss':sum(h['after']<h['before'] for q,h in values),
                'kept':sum(h['after']*h['before'] for q,h in values)}
    return dict(**stats(observed),ci=np.quantile(delta,[.025,.975]).tolist(),
                eligible=len(choices),early=sum(x['auto'] for x in choices.values()),
                without_constant=stats([(q,h) for q,h in observed if q!='Does this image contain any finding?'])),examples
def main():
    torch.manual_seed(241226)
    V100=read(V/'private_confirmation.json');S200=read(S/'private_confirmation.json')
    old=read(V/'fresh/private_final_state.json')['memory']['anchor']
    anchor={x['prediction']['task_id']:x['prediction'].get('answer') or '' for x in map(json.loads,open(V/'fresh/private_predictions.jsonl')) if x['split']=='historical_final'}
    panels=[('visual',V100,{'GN':(archive(V,'GN'),57)}),('history',old,{'GN':(anchor,36)}),
            ('stable',S200,{'GR':(archive(S,'GR'),73),'GN':(archive(S,'GN'),36)})]
    fit={p:fits(p,rows) for p,rows,_ in panels}
    print('disjoint',[(p,sum(map(len,b)),o) for p,(b,o) in fit.items()],flush=True)
    encode=build_encoder()
    stats={};private={}
    for p,rows,arms in panels:
        data,overlap=fit[p]
        visible=[{k:x[k] for k in ('image','question','task_name','task_id')} for x in rows]
        choices,rules=decide(p,data,visible,encode)
        write('private_'+p+'.json',choices)
        stats[p]=dict(feedback=sum(map(len,data)),removed_groups=overlap,rules=rules)
        for a,(initial,score) in arms.items():
            stats[p][a],private[p+a]=outcome(rows,initial,choices,score)
            print(p,a,stats[p][a]['correct'],flush=True)
    write('result.json',stats)
    write('private_cases.json',private)
    write('done.json',dict(peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
