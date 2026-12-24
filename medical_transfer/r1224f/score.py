import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
R=Path.cwd();D=R.parent/'r1224d';B=R.parent/'r1224b'
sys.path[:0]=[str(B),str(R.parent/'medical_transfer_v1/src')]
from medical_hcl.evaluation import score_case
from queries import QUESTIONS
def load(path):return json.loads(Path(path).read_text())
def save(n,x):Path(n).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def executed(branch):
    return [e['tool'] for e in branch['trace']['events'] if e['node']=='execute']
def step2(branch):
    x=executed(branch)
    return x[1] if len(x)>1 else 'finish' if branch['trace']['status']=='completed' else 'failed'
def digest(branch):
    return dict(answer=branch['answer'],steps=[(e['tool'],e['result']) for e in branch['trace']['events'] if e['node']=='execute'],
                actions=[e['raw'] for e in branch['trace']['events'] if e['node']=='process'])
def stats(rows):
    t=np.array([r['t'] for r in rows])
    wins={k:np.array([r['hit'][k] for r in rows]) for k in rows[0]['hit']}
    a=Counter()
    for r in rows:a.update(r['summary'])
    rng=np.random.default_rng(241228)
    g=[np.flatnonzero(t==i) for i in np.unique(t)]
    draws=np.concatenate([rng.choice(i,size=(5000,len(i))) for i in g],axis=1)
    pairs={}
    for k,y in wins.items():
        if k=='local':continue
        delta=wins['local']-y
        pairs[k]={'gain':int((delta>0).sum()),'loss':int((delta<0).sum()),
                  'ci':np.quantile(delta[draws].mean(1),[.025,.975]).tolist()}
    return dict(n=len(rows),correct={k:int(y.sum()) for k,y in wins.items()},paired=pairs,counts=dict(a))
def main():
    assert all(load(x/'done.json')['unchanged'] for x in [R,B,D])
    locked=load('locked.json');scores=load(B/'scoring.json');cases={};rows=[]
    memory=load(B/'decisions.json')
    for i in range(128,256):
        name=f'episodes/{i:03d}.json'
        f,d,b=[load(x/name) for x in (R,D,B)]
        x=scores[i];k=x['id'];assert k==f['id']==d['id']==b['id']
        a=locked[k];src=f if a['local'] else d
        selected=src['branches'];guided=f['branches']['full'];plain=d['branches']['full']
        mem=memory[k]['96']
        for candidate in (f,d):
            if candidate['results']:
                assert candidate['results']['full']==({'status':'ok','answer':mem['memory']} if mem['auto'] else {'status':'abstain'})
        answer={n:arm['answer'] for n,arm in dict(local=selected['full'],registered=plain,
                      static=guided,question=guided if a['global'] else plain,small=selected['small'],
                      masked=selected['masked']).items()}
        answer.update(gn=b['graph'],memory=mem['memory'],prior=mem['majority'],outer=b['answer'])
        hit={n:int(score_case({**x,'task_name':'visual_qa'},z,())[1]) for n,z in answer.items()}
        c=Counter(advised=int(a['local']),global_advised=int(a['global']),advice_diff=int(a['global']!=a['local']),
                  requested=int(bool(src['results'])),static_requests=int(bool(f['results'])),plain_requests=int(bool(d['results'])),
                  advised_and_called=int(a['local'] and bool(f['results'])),
                  prefix_issue=int(not src['same_prefix']),generations=len(selected['full']['phases']),
                  registered_generations=len(plain['phases']),static_generations=len(guided['phases']),
                  actual_guided_generations=f['actual_calls'],failures=int(selected['full']['trace']['status']!='completed'))
        info=bool(src['results'] and src['results']['full']['status']=='ok')
        c['nonempty']=int(info)
        c['adopted']=int(info and answer['local'].strip().lower()==mem['memory'].strip().lower())
        c['ignored_correct']=int(info and hit['memory'] and not hit['local'])
        c['contradicted_bad']=int(info and not hit['memory'] and hit['local'])
        def record(tag):
            cases.setdefault(tag,dict(index=i,t=f['t'],question=x['question'],truth=x['answer'],advice=a,
                      full=digest(selected['full']),masked=digest(selected['masked']),small=digest(selected['small']),
                      registered=digest(plain)))
        if hit['local']>hit['registered']:record('gain')
        if hit['local']<hit['registered']:record('loss')
        for n in ['small','masked']:
            diff=bool(src['same_prefix'] and src['results'] and src['results'][n]!=src['results']['full'])
            switch=bool(diff and executed(selected['full'])[0]=='inspect_with_feedback' and step2(selected['full'])!=step2(selected[n]))
            c[n+'_diff']=int(diff)
            c[n+'_switch']=int(switch)
            c[n+'_new_stop']=int(switch and step2(selected['full'])=='finish')
            for tag,sign in [('gain',1),('loss',-1)]:
                changed=diff and hit['local']-hit[n]==sign
                c[n+'_'+tag+'_switch']=int(switch and changed)
                if changed:record(n+'_'+tag)
                if changed and switch:record(n+'_'+tag+'_switch')
        rows.append(dict(t=f['t'],hit=hit,summary=c))
    save('private_cases.json',cases)
    out=dict(total=stats(rows),tasks={str(i):stats([r for r in rows if r['t']==i]) for i in sorted({r['t'] for r in rows})})
    save('result.json',out);print(out['total'])
if __name__=='__main__':main()
