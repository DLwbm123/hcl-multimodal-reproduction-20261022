"""Score only after all decisions and trajectories are frozen. Private records stay here."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from queries import QUESTIONS,SEED
sys.path.insert(0,str(Path.cwd().parent/'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case
def load(path):return json.loads(Path(path).read_text())
def save(path,data):Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def grade(row,answer):
    return int(score_case({**row,'task_name':'visual_qa'},answer,())[1])
def collect():
    assert load('done.json')['unchanged']
    decisions=load('decisions.json')
    held=load('scoring.json')
    assert len(decisions)==len(held)==256
    out=[]; examples={}
    for i,h in enumerate(held):
        row=load(f'episodes/{i:03d}.json')
        assert row['id']==h['id']
        t=QUESTIONS.index(h['question'])
        assert t==row['t']
        a,b=[decisions[h['id']][str(k)] for k in (24,96)]
        gn=row['graph']
        mix=lambda r:r['memory'] if r['auto'] else gn
        assert row['answer']==mix(b)
        ans=dict(gn=gn,small=mix(a),policy=mix(b),small_memory=a['memory'],
                 memory=b['memory'],knn=b['knn'],prior=b['majority'],shuffled=b['shuffled'])
        hit={k:grade(h,v) for k,v in ans.items()}
        trace=row['trace']
        calls=len(row['phases'])
        actions=[e['tool'] for e in trace['events'] if e['node']=='execute']
        out.append(dict(t=t,hit=hit,auto=int(b['auto']),small_auto=int(a['auto']),
                        calls=calls,tools=len(actions),failed=int(trace['status']!='completed')))
        direction=hit['policy']-hit['gn']
        kind='gain' if direction==1 else 'harm' if direction==-1 else 'fallback' if not b['auto'] else 'same'
        if kind not in examples:
            examples[kind]=dict(index=i,task=t,gn=gn,truth=h['answer'],memory=b['memory'],
                                margin=b['margin'],calls=calls,actions=actions,
                                observations=[e['result'] for e in trace['events'] if e['node']=='execute'])
    save('private_cases.json',examples)
    return out
def summarize(rows):
    h={k:np.array([x['hit'][k] for x in rows]) for k in rows[0]['hit']}
    a=np.array([x['auto'] for x in rows])
    t=np.array([x['t'] for x in rows])
    sa=np.array([x['small_auto'] for x in rows])
    assert np.array_equal(h['policy'],np.where(a,h['memory'],h['gn']))
    stats=dict(n=len(rows),correct={k:int(x.sum()) for k,x in h.items()},
               early=int(a.sum()),early_correct=int(a@h['memory']),gn_on_early=int(a@h['gn']),
               early24=int(sa.sum()),gn_failures=sum(x['failed'] for x in rows))
    for name in ('calls','tools'):
        c=np.array([r[name] for r in rows])
        stats[name]=dict(gn=int(c.sum()),policy=int((1-a)@c),small=int((1-sa)@c))
    gen=np.random.default_rng(SEED)
    idx=[np.flatnonzero(t==k) for k in np.unique(t)]
    draws=np.concatenate([gen.choice(g,size=(5000,len(g))) for g in idx],axis=1)
    stats['paired']={}
    for method,baseline in h.items():
        if method=='policy':continue
        d=h['policy']-baseline
        stats['paired'][method]=dict(gain=int((d>0).sum()),harm=int((d<0).sum()),ci=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
    # Same number of automatic decisions per question, assigned uniformly without replacement.
    random_hits=float(h['gn'].sum())
    for g in idx:
        random_hits+=float(a[g].sum()*(h['memory'][g]-h['gn'][g]).mean())
    stats['random_expected']=random_hits
    return stats
def main():
    rows=collect()
    out=dict(total=summarize(rows),tasks=[summarize([r for r in rows if r['t']==t]) for t in range(len(QUESTIONS))])
    save('result.json',out)
    print(out['total'])
if __name__=='__main__':main()
