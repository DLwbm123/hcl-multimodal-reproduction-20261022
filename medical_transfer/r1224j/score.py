"""Outcomes and interventions on preregistered shared inputs, with private traces."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np

R=Path.cwd()
B,D,F=[R.parent/('r1224'+s) for s in 'bdf']
sys.path.insert(0,str(R.parent/'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case
TOOL='inspect_with_feedback'


def read(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))
def events(a):
    return [e for e in a['trace']['events'] if e['node']=='execute']
def second(a):
    steps=events(a)
    if len(steps)>1:return steps[1]['tool']
    return 'finish' if a['trace']['status']=='completed' else 'failed'
def digest(a):
    return dict(answer=a['answer'],steps=[(e['tool'],e['result']) for e in events(a)],
                actions=[e['raw'] for e in a['trace']['events'] if e['node']=='process'])


def stats(rows):
    types=np.array([r['t'] for r in rows])
    hit={k:np.array([r['hit'][k] for r in rows]) for k in rows[0]['hit']}
    selected,first,counts,transitions=Counter(),Counter(),Counter(),Counter()
    for r in rows:
        first.update([r['first']]);counts.update(r['counts'])
        selected.update(r['tools']);transitions.update(r['changes'])
    rng=np.random.default_rng(241232)
    groups=[np.flatnonzero(types==i) for i in np.unique(types)]
    ix=np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    pairs={}
    for k,y in hit.items():
        if k=='full':continue
        delta=hit['full']-y
        pairs[k]=dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                      ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist())
    return dict(n=len(rows),correct={k:int(v.sum()) for k,v in hit.items()},paired=pairs,
                counts=dict(counts),first=dict(first),executions=dict(selected),transitions=dict(transitions))


def main():
    assert all(read(d/'done.json')['unchanged'] for d in (B,D,F,R))
    scores=read(B/'scoring.json')
    decisions=read(B/'decisions.json')
    rows=[];cases={}
    for i in range(146,256):
        p=Path('episodes')/f'{i:03d}.json'
        b,d,f,j=[read(directory/p) for directory in (B,D,F,R)]
        x=scores[i];k=x['id']
        assert k==b['id']==d['id']==f['id']==j['id']
        arms=j['branches'];a=arms['full']
        m=decisions[k]['96']
        results=j['results']
        if results:
            for arm,key in [('full','memory'),('permuted','shuffled')]:
                expect={'status':'ok','answer':m[key]} if m['auto'] else {'status':'abstain'}
                assert results[arm]==expect
            assert results['masked']=={'status':'abstain'}
        ans={k0:v['answer'] for k0,v in arms.items()}
        ans.update(gn=b['graph'],outer=b['answer'],memory=m['memory'],
                   registered=d['branches']['full']['answer'],static=f['branches']['full']['answer'])
        grade=lambda v:int(score_case({**x,'task_name':'visual_qa'},v,())[1])
        hit={name:grade(value) for name,value in ans.items()}
        steps=[e['tool'] for e in events(a)]
        assert len(steps)==len(set(steps)) and len(steps)<=2
        first=steps[0] if steps else 'none'
        info=bool(results and results['full']['status']=='ok')
        counts=Counter(requested=int(bool(results)),first_request=int(first==TOOL),
                       returned=int(info),first_returned=int(info and first==TOOL),
                       adopted=int(info and ans['full'].strip().lower()==m['memory'].strip().lower()),
                       correct_specialist=int(info and hit['memory']),
                       wrong_followed=int(info and not hit['memory'] and ans['full']==m['memory']),
                       rescued=int(info and not hit['memory'] and hit['full']),
                       good_lost=int(info and hit['memory'] and not hit['full']),
                       stopped=int(second(a)=='finish'),failed=int(a['trace']['status']!='completed'),
                       prefix_issues=int(not j['same_prefix']),logical_calls=len(a['phases']),
                       controller_prefills=a['phases'].count('action_prefill'),
                       generate_calls=len(a['phases'])-a['phases'].count('action_prefill'),
                       tools=len(steps),physical_calls=j['actual_calls'],
                       static_requested=int(bool(f['results'])),static_calls=len(f['branches']['full']['phases']),
                       static_tools=len(events(f['branches']['full'])))
        changes=[]

        def record(key):
            cases.setdefault(key,dict(index=i,task=j['t'],truth=x['answer'],question=x['question'],
                    branches={name:digest(val) for name,val in arms.items()},
                    gn=b['graph'],guided=digest(f['branches']['full'])))

        for alt in ('masked','permuted'):
            other=arms[alt]
            paired=bool(j['same_prefix'] and results and results[alt]!=results['full'])
            for branch in (alt,'full'):
                receipt=results[branch] if results else None
                if receipt:
                    observations=[e for e in events(arms[branch]) if e['tool']==TOOL]
                    if j['same_prefix']:
                        assert len(observations)==1 and json.loads(observations[0]['result'])==receipt
            eligible=paired and first==TOOL
            switch=bool(eligible and second(a)!=second(other))
            win=paired and hit['full']>hit[alt]
            loss=paired and hit['full']<hit[alt]
            moves=dict(different=paired,first_different=eligible,switch=switch,
                       new_stop=switch and second(a)=='finish',
                       continued=switch and second(other)=='finish',
                       final_diff=paired and ans['full']!=ans[alt],gain=win,loss=loss,
                       switch_gain=win and switch,switch_loss=loss and switch,
                       failed=other['trace']['status']!='completed')
            for name,val in moves.items():
                counts[alt+'_'+name]=int(val)
            if eligible:changes.append(alt+':'+second(other)+'->'+second(a))
            if win:record(alt+'_gain')
            if loss:record(alt+'_loss')
            if switch and win:record(alt+'_gain_switch')
            if switch and loss:record(alt+'_loss_switch')
            if alt=='permuted' and paired:
                replacement=results[alt]['answer']
                counts['permuted_bad_value']=int(not grade(replacement))
                counts['permuted_bad_followed']=int(not grade(replacement) and ans[alt].strip().lower()==replacement.strip().lower())
        if hit['full']>hit['static']:record('gain')
        if hit['full']<hit['static']:record('loss')
        rows.append(dict(t=j['t'],hit=hit,counts=counts,first=first,tools=steps,changes=changes))
    assert len(rows)==110
    result=dict(total=stats(rows),tasks={str(i):stats([r for r in rows if r['t']==i]) for i in sorted({r['t'] for r in rows})})
    save('private_cases.json',cases)
    save('result.json',result)
    print(result['total'])


if __name__=='__main__':
    main()
