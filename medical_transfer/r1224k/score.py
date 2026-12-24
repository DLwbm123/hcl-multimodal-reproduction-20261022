"""Freeze inference first. Check request alignment, clean cost and stale-response risk."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
R=Path.cwd();B=R.parent/'r1224b'
sys.path[:0]=[str(B),str(R.parent/'medical_transfer_v1/src')]
from verify import CONDITIONS,previous,remember,EMPTY
from medical_hcl.evaluation import score_case
TOOL='inspect_with_feedback'


def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))
def calls(a):return [e for e in a['trace']['events'] if e['node']=='execute']


def next_step(arm):
    records=calls(arm)
    if len(records)>1:return records[1]['tool']
    return 'finish' if arm['trace']['status']=='completed' else 'failed'


def stats(rows):
    if not rows:return dict(n=0)
    types=np.array([r['t'] for r in rows])
    rng=np.random.default_rng(241233)
    groups=[np.flatnonzero(types==t) for t in np.unique(types)]
    idx=np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    hits={k:np.array([v['hit'][k] for v in rows]) for k in rows[0]['hit']}
    costs={k:Counter() for k in CONDITIONS}
    events=Counter()
    for v in rows:
        events.update(v['events'])
        for k in costs:costs[k].update(v['cost'][k])
    pairs={}
    for a,b in [('stale_checked','stale'),('checked','normal'),('normal','stale'),
                ('checked','stale_checked'),('checked','masked'),('stale_checked','masked'),
                ('normal','gn'),('checked','gn'),('normal','registered'),('checked','knn_on_request'),
                ('stale_checked','knn_on_request'),('checked','memory')]:
        d=hits[a]-hits[b]
        pairs[a+'_vs_'+b]=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),
                               ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    clean=int((hits['checked']-hits['normal']).sum())
    fault=int((hits['stale_checked']-hits['stale']).sum())
    mixed={str(p):round((1-p)*clean+p*fault,4) for p in (0,.01,.05,.10,.25,.5,1)}
    return dict(n=len(rows),correct={k:int(v.sum()) for k,v in hits.items()},
                pairs=pairs,events=dict(events),costs={k:dict(v) for k,v in costs.items()},
                expected_net=mixed)


def main():
    assert read('done.json')['unchanged'] and read(B/'done.json')['unchanged']
    held=read(B/'scoring.json')[:146]
    decisions=read(B/'decisions.json')
    history={};rows=[];samples={}
    for i,x in enumerate(held):
        path=Path('episodes')/f'{i:03d}.json'
        ep=read(path);b=read(B/path);k=x['id'];t=ep['t']
        assert k==ep['id']==b['id'] and t==b['t']
        arms=ep['branches'];assert tuple(arms)==CONDITIONS
        r=ep['results']
        prior=previous(history,t,k)
        assert ep['prior_available']==bool(prior)
        m=decisions[k]['96']
        if r:
            assert r['normal']==({'status':'ok','answer':m['memory']} if m['auto'] else EMPTY)
            assert r['stale']==(prior if prior and m['auto'] else r['normal'])
            for base,protected in [('normal','checked'),('stale','stale_checked')]:
                assert r[protected]==(r[base] if ep['votes'][base]>=3 else EMPTY)
                if r[protected]!=EMPTY:assert m['knn']==r[protected]['answer']
            assert r['masked']==EMPTY
        remember(history,ep)
        injected=bool(r and prior and m['auto'])
        changed=bool(injected and r['normal']!=r['stale'])
        events=Counter(requested=int(bool(r)),ok=int(bool(r and m['auto'])),injectable=int(injected),
                       altered=int(changed),prefix_issue=int(not ep['same_prefix']),
                       actual_calls=ep['actual_calls'])
        answers={n:a['answer'] for n,a in arms.items()}
        answers.update(gn=b['graph'],memory=m['memory'],
              knn_on_request=m['knn'] if r else answers['normal'])
        # The guidance comparison is only available in the overlapping final 18
        # items; for a common 146-case reference always use the registered graph.
        registered=read(R.parent/'r1224d'/path)
        assert registered['id']==k
        answers['registered']=registered['branches']['full']['answer']
        grade=lambda a:int(score_case({**x,'task_name':'visual_qa'},a,())[1])
        hit={key:grade(a) for key,a in answers.items()}
        cost={}
        for name,arm in arms.items():
            acts=calls(arm)
            used=[e for e in acts if e['tool']==TOOL]
            if ep['same_prefix']:
                assert bool(used)==bool(r)
                if r:assert len(used)==1 and json.loads(used[0]['result'])==r[name]
            cost[name]=dict(tools=len(acts),calls=len(arm['phases']),failed=int(arm['trace']['status']!='completed'),
                            prefill=arm['phases'].count('action_prefill'),
                            early_stop=int(next_step(arm)=='finish'))
        if r and m['auto']:
            for base,guard in [('normal','checked'),('stale','stale_checked')]:
                wrong=not grade(r[base]['answer'])
                veto=r[guard]==EMPTY
                eligible=ep['same_prefix'] and calls(arms[base])[0]['tool']==TOOL and veto
                switch=eligible and next_step(arms[base])!=next_step(arms[guard])
                values=dict(wrong=wrong,blocked=veto,blocked_wrong=wrong and veto,
                    blocked_correct=not wrong and veto,accepted_wrong=wrong and not veto,
                    follow_wrong=wrong and answers[base]==r[base]['answer'],
                    follow_wrong_after=wrong and not veto and answers[guard]==r[base]['answer'],
                    changed_action=switch,after_veto_stop=eligible and next_step(arms[guard])=='finish',
                    after_veto_extra=switch and next_step(arms[base])=='finish' and next_step(arms[guard])!='failed')
                for key,value in values.items():events[base+'_'+key]=int(value)
                if hit[guard]!=hit[base]:
                    tag=base+('_gain' if hit[guard] else '_loss')
                    samples.setdefault(tag,dict(index=i,t=t,truth=x['answer'],received=r[base],votes=ep['votes'][base],
                        before=answers[base],after=answers[guard],before_step=next_step(arms[base]),
                        after_step=next_step(arms[guard]),changed=changed))
        rows.append(dict(t=t,hit=hit,events=events,cost=cost,altered=changed))
    assert len(rows)==146
    out=dict(total=stats(rows),altered=stats([r for r in rows if r['altered']]),
             tasks={str(t):stats([r for r in rows if r['t']==t]) for t in range(8)})
    write('private_exceptions.json',samples)
    write('result.json',out)
    print(out['total']['correct'],out['total']['events'],out['total']['pairs'])


if __name__=='__main__':
    main()
