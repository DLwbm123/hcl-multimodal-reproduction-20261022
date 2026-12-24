"""Score only completed traces. Resample input groups rather than their questions."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np

R=Path.cwd()
sys.path[:0]=[str(R.parent/'medical_transfer_v1/src'),str(R.parent/'r1224b')]
from medical_hcl.evaluation import score_case
from queries import QUESTIONS

VARIANTS=('bare','history','reversed','forced')
TOOL='inspect_with_feedback'


def read(path):
    return json.loads(Path(path).read_text())


def summary(rows,estimate=False):
    assert rows
    hit={k:np.asarray([r['correct'][k] for r in rows]) for k in rows[0]['correct']}
    groups,index=np.unique([r['group'] for r in rows],return_inverse=True)
    n=len(groups)
    size=np.bincount(index)
    assert size.sum()==len(rows)
    if estimate:
        ix=np.random.default_rng(241236).integers(0,n,size=(5000,n))
        den=size[ix].sum(1)
    totals={k:Counter() for k in VARIANTS}
    first={k:Counter() for k in VARIANTS}
    checks=Counter()
    for row in rows:
        for k in VARIANTS:
            totals[k].update(row['cost'][k])
            first[k].update([row['first'][k]])
        checks.update(row['checks'])
    pairs={}
    for k,a in hit.items():
        if k=='history':
            continue
        d=hit['history']-a
        by_group=np.bincount(index,weights=d)
        result=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),difference=float(d.mean()),
                    equal_group_delta=float((by_group/size).mean()),
                    positive_groups=int((by_group>0).sum()),negative_groups=int((by_group<0).sum()))
        if estimate:
            result['ci']=np.quantile(by_group[ix].sum(1)/den,[.025,.975]).tolist()
        if k in VARIANTS:
            f=[(r['first']['history'],r['first'][k]) for r in rows]
            result.update(action_change=sum(x!=y for x,y in f),
                          to_specialist=sum(x==TOOL and y!=TOOL for x,y in f),
                          from_specialist=sum(x!=TOOL and y==TOOL for x,y in f))
            assert all(a==b or x!=y for a,b,(x,y) in zip(hit['history'],hit[k],f))
        pairs[k]=result
    return dict(n=len(rows),groups=n,correct={k:int(v.sum()) for k,v in hit.items()},
                equal_group_mean={k:float((np.bincount(index,weights=v)/size).mean()) for k,v in hit.items()},
                comparisons=pairs,first={k:dict(c) for k,c in first.items()},
                costs={k:dict(c) for k,c in totals.items()},checks=dict(checks))


def main():
    assert read('done.json')['unchanged']
    held=read('scoring.json')
    shifts,cards=read('shifts.json'),read('cards.json')
    assert len(held)==len(shifts)==164
    rows=[]
    for i,x in enumerate(held):
        item=read(Path('episodes')/f'{i:03d}.json')
        t=item['t']
        assert item['id']==x['id'] and item['shift']==shifts[i] and x['question']==QUESTIONS[t]
        table=item['first']
        assert tuple(table)==VARIANTS
        first={k:a['tool'] for k,a in table.items()}
        assert first['forced']==TOOL and len(set(first.values()))==item['executed']
        assert table['forced']['letter']=='ABCDEFG'[shifts[i]]
        for name in VARIANTS[:-1]:
            scores=table[name]['scores']
            assert max(scores,key=scores.get)==table[name]['letter']
        ans={}
        costs={}
        vis=item['visual']
        expected={'status':'ok','answer':vis['memory']} if vis['auto'] else {'status':'abstain'}
        for arm in VARIANTS:
            branch=item['branches'][arm]
            assert first[branch['source']]==first[arm]
            ans[arm]=branch['answer']
            trace=branch['trace']
            acts=[e for e in trace['events'] if e['node']=='execute']
            if acts:
                assert acts[0]['tool']==first[arm]
            uses=[e for e in acts if e['tool']==TOOL]
            assert len(uses)<=1 and len(acts)<=2
            if uses:
                assert json.loads(uses[0]['result'])==expected
            stages=branch['phases']
            count=stages.count('action_prefill')
            costs[arm]=dict(tools=len(acts),requests=int(bool(uses)),ok=int(bool(uses) and vis['auto']),
                prefills=count-int(arm=='forced'),generations=len(stages)-count,
                failed=int(trace['status']!='completed'))
        ans.update(memory=vis['memory'],knn=vis['knn'],early=vis['memory'] if vis['auto'] else ans['bare'])
        grade=lambda a:int(score_case({**x,'task_name':'visual_qa'},a,())[1])
        correct={k:grade(a) for k,a in ans.items()}
        tied=cards[t]['direct']==cards[t]['specialist_then_direct']
        checks=dict(equal_card=int(tied),equal_different_score=int(tied and table['history']['scores']!=table['reversed']['scores']),
            equal_different_tool=int(tied and first['history']!=first['reversed']),flows=item['executed'],
            real_prefills=item['prefill'],real_generations=item['generations'])
        rows.append(dict(t=t,group=x['metadata']['group_id'],first=first,shift=shifts[i],
                         correct=correct,cost=costs,checks=checks))
    total=summary(rows,True)
    assert total['groups']==36
    by_task={str(t):summary([r for r in rows if r['t']==t]) for t in range(8)}
    positions=[]
    for s in range(7):
        items=[r for r in rows if r['shift']==s]
        positions.append(dict(n=len(items),first={k:sum(r['first'][k]==TOOL for r in items) for k in VARIANTS}))
    result=dict(total=total,tasks=by_task,by_position=positions)
    Path('result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(total['correct'],total['comparisons']['bare'],total['comparisons']['reversed'],total['checks'])


if __name__=='__main__':
    main()
