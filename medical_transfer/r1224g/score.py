from fit import E,load,save,NAMES,score_case
from collections import Counter
import numpy as np
from pathlib import Path
def evaluate(rows):
    wins={name:np.array([r['hit'][name] for r in rows]) for name in rows[0]['hit']}
    types=np.array([x['t'] for x in rows])
    groups=[np.flatnonzero(types==t) for t in np.unique(types)]
    rng=np.random.default_rng(241229)
    idx=np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    pairs={}
    for k,x in wins.items():
        if k=='relative':continue
        d=wins['relative']-x
        pairs[k]=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    a=np.array([int(r['pick']['relative']) for r in rows])
    # Preserve the model's decision to request a tool. Randomize acceptance only across actual calls.
    valid=np.array([bool(r['called']) for r in rows])
    expected=float(wins['direct'].sum());mixed=0
    for g in groups:
        ids=g[valid[g]]
        if len(ids):
            expected+=float(a[ids].sum()*(wins['always'][ids]-wins['direct'][ids]).mean())
            mixed+=int(0<a[ids].sum()<len(ids))
    return dict(n=len(rows),correct={k:int(v.sum()) for k,v in wins.items()},paired=pairs,
        tool_accepted={k:sum(int(r['pick'][k]) for r in rows) for k in rows[0]['pick']},
        requests=int(valid.sum()),wrong_tool=sum(r['wrong_tool'] for r in rows),mixed=mixed,expected=expected)
def main():
    decisions=load('locked.json');held=load(E/'scoring.json')
    assert len(decisions)==len(held)==240
    rows=[];examples={}
    for i,x in enumerate(held):
        e=load(E/'episodes'/f'{i:03d}.json')
        k=x['id'];assert k==e['id'];s=decisions[k];m=e['memory'];d=e['direct']
        expert=bool(s);assert bool(m)==expert
        accept=dict(relative=expert and s['96']['pick'],small=expert and s['24']['pick'],
                    global_gain=expert and s['96']['global_pick'],absolute=expert and m['96']['auto'],always=expert)
        answers={key:m['24' if key=='small' else '96']['memory'] if flag else d for key,flag in accept.items()}
        answers.update(gn=e['graph'],direct=d,legacy_return=e['answer'])
        hit={name:int(score_case({**x,'task_name':'visual_qa'},ans,())[1]) for name,ans in answers.items()}
        if hit['relative']!=hit['absolute']:
            name='gain' if hit['relative'] else 'loss'
            examples.setdefault(name,dict(question=x['reworded'],truth=x['answer'],answers=answers,decision=s))
        rows.append(dict(hit=hit,t=x['t'],pick=accept,called=expert,
                         wrong_tool=int(expert and NAMES.index(e['selected'])!=x['t'])))
    result=dict(total=evaluate(rows),supported=evaluate([r for r in rows if r['t']<8]),
                unsupported=evaluate([r for r in rows if r['t']>=8]),
                per_task=[evaluate([r for r in rows if r['t']==i]) for i in range(14)])
    save('private_cases.json',examples);save('result.json',result);print(result['total'])
if __name__=='__main__':main()
