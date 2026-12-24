"""Aggregate scores in a separate process after inference. No data passed to the router."""
import json,sys
import numpy as np
from pathlib import Path
from collections import Counter
from toolspec import NAMES,FALLBACK
sys.path.insert(0,str(Path.cwd().parent/'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def stats(rows):
    v={k:np.array([r['hit'][k] for r in rows]) for k in rows[0]['hit']}
    t=np.array([r['t'] for r in rows])
    rng=np.random.default_rng(241227)
    groups=[np.flatnonzero(t==k) for k in np.unique(t)]
    idx=np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    pairs={}
    for k,base in v.items():
        if k=='policy':continue
        d=v['policy']-base
        pairs[k]=dict(better=int((d>0).sum()),worse=int((d<0).sum()),
                      ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    counts=Counter()
    for x in rows:counts.update(x['counts'])
    return dict(n=len(rows),correct={k:int(a.sum()) for k,a in v.items()},
                comparisons=pairs,activity=dict(counts))
def main():
    assert read('done.json')['unchanged']
    held=read('scoring.json');actions=read('actions.json')
    assert len(held)==240 and len(actions)==28
    forms={};rows=[];cases={}
    for i,x in enumerate(held):
        a=read(f'episodes/{i:03d}.json')
        assert a['id']==x['id'] and actions[x['reworded']]['name']==a['selected']
        t=x['t'];name=a['selected'];q=x['reworded']
        target=NAMES[t] if t<8 else FALLBACK
        correct=name==target;expert=name in NAMES
        memory=a['memory'];gn=a['graph'];direct=a['direct']
        auto=expert and memory['96']['auto'];small=expert and memory['24']['auto']
        answers=dict(gn=gn,direct=direct,policy=a['answer'],
                     small=memory['24']['memory'] if small else gn,
                     always=memory['96']['memory'] if expert else gn,
                     direct_return=memory['96']['memory'] if auto else direct,
                     knn=memory['96']['knn'] if auto else gn,
                     prior=memory['96']['majority'] if auto else gn)
        assert answers['policy']==(memory['96']['memory'] if auto else gn)
        hits={k:int(score_case({**x,'task_name':'visual_qa'},answer,())[1]) for k,answer in answers.items()}
        calls=len(a['phases'])
        counts=dict(intent_ok=int(correct),invalid=int(name is None),requested=int(expert),
                    wrong_tool=int(expert and not correct),early=int(auto),early24=int(small),
                    wrong_takeover=int(auto and not correct),failed_gn=int(a['trace']['status']!='completed'),
                    wrong_takeover_damage=int(auto and not correct and hits['gn']>hits['policy']),
                    early_gn=int(auto and hits['gn']),early_correct=int(auto and hits['policy']),
                    gn_generations=calls,policy_generations=1+(0 if auto else calls),
                    policy_with_direct_generations=1+int(not auto),extra_image_encodings=int(expert))
        rows.append(dict(t=t,hit=hits,counts=counts))
        forms[q]=dict(t=t,form=x['form'],chosen=name,expected=target,correct=correct)
        reason='gain' if hits['policy']>hits['gn'] else 'loss' if hits['policy']<hits['gn'] else 'match'
        cases.setdefault(reason,dict(index=i,answers=answers,question=q,truth=x['answer'],selected=name))
        if expert and not correct:cases.setdefault('false_tool',dict(index=i,question=q,selected=name))
    data=dict(total=stats(rows),known=stats([r for r in rows if r['t']<8]),
              unsupported=stats([r for r in rows if r['t']>=8]),
              form_accuracy=dict(covered=sum(z['correct'] for z in forms.values() if z['t']<8),
                                 unsupported=sum(z['correct'] for z in forms.values() if z['t']>=8)),
              text_actions=list(forms.values()),
              per_task=[stats([r for r in rows if r['t']==t]) for t in range(14)])
    save('result.json',data);save('private_examples.json',cases)
    print(data['total'],data['form_accuracy'])
if __name__=='__main__':main()
