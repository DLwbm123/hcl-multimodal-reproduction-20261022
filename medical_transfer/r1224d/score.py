"""Graph-level evaluation and within-case attribution. Run after both graph passes."""
from pathlib import Path
from collections import Counter
import sys,json,math
import numpy as np
R=Path.cwd();B=R.parent/'r1224b'
sys.path[:0]=[str(B),str(R.parent/'medical_transfer_v1/src')]
from queries import QUESTIONS
from medical_hcl.evaluation import score_case
TOOL='inspect_with_feedback'
def load(path):return json.loads(Path(path).read_text())
def save(file,data):Path(file).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def reads(ep):return [e for e in ep['trace']['events'] if e['node']=='execute']
def trace_summary(ep):
    return dict(answer=ep['answer'],status=ep['trace']['status'],
                tools=[(e['tool'],e['result']) for e in reads(ep)],
                controller=[e['raw'] for e in ep['trace']['events'] if e['node']=='process'])
def arm_stats(x,expected,hit):
    used=reads(x)
    tool=[(i,r) for i,r in enumerate(used) if r['tool']==TOOL]
    for _,r in tool:assert json.loads(r['result'])==expected
    got=bool(tool and expected['status']=='ok')
    p=expected['answer'] if got else None
    success=x['trace']['status']=='completed'
    return dict(requested=int(bool(tool)),first=int(bool(tool and tool[0][0]==0)),repeat=int(len(tool)>1),
                informative=int(got),used_answer=int(got and x['answer'].lower().strip()==p.lower().strip()),
                correct_tool=int(got and hit(p)),tool_good_final_bad=int(got and hit(p) and not hit(x['answer'])),
                tool_bad_final_good=int(got and not hit(p) and hit(x['answer'])),
                stopped_after_first=int(success and len(used)==1),
                failed=int(not success),calls=len(x['phases']),executions=len(used))
def second(a):
    acts=reads(a)
    if len(acts)>=2:return acts[1]['tool']
    return 'finish' if a['trace']['status']=='completed' else 'failure'
def summarize(rows):
    wins={k:np.array([x['hits'][k] for x in rows]) for k in rows[0]['hits']}
    att={}
    t=np.array([x['t'] for x in rows])
    rng=np.random.default_rng(241225)
    groups=[np.flatnonzero(t==k) for k in np.unique(t)]
    inds=np.concatenate([rng.choice(g,(5000,len(g))) for g in groups],axis=1)
    for k,Y in wins.items():
        if k=='full':continue
        d=wins['full']-Y;good=int((d>0).sum());bad=int((d<0).sum())
        p=min(1.,2*sum(math.comb(good+bad,i) for i in range(min(good,bad)+1))/2**(good+bad))
        att[k]=dict(gain=good,loss=bad,ci=np.quantile(d[inds].mean(1),[.025,.975]).tolist(),p=p)
    return dict(n=len(rows),correct={k:int(v.sum()) for k,v in wins.items()},paired=att,
                same_prefix=sum(r['prefix'] for r in rows),actual_calls=sum(r['actual_calls'] for r in rows),
                workflow={k:dict(sum((Counter(x['stats'][k]) for x in rows),Counter())) for k in rows[0]['stats']},
                change={k:dict(sum((Counter(x['change'][k]) for x in rows),Counter())) for k in ['masked','small']})
def main():
    assert load(B/'done.json')['unchanged'] and load('done.json')['unchanged']
    decisions=load(B/'decisions.json');held=load(B/'scoring.json')
    examples={};out=[];assert len(held)==256
    for i,x in enumerate(held):
        b=load(B/'episodes'/f'{i:03d}.json');d=load(f'episodes/{i:03d}.json')
        assert x['id']==d['id']==b['id'] and b['t']==d['t']==QUESTIONS.index(x['question'])
        hit=lambda answer:int(score_case({**x,'task_name':'visual_qa'},answer,())[1])
        br=d['branches']
        h={k:hit(a['answer']) for k,a in br.items()}
        h.update(gn=hit(b['graph']),outer=hit(b['answer']),memory=hit(decisions[x['id']]['96']['memory']))
        results=d['results'] or {k:None for k in br}
        if d['results']:
            for arm,n in [('full','96'),('small','24')]:
                prior=decisions[x['id']][n]
                assert results[arm]==({'status':'ok','answer':prior['memory']} if prior['auto'] else {'status':'abstain'})
        stats={k:arm_stats(a,results[k],hit) for k,a in br.items()}
        stats['gn']=arm_stats(dict(trace=b['trace'],phases=b['phases'],answer=b['graph']),None,hit)
        change={}
        for k in ['small','masked']:
            paired=bool(d['same_prefix'] and d['results'] and results[k]!=results['full'])
            eligible=paired and bool(stats['full']['first'])
            switched=eligible and second(br[k])!=second(br['full'])
            change[k]=dict(different_receipt=int(paired),first_different_receipt=int(eligible),
                           second_action_changed=int(switched),
                           newly_stop=int(switched and second(br['full'])=='finish'),
                           newly_continue=int(switched and second(br[k])=='finish'),
                           answered_differently=int(paired and br[k]['answer']!=br['full']['answer']),
                           gain_when_switched=int(switched and h['full']>h[k]),
                           loss_when_switched=int(switched and h['full']<h[k]))
        out.append(dict(t=d['t'],hits=h,prefix=d['same_prefix'],actual_calls=d['actual_calls'],stats=stats,change=change))
        def record(key):
            if key not in examples:
                examples[key]=dict(index=i,t=d['t'],truth=x['answer'],gn=b['graph'],arms={k:trace_summary(a) for k,a in br.items()})
        if h['full']>h['gn']:record('gain')
        if h['full']<h['gn']:record('harm')
        for k in ('small','masked'):
            if h['full']>h[k] and change[k]['different_receipt']:record(k+'_gain')
            if h['full']<h[k] and change[k]['different_receipt']:record(k+'_harm')
            if change[k]['gain_when_switched']:record(k+'_gain_with_action')
            if change[k]['loss_when_switched']:record(k+'_harm_with_action')
    save('private_examples.json',examples)
    result=dict(total=summarize(out),tasks=[summarize([x for x in out if x['t']==t]) for t in range(len(QUESTIONS))])
    save('result.json',result)
    print(result['total'])
if __name__=='__main__':main()
