"""Paired accuracy and observed latency. No per-request fields exported."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
R = Path.cwd()
E = R.parent / 'r1224e'
sys.path[:0] = [str(E), str(R.parent/'medical_transfer_v1/src')]
from toolspec import NAMES, FALLBACK
from medical_hcl.evaluation import score_case

ARMS = ('gn', 'direct', 'guard', 'json', 'compact')


def load(p):
    return json.loads(Path(p).read_text())


def q95(x):
    return np.quantile(x, [.025,.975]).tolist()


def summary(rows):
    types = np.array([r['t'] for r in rows])
    groups = [np.flatnonzero(types == i) for i in np.unique(types)]
    rng = np.random.default_rng(241230)
    idx = np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    hits = {k:np.array([r['hit'][k] for r in rows],dtype=int) for k in ARMS}
    times = {k:np.array([r['answers'][k]['seconds'] for r in rows]) for k in ARMS}
    stats, pairs = {}, {}
    for k in ARMS:
        requests = [r['answers'][k] for r in rows]
        count = Counter()
        for a,r in zip(requests,rows):
            count.update({a['path']:1, 'failed':int(a['failed']), 'generations':a['generations'],
                          'action_prefill':a['action_prefill'], 'extra_vision':a['extra_vision']})
            if k in ('json','guard','compact'):
                count['correct_route'] += int(a['selected'] == r['expected'])
                count['invalid'] += int(a['selected'] not in (*NAMES, FALLBACK))
                count['wrong_specialist'] += int(a['selected'] in NAMES and a['selected'] != r['expected'])
        t = times[k]
        stats[k]=dict(correct=int(hits[k].sum()), total=float(t.sum()), mean=float(t.mean()),
                      median=float(np.median(t)),p95=float(np.quantile(t,.95)),counts=dict(count))
        if k == 'compact':
            continue
        d=hits['compact']-hits[k]
        pairs[k]=dict(gain=int((d>0).sum()),loss=int((d<0).sum()),
                      accuracy_ci=q95(d[idx].mean(1)),time_ratio=float(t.sum()/times['compact'].sum()),
                      time_ratio_ci=q95(t[idx].sum(1)/times['compact'][idx].sum(1)),
                      compact_faster=int((times['compact']<t).sum()))
    return dict(n=len(rows), arms=stats, compact_vs=pairs)


def main():
    assert all(load(p/'done.json')['unchanged'] for p in (R,E))
    held=load(E/'scoring.json')
    assert len(held)==240
    checks=Counter()
    rows=[]
    per_form={k:{} for k in ['json','compact','guard']}
    for i,x in enumerate(held):
        path=Path('episodes')/f'{i:03d}.json'
        old, new=load(E/path),load(path)
        assert old['id']==new['id']==x['id']
        a=new['answers']
        assert set(a)==set(ARMS) and all(v['seconds']>0 for v in a.values())
        target=NAMES[x['t']] if x['t']<len(NAMES) else FALLBACK
        checks['sampled_shared']+=int(bool(new['others']))
        checks['sampled_unknown']+=int(new['others'] is None)
        for k in per_form:
            checks[k+'_route_diff']+=int(old['selected']!=a[k]['selected'])
            name=x['reworded']
            by_form=per_form[k].setdefault(name,dict(expected=target,selected=set()))
            assert by_form['expected']==target
            by_form['selected'].add(a[k]['selected'])
        visual=old['memory'].get('96',{})
        same_route=old['selected']==a['guard']['selected']
        checks['guard_readout_diff_given_route']+=int(same_route and
            (visual.get('memory') != (a['guard']['visual'] or {}).get('answer')))
        checks['guard_path_diff']+=int(bool(visual.get('auto'))!=(a['guard']['path']=='visual'))
        for k,pred in [('guard',old['answer']),('gn',old['graph']),('direct',old['direct']),
                       ('json',visual.get('memory',old['direct']))]:
            checks[k+'_answer_diff']+=int(pred!=a[k]['answer'])
        hits={k:bool(score_case({**x,'task_name':'visual_qa'},v['answer'],())[1]) for k,v in a.items()}
        rows.append(dict(t=x['t'],expected=target,answers=a,hit=hits))
    forms={}
    for k,table in per_form.items():
        assert len(table)==28
        forms[k]=dict(total=len(table),unstable=sum(len(x['selected'])!=1 for x in table.values()),
                      correct=sum(x['selected']=={x['expected']} for x in table.values()),
                      known_correct=sum(x['selected']=={x['expected']} and x['expected']!=FALLBACK for x in table.values()),
                      unsupported_correct=sum(x['selected']=={FALLBACK} and x['expected']==FALLBACK for x in table.values()))
    result=dict(total=summary(rows),known=summary([r for r in rows if r['t']<8]),
                unsupported=summary([r for r in rows if r['t']>=8]),checks=dict(checks),forms=forms)
    Path('result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['total'],checks,forms)


if __name__=='__main__':
    main()
