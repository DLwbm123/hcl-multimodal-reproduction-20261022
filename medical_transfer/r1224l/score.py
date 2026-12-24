"""Score each request once and keep repeated option positions paired."""
from pathlib import Path
from collections import Counter
import json, sys
import numpy as np
R = Path.cwd()
B, F, J = [R.parent / ('r1224' + s) for s in 'bfj']
sys.path.insert(0, str(R.parent / 'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case

TOOL = 'inspect_with_feedback'
STOP = 'finish'
def read(p):
    return json.loads(Path(p).read_text())


def events(a):
    return [e for e in a['trace']['events'] if e['node'] == 'execute']


def order(row, ref, tag, stats):
    assert len(row['decisions']) == len(row['original']) == 7
    exact = row['original'] == ref['scores']
    same = max(row['original'], key=row['original'].get) == ref['letter']
    stats[tag+'_n'] += 1
    stats[tag+'_score_diff'] += int(not exact)
    stats[tag+'_decision_diff'] += int(not same)
    stats[tag+'_ties'] += row['ties']
    stats[tag+'_mean_ties'] += int(row['mean_tie'])
    return same and exact


def first(rows):
    if not rows:
        return dict(n=0)
    counts = [a['decisions'].count(TOOL) for a in rows]
    return dict(n=len(rows), by_position=[sum(a['decisions'][p] == TOOL for a in rows) for p in range(7)],
        request_histogram=[counts.count(i) for i in range(8)],
        invariant=sum(len(set(a['decisions'])) == 1 for a in rows),
        mean_first=dict(Counter(a['selected'] for a in rows)))


def after(rows):
    if not rows:
        return dict(n=0)
    # H is last (index 6) at shift zero, index 0 at shift one.
    def at(a, position):
        return a['selected'] if position == 7 else a['decisions'][(position + 1) % 7]
    def result(p):
        out = Counter()
        for row in rows:
            f, m = (at(row[k],p) for k in ('full','masked'))
            out.update(dict(finish=int(f==STOP), abstain_finish=int(m==STOP),
                            new_stop=int(f==STOP and m!=STOP), reverse=int(f!=STOP and m==STOP),
                            changed=int(f!=m)))
        return dict(out)
    return dict(n=len(rows), by_stop_position=[result(p) for p in range(7)], balanced=result(7),
                every_position_new_stop=sum(all(a==STOP and b!=STOP for a,b in zip(
                    r['full']['decisions'],r['masked']['decisions'])) for r in rows))


def main():
    assert all(read(d/'done.json')['unchanged'] for d in (B,F,J,R))
    held = read(B/'scoring.json')
    decisions = read(B/'decisions.json')
    order_counts, costs, graph = Counter(), Counter(), Counter()
    firsts, same_first, paired, same_paired, hits, tasks = [], [], [], [], [], []
    for i in range(146,256):
        path = Path('episodes') / f'{i:03d}.json'
        b,f,j,new = [read(d/path) for d in (B,F,J,R)]
        x = held[i]
        assert x['id'] == b['id'] == f['id'] == j['id'] == new['id']
        arms = new['branches']
        a = arms['full']
        selection = a['choices'][0]
        firsts.append(selection)
        match = order(selection,j['branches']['full']['choices'][0],'first',order_counts)
        if match:
            same_first.append(selection)
        p = new['probe']
        if p:
            paired.append(p)
            same = [order(p[k],j['branches'][k]['choices'][1],k,order_counts) for k in ('full','masked')]
            if match and all(same):
                same_paired.append(p)
        r = new['results']
        decision = decisions[x['id']]['96']
        pred = {key:arm['answer'] for key,arm in arms.items()}
        pred.update(original=j['branches']['full']['answer'], gn=b['graph'],
                    static=f['branches']['full']['answer'], memory=decision['memory'])
        h = {k:int(score_case({**x,'task_name':'visual_qa'},v,())[1]) for k,v in pred.items()}
        hits.append(h)
        tasks.append(j['t'])
        steps = events(a)
        assert len(steps) <= 2 and len({e['tool'] for e in steps}) == len(steps)
        if steps:
            assert selection['selected'] == steps[0]['tool']
        ok = bool(r and r['full']['status']=='ok')
        if r:
            assert ok==decision['auto'] and r['masked']=={'status':'abstain'}
            if ok:
                assert r['full']['answer']==decision['memory'] and r['permuted']['answer']==decision['shuffled']
        if new['same_prefix']:
            for k, arm in arms.items():
                used = [e for e in events(arm) if e['tool']==TOOL]
                assert bool(used)==bool(r)
                if used:
                    assert len(used)==1 and json.loads(used[0]['result'])==r[k]
        early = bool(ok and new['same_prefix'] and steps and steps[0]['tool']==TOOL)
        if early:
            stop, masked_stop = [z['choices'][1]['selected']==STOP for z in (a,arms['masked'])]
            graph.update(dict(new_stop=int(stop and not masked_stop),reverse=int(not stop and masked_stop)))
        graph.update(dict(requested=int(bool(r)),ok=int(ok),aligned_ok_first=int(early),
                          mismatch=int(not new['same_prefix']),failed=int(a['trace']['status']!='completed'),
                          first_feedback=int(selection['selected']==TOOL),
                          correct_tool_lost=int(ok and h['memory'] and not h['full']),
                          corrected_tool=int(ok and not h['memory'] and h['full'])))
        costs.update(dict(tools=len(steps), action_prefills=7*len(a['choices']),
            generate_calls=len(a['phases'])-len(a['choices']),
            all_branch_prefills=new['actual_prefills'], probe_prefills=7*len(p),
            all_branch_generations=new['actual_calls']-new['actual_prefills']//7))
    assert len(firsts)==110 and len(paired)==77
    labels = np.array(tasks)
    rng = np.random.default_rng(241234)
    groups = [np.flatnonzero(labels==k) for k in np.unique(labels)]
    ix = np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    arrays = {k:np.array([h[k] for h in hits]) for k in hits[0]}
    comparisons = {}
    for k,a in arrays.items():
        if k=='full':
            continue
        d = arrays['full']-a
        comparisons[k] = dict(gain=int((d>0).sum()),loss=int((d<0).sum()),
                              ci=np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist())
    out = dict(n=len(hits),correct={k:int(a.sum()) for k,a in arrays.items()},
               vs=comparisons, graph=dict(graph), workload=dict(costs), checks=dict(order_counts),
               first=first(firsts), first_exact=first(same_first),
               after=after(paired), after_exact=after(same_paired))
    Path('result.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out['correct'], out['vs']['original'], out['graph'], out['checks'], out['first'])


if __name__=='__main__':
    main()
