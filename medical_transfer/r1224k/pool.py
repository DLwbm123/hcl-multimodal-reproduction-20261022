"""Descriptive summary over complementary subsets with the same unmodified controller."""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
R = Path.cwd()
B, D, J = [R.parent/('r1224'+k) for k in 'bdj']
sys.path.insert(0,str(R.parent/'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case

TOOL = 'inspect_with_feedback'


def read(p):
    return json.loads(Path(p).read_text())


def actions(a):
    return [e for e in a['trace']['events'] if e['node']=='execute']


def prefix(a, drop_artifact=False):
    data = []
    for e in a['trace']['events']:
        if e['node']=='process':
            data.append(e['raw'])
        if e['node']!='execute':
            continue
        data.append([e['tool'],e['args']])
        if e['tool']==TOOL:
            break
        value = e['result']
        if drop_artifact and e['tool'] in ('inspect_region','segmentation'):
            obj = json.loads(value)
            obj.pop('artifact',None)
            value = obj
        data.append(value)
    return data


def aggregate(rows):
    hits = {k:np.asarray([r[k] for r in rows]) for k in rows[0] if k!='t'}
    result = dict(n=len(rows),correct={k:int(a.sum()) for k,a in hits.items()})
    pairs = {}
    rng = np.random.default_rng(241235)
    types = np.array([r['t'] for r in rows])
    groups = [np.flatnonzero(types==t) for t in np.unique(types)]
    idx = np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups],axis=1)
    for key, values in hits.items():
        if key=='normal':
            continue
        d = hits['normal'] - values
        pairs[key] = dict(gain=int((d>0).sum()),loss=int((d<0).sum()),
                          ci=np.quantile(d[idx].mean(axis=1),[.025,.975]).tolist())
    return dict(**result, normal_vs=pairs)


def main():
    assert all(read(d/'done.json')['unchanged'] for d in (B,D,J,R))
    held, decisions = read(B/'scoring.json'), read(B/'decisions.json')
    assert len(held)==len({x['id'] for x in held})==256
    for field in ('group_id','pixel_id'):
        assert len({x['metadata'][field] for x in held})==256
    all_rows, subsets = [], defaultdict(list)
    counts, first = Counter(), Counter()
    for i,x in enumerate(held):
        work,clean = (R,'normal') if i<146 else (J,'full')
        path = Path('episodes') / f'{i:03d}.json'
        b, d, ep = (read(base/path) for base in (B,D,work))
        assert x['id']==b['id']==d['id']==ep['id'] and b['t']==ep['t']
        m = decisions[x['id']]['96']
        n, masked = (ep['branches'][k] for k in (clean,'masked'))
        grade = lambda value: int(score_case({**x,'task_name':'visual_qa'},value,())[1])
        answers = dict(normal=n['answer'], masked=masked['answer'], gn=b['graph'],
            registered=d['branches']['full']['answer'], outer=b['answer'], memory=m['memory'])
        row = dict(t=b['t'], **{k:grade(v) for k,v in answers.items()})
        all_rows.append(row)
        r = ep['results']
        ok = bool(r and r[clean]['status']=='ok')
        assert ok==bool(r and m['auto'])
        if ok:
            assert r[clean]['answer']==m['memory']
        acts = actions(n)
        names = [e['tool'] for e in acts]
        assert bool(r)==(TOOL in names) and len(set(names))==len(names)<=2
        first_name = names[0] if names else 'none'
        first[first_name] += 1
        all_same = all(prefix(v)==prefix(n) for v in ep['branches'].values())
        assert all_same==ep['same_prefix']
        pair_same = prefix(n)==prefix(masked)
        counts.update(dict(requested=int(bool(r)), returned=int(ok),
            ignored_correct=int(ok and row['memory'] and not row['normal']),
            rescued_wrong=int(ok and not row['memory'] and row['normal']),
            followed_wrong=int(ok and not row['memory'] and n['answer']==m['memory']),
            returned_wrong=int(ok and not row['memory']),
            first_ok=int(ok and first_name==TOOL),
            tools=len(names), masked_tools=len(actions(masked)), failures=int(n['trace']['status']!='completed'),
            action_prefills=n['phases'].count('action_prefill'),
            generations=len(n['phases'])-n['phases'].count('action_prefill'),
            all_prefix_mismatch=int(not all_same), pair_mismatch=int(not pair_same),
            same_except_artifact=int(not pair_same and prefix(n,True)==prefix(masked,True))))
        group = 'ok' if ok else 'abstained' if r else 'no_request'
        subsets[group].append(row)
        if pair_same and ok:
            subsets['aligned_ok'].append(row)
        if all_same and ok and first_name==TOOL:
            subsets['aligned_first_ok'].append(row)
            assert len(n['choices'])>=2 and len(masked['choices'])>=2
            stop = n['choices'][1]['letter']=='H'
            stop_mask = masked['choices'][1]['letter']=='H'
            counts['new_stop'] += int(stop and not stop_mask)
            counts['reverse'] += int(not stop and stop_mask)
            if stop and not stop_mask:
                subsets['new_stop'].append(row)
    out = dict(total=aggregate(all_rows),counts=dict(counts),first=dict(first),
               groups={k:aggregate(v) for k,v in subsets.items()})
    for items,path,key in [(all_rows[:146],R,'normal'),(all_rows[146:],J,'full')]:
        known = read(path/'result.json')['total']['correct']
        assert sum(x['normal'] for x in items)==known[key]
        assert sum(x['masked'] for x in items)==known['masked']
    assert out['total']['correct']['gn']==101 and out['total']['correct']['memory']==228
    Path('pooled.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out['total'],out['counts'])


if __name__=='__main__':
    main()
