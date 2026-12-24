"""Use all remaining eligible requests. No class or model outcome filters."""
import json, random, sys
from collections import Counter
from pathlib import Path

R = Path.cwd()
root = R.parent
B = root / 'r1224b'
sys.path.insert(0,str(B))
import prepare as old
from queries import QUESTIONS


def main():
    skip = old.first_round()
    for rows in old.read(B/'support.json')+[old.read(B/'scoring.json'),old.read(root/'r1224e/scoring.json')]:
        for x in rows:
            skip.update(old.keys(x))
    for name in ('agent_visual_20261115','agent_stable_20261115'):
        d = root / name
        splits = old.read(d/'private_learning.json')
        for rows in [old.read(d/'private_confirmation.json'),
                     old.read(d/'fresh/private_final_state.json')['memory']['anchor'],
                     splits['train'],splits['selection'],splits['development']]:
            for x in rows:
                skip.update(old.keys(x))
    rows = [x for x in old.bysplit('validation') if old.keys(x).isdisjoint(skip) and x['question'] in QUESTIONS]
    ids = {x['id'] for x in rows}
    groups = {x['metadata']['group_id'] for x in rows}
    pixels = {x['metadata']['pixel_id'] for x in rows}
    assert len({(x['metadata']['group_id'],x['metadata']['pixel_id']) for x in rows})==len(groups)==len(pixels)==36
    assert len({(x['metadata']['group_id'],x['question']) for x in rows})==len(rows)==len(ids)==164
    per_task = [sum(x['question']==q for x in rows) for q in QUESTIONS]
    assert per_task == [5,6,34,31,36,5,11,36]
    rng = random.Random(241236)
    rng.shuffle(rows)
    shifts = [i%7 for i in range(len(rows))]
    rng.shuffle(shifts)
    profile = old.read(root/'r1224f/fit.json')
    assert len(profile)==8 and all(s['n']==96 for s in profile)
    cards = [dict(n=s['n'],direct=s['direct_correct'],specialist_then_direct=s['direct_correct']+s['gains']-s['harms'])
             for s in profile]
    assert all(0<=r['direct']<=r['specialist_then_direct']<=r['n'] for r in cards)
    summary = dict(n=len(ids),groups=len(groups),pixels=len(pixels),per_task=per_task,
                   shift_count=dict(Counter(shifts)),seed=241236,excluded=True)
    summary['requests_per_group'] = dict(Counter(Counter(x['metadata']['group_id'] for x in rows).values()))
    old.dump('inputs.json',[{k:x[k] for k in ('id','question','visible_context','image')} for x in rows])
    old.dump('scoring.json',rows)
    old.dump('shifts.json',shifts)
    old.dump('cards.json',cards)
    old.dump('panel.json',summary)
    print(summary)


if __name__=='__main__':
    main()
