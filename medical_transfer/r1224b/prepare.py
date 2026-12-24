"""Freeze source-separated episodes. No held answer is used to choose a case."""
import json,random
from collections import defaultdict
from pathlib import Path
from queries import SEED, QUESTIONS
here=Path.cwd()
parent=here.parent
prev=parent/'r1224'
origin=parent/'agent_visual_20261115'
D=parent/'medical_transfer_v1/prepared_data'
def read(f):
    return json.loads(f.read_text())
def dump(name,data):
    with Path(name).open('x') as f:json.dump(data,f,ensure_ascii=False)
def keys(row):
    m=row['metadata']
    return {m['group_id'],m['pixel_id']}
def bysplit(s):
    v={x['id']:x for x in map(json.loads,(D/'visible/visual_qa'/(s+'.jsonl')).read_text().splitlines())}
    return [{**v[x['id']],**x} for x in map(json.loads,(D/'private/visual_qa'/(s+'.jsonl')).read_text().splitlines())]
def first_round():
    # Run only the same deterministic allocation code, without loading the network.
    from allocation import panel,used
    panel('h_search',52)
    rows=panel('validation',36)
    assert {v['id'] for task in rows for v,y in task}=={x['id'] for x in read(prev/'private.json')}
    return set(used)
def main():
    skip=first_round()
    training=read(origin/'private_learning.json')
    for rows in [training[k] for k in ('train','selection','development')]+[read(origin/'private_confirmation.json'),read(origin/'fresh/private_final_state.json')['memory']['anchor']]:
        for x in rows:skip.update(keys(x))
    rng=random.Random(SEED)
    def pools(s,forbidden):
        out=[[] for _ in QUESTIONS]
        for x in bysplit(s):
            if x['question'] in QUESTIONS and keys(x).isdisjoint(forbidden):
                out[QUESTIONS.index(x['question'])].append(x)
        for p in out:rng.shuffle(p)
        return out
    def take(pool,n,excluded):
        selected=[]
        for x in pool:
            if keys(x).isdisjoint(excluded):
                selected.append(x);excluded.update(keys(x))
                if len(selected)==n:break
        assert len(selected)==n,(len(selected),n)
        return selected
    bank=[take(p,96,set()) for p in pools('h_search',skip)]
    for rows in bank:
        for x in rows:skip.update(keys(x))
    pv=pools('validation',skip)
    held=[]
    for t in sorted(range(len(pv)),key=lambda i:len(pv[i])):
        held+=take(pv[t],32,skip)
    rng.shuffle(held)
    assert len({x['metadata']['group_id'] for x in held})==len(held)==256
    assert len({x['metadata']['pixel_id'] for x in held})==len(held)
    public={'support_queries':sum(map(len,bank)),'support_groups':len({x['metadata']['group_id'] for rows in bank for x in rows}),'evaluation_groups':len(held),'original_test_read':False,'disjoint_checked':True,'seed':SEED}
    dump('support.json',bank)
    dump('inputs.json',[{k:x[k] for k in ('id','image','question','visible_context')} for x in held])
    dump('scoring.json',held)
    dump('panel.json',public)
    print(public)
if __name__=='__main__':main()
