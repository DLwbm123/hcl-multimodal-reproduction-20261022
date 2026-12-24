"""Assemble an independent set of reworded requests, keeping item labels separate."""
from pathlib import Path
import sys,random,json
from forms import FORMS
root=Path.cwd().parent;B=root/'r1224b'
sys.path.append(str(B))
from queries import QUESTIONS
import importlib.util
spec=importlib.util.spec_from_file_location('panel_definition',B/'prepare.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def main():
    assert [q for q,_,_ in FORMS[:8]]==QUESTIONS
    assert len(FORMS)==14
    forms=[w for q,a,b in FORMS for w in (a,b)]
    assert len(set(forms))==28 and not set(forms)&set(QUESTIONS)
    skip=old.first_round()
    for rows in old.read(B/'support.json')+[old.read(B/'scoring.json')]:
        for x in rows:skip.update(old.keys(x))
    for directory in ('agent_visual_20261115','agent_stable_20261115'):
        path=root/directory
        for rows in [old.read(path/'private_confirmation.json'),old.read(path/'fresh/private_final_state.json')['memory']['anchor']]+[old.read(path/'private_learning.json')[k] for k in ('train','selection','development')]:
            for x in rows:skip.update(old.keys(x))
    eligible=old.bysplit('validation')
    rng=random.Random(241227);out=[]
    for t,(q,s1,s2) in enumerate(FORMS):
        candidates=[x for x in eligible if x['question']==q and old.keys(x).isdisjoint(skip)]
        rng.shuffle(candidates);count=0;quota=24 if t<8 else 8
        for x in candidates:
            if old.keys(x).isdisjoint(skip):
                out.append({**x,'reworded':(s1,s2)[count%2],'t':t,'form':count%2})
                skip.update(old.keys(x));count+=1
                if count==quota:break
        assert count==quota,(t,count,quota)
    rng.shuffle(out)
    assert len({x['metadata']['group_id'] for x in out})==len({x['metadata']['pixel_id'] for x in out})==len(out)==240
    old.dump('inputs.json',[dict(id=x['id'],question=x['reworded'],image=x['image'],visible_context=x['visible_context']) for x in out])
    old.dump('scoring.json',out)
    summary=dict(count=len(out),known=192,unsupported=48,forms=len(forms),groups=240,seed=241227)
    old.dump('panel.json',summary);print(summary)
if __name__=='__main__':main()
