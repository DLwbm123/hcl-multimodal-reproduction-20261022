"""Describe known answer strings and image dependence after the primary evaluation."""
import json,sys
from pathlib import Path
from collections import Counter
from score import read,save,score_case
from toolspec import NAMES
from medical_hcl.evaluation import normalize
root=Path.cwd().parent
sys.path[:0]=[str(root/'r1224b'),str(root/'agent_visual_20261115/code')]
from queries import QUESTIONS
from episodic import question_key


def main():
    assert read('done.json')['unchanged']
    report=read('result.json')
    held=read('scoring.json')
    support=read(root/'r1224b/support.json')
    words=[set(normalize(x['answer']) for x in rows) for rows in support]
    table={name:{where:Counter() for where in ('all','inside','outside')} for name in ('gn','direct')}
    forms={question_key(x) for x in QUESTIONS}
    seen=set()
    basic=Counter()
    for i,x in enumerate(held):
        ep=read(f'episodes/{i:03d}.json')
        assert ep['id']==x['id']
        t=x['t']
        if t>=8:continue
        seen.add(x['reworded'])
        basic['gold_inside']+=int(normalize(x['answer']) in words[t])
        basic['known']+=1
        if ep['selected']!=NAMES[t] or not ep['memory']['96']['auto']:continue
        m=ep['memory']['96']
        hit=lambda a:int(score_case({**x,'task_name':'visual_qa'},a,())[1])
        for name,base in [('gn',ep['graph']),('direct',ep['direct'])]:
            new,old=hit(m['memory']),hit(base)
            group='inside' if normalize(base) in words[t] else 'outside'
            scores=dict(n=1,base=old,new=new,gain=int(new>old),loss=int(new<old),
                        gain_prior_wrong=int(new>old and not hit(m['majority'])),
                        prior=hit(m['majority']),knn=hit(m['knn']),shuffled=hit(m['shuffled']))
            table[name]['all'].update(scores)
            table[name][group].update(scores)
    assert len(seen)==16 and basic['known']==report['known']['n']
    basic['exact_question_matches']=sum(question_key(x) in forms for x in seen)
    basic['phrases']=len(seen)
    save('audit.json',dict(known=basic,correct_route_early_only=table))
    print(basic,table)


if __name__=='__main__':
    main()
