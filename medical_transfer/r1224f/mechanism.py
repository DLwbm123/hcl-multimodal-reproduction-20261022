"""Secondary audit after observing early traces. Never changes the locked policy."""
from collections import Counter
from pathlib import Path
import json
from score import B, R, load, save, step2, score_case
NEW='inspect_with_feedback'


def tool_steps(branch):
    return [(x['tool'],x['args']) for x in branch['trace']['events'] if x['node']=='execute']


def audit(rows):
    counts=Counter();transitions=Counter()
    for item in rows:
        counts.update(item['counts'])
        if item['change']:transitions[item['change']]+=1
    return dict(n=len(rows),counts=dict(counts),transitions=dict(transitions))


def main():
    assert load(R/'done.json')['unchanged']
    held=load(B/'scoring.json')
    locked=load(R/'locked.json')
    rows=[];examples={}
    for i in range(128,256):
        ep=load(R/'episodes'/f'{i:03d}.json')
        x=held[i]
        assert x['id']==ep['id']
        local=locked[x['id']]['local']
        a,b=[ep['branches'][k] for k in ('full','masked')]
        calls=tool_steps(a)
        receipts=ep['results']
        c=Counter(invoked=int(bool(receipts)),
                  first=int(bool(calls) and calls[0][0]==NEW),
                  prefix_mismatch=int(not ep['same_prefix']),
                  surface_logged=int('changed_surface' in ep),
                  interface_edited=int(ep.get('changed_surface',False)),
                  repeats=int(len(calls)==2 and calls[0]==calls[1]),
                  post_repair=int(i>=147))
        change=None
        hit=lambda r:int(score_case({**x,'task_name':'visual_qa'},r['answer'],())[1])
        if ep['same_prefix'] and receipts and receipts['full']!=receipts['masked']:
            c['paired_receipt']=1
            c['same_final']=int(a['answer']==b['answer'])
            c['gain']=int(hit(a)>hit(b))
            c['loss']=int(hit(a)<hit(b))
            if calls[0][0]==NEW:
                c['first_paired']=1
                change=step2(b)+'->'+step2(a)
                switch=step2(b)!=step2(a)
                diff=calls[1:]!=tool_steps(b)[1:]
                c['tool_or_stop_changed']=int(switch)
                c['arguments_only']=int(not switch and diff)
                c['same_execution']=int(not diff and not switch)
                for name,branch in [('full',a),('masked',b)]:
                    c[name+'_placeholder']=int(any(args.get('instruction')=='specific visual request'
                                                     for _,args in tool_steps(branch)[1:]))
                category='tool' if switch else 'arguments' if diff else 'same'
                for tag in ('gain','loss'):
                    if c[tag]:
                        c[category+'_'+tag]=1
                        examples.setdefault(category+'_'+tag,
                          dict(t=ep['t'],local=local,truth=x['answer'],full=a['answer'],masked=b['answer'],
                               full_calls=calls,masked_calls=tool_steps(b)))
        rows.append(dict(counts=c,change=change,local=local))
    save('private_mechanism.json',examples)
    result=dict(static=audit(rows),advised_only=audit([x for x in rows if x['local']]))
    save('mechanism.json',result)
    print(result)


if __name__=='__main__':
    main()
