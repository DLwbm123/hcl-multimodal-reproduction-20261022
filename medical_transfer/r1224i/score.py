from pathlib import Path
import json,sys
from binding import ORIGIN, build_plan, read, lines
sys.path.insert(0,str(Path.cwd().parent/'medical_transfer_v1/src'))
from medical_hcl.evaluation import score_case


def counts(rows):
    return dict(n=len(rows),correct={k:sum(x[k] for x in rows) for k in rows[0]},
                bound_vs={k:dict(gain=sum(x['bound']>x[k] for x in rows),
                                 loss=sum(x['bound']<x[k] for x in rows))
                          for k in rows[0] if k!='bound'})


def actions(ep):
    return [(e['tool'],e['args']) for e in ep['events'] if e['node']=='execute']


def main():
    done=read('done.json')
    audit,plan=build_plan()
    assert done['unchanged'] and done['lookup']==audit
    folder=ORIGIN/'confirm_GN'
    saved={r['prediction']['task_id']:r['prediction'].get('answer') or ''
           for r in lines(folder/'private_predictions.jsonl')}
    traces={r['sample_id']:r for r in lines(folder/'private_graph_traces.jsonl')}
    new={v['input']['id']:read(f'episodes/{i:03d}.json') for i,v in enumerate(plan)}
    rows=[];affected=[];types={'count':[],'color':[]}
    checks=dict(same_actions=0,same_answer=0,failed=0,final_triplets=0,calls=0,
                bound_changed_text=0,text_only_changed_text=0,verified_references=0)
    attached={}
    for log in sorted(Path('.').glob('attempt_*/ref.jsonl')):
        for receipt in lines(log):
            attached[receipt['query_id'],receipt['visual']]=receipt
    target={v['input']['id']:v['new'] for v in plan}
    for x in read(ORIGIN/'private_confirmation.json'):
        k=x['task_id'];old=saved[k]
        ans=dict(archive=old,original=old,bound=old,text=old)
        if k in new:
            r=new[k];assert k==r['id']
            ans.update(r['answers'])
            checks['same_answer']+=int(ans['original']==old)
            checks['same_actions']+=int(actions(r['trace'])==actions(traces[k]))
            checks['failed']+=int(r['trace']['status']!='completed')
            checks['final_triplets']+=int(r['phases'].count('graph_finalize')==3)
            checks['calls']+=len(r['phases'])
            checks['bound_changed_text']+=int(ans['original']!=ans['bound'])
            checks['text_only_changed_text']+=int(ans['original']!=ans['text'])
            if r['trace']['status']=='completed':
                for visual in (True,False):
                    receipt=attached[k,visual]
                    assert receipt['reference_ids']==target[k] and receipt['target_last']
                    assert receipt['images']==(len(target[k])+1 if visual else 1)
                checks['verified_references']+=1
        hit={key:int(score_case(x,a,())[1]) for key,a in ans.items()}
        rows.append(hit)
        if k in new:
            affected.append(hit)
            label='count' if x['question'].lower().startswith('how many') else 'color'
            types[label].append(hit)
    assert len(rows)==100 and len(affected)==len(plan)
    assert sum(x['archive'] for x in rows)==57
    result=dict(checks=checks,total=counts(rows),affected=counts(affected),
                by_question={k:counts(v) for k,v in types.items()})
    Path('result.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
