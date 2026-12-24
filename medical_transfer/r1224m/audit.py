"""Post-score decomposition of the gap. No alternative decision rule is fitted."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from score import read, TOOL, score_case


def main():
    result=read('result.json')['total']
    rows=read('scoring.json')
    totals=defaultdict(Counter)
    for i,x in enumerate(rows):
        episode=read(Path('episodes')/f'{i:03d}.json')
        assert x['id']==episode['id']
        arms=episode['branches']
        first=episode['first']
        vis=episode['visual']
        grade=lambda v:int(score_case({**x,'task_name':'visual_qa'},v,())[1])
        h,b,m=(grade(v) for v in [arms['history']['answer'],arms['bare']['answer'],vis['memory']])
        changed=first['history']['tool']!=first['bare']['tool']
        valid=first['history']['tool']==TOOL and vis['auto']
        path='not_selected' if first['history']['tool']!=TOOL else ('returned' if valid else 'abstain')
        category=['all',path]
        if changed:
            category.extend(['changed','changed_'+path])
        if vis['auto']:
            category.append('passes_gate')
        else:
            category.append('fails_gate')
        for key in category:
            totals[key].update(n=1,baseline=b,history=h,readout=m,
                recovered_vs_bare=int(h>b),loss_vs_bare=int(h<b),
                recovered_vs_readout=int(h>m),loss_vs_readout=int(h<m))
    assert totals['all']['history']==result['correct']['history']
    assert totals['all']['readout']==result['correct']['memory']
    assert totals['changed']['n']==result['comparisons']['bare']['action_change']
    assert totals['returned']['n']==result['costs']['history']['ok']
    assert totals['passes_gate']['readout']+totals['fails_gate']['baseline']==result['correct']['early']
    Path('audit.json').write_text(json.dumps(totals,indent=2,allow_nan=False))
    print({k:[v['n'],v['baseline'],v['history'],v['readout']] for k,v in totals.items()})


if __name__=='__main__':
    main()
