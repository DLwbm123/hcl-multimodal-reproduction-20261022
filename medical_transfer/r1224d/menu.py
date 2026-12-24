"""Distinguish a change in menu context from actually executing the new tool."""
from pathlib import Path
from collections import Counter
import json
def load(p):return json.loads(p.read_text())
def actions(branch):
    return [(e['tool'],e['args']) for e in branch['trace']['events'] if e['node']=='execute']
def main():
    p=Path.cwd()
    assert load(p/'done.json')['unchanged']
    first=[Counter(),Counter()];alltools=[Counter(),Counter()]
    tab=Counter()
    for i in range(256):
        f='episodes/%03d.json'%i
        a=load(p.parent/'r1224b'/f)
        b=load(p/f)
        assert a['id']==b['id']
        old,new=actions(a),actions(b['branches']['full'])
        raw=[e['raw'] for e in b['branches']['full']['trace']['events'] if e['node']=='process']
        tab['new_controller_outputs']+=len(raw)
        tab['mentions_new_tool']+=sum('inspect_with_feedback' in v for v in raw)
        for j,v in enumerate([old,new]):
            if v:first[j][v[0][0]]+=1
            alltools[j].update(k for k,y in v)
        tab['tool_order_change']+=int([x[0] for x in old]!=[x[0] for x in new])
        tab['action_change']+=int(old!=new)
        tab['answer_string_change']+=int(a['graph']!=b['branches']['full']['answer'])
        tab['new_repeated_identical']+=int(len(new)==2 and new[0]==new[1])
        tab['old_repeated_identical']+=int(len(old)==2 and old[0]==old[1])
    result=dict(counts=tab,first_action=first,total_tools=alltools)
    print(result);Path('menu.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
