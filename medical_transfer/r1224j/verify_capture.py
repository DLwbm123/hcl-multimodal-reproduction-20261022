"""Verify one trace. Save only counts, phases and comparison flags."""
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def main():
    audit = load('probe/check.json')
    io = [json.loads(line) for line in Path('probe/private_io.jsonl').read_text().splitlines()]
    assert audit['unchanged'] and audit['prefix']
    assert all(audit['branch_checks'].values()) and all(audit['scores'].values())
    assert len(io)==audit['original_calls']==audit['recorded_calls']==13
    assert audit['current_images']==[0]*3+[1]*10 and not any(audit['historical_images'])
    assert [x['phase'] for x in io]==[
        'structure_task','plan_workflow','select_memory',
        'action_prefill','action_prefill','graph_finalize',
        'action_prefill','action_prefill','graph_tool','graph_finalize',
        'action_prefill','action_prefill','graph_finalize']
    assert io[3]==io[6]==io[10]
    idx = load('private_cases.json')['masked_gain_switch']['index']
    results = load('episodes/%03d.json' % idx)['results']
    def escaped(key):
        return json.dumps(json.dumps(results[key],ensure_ascii=False),ensure_ascii=False)[1:-1]
    def replaced(i, j, arm):
        s = io[i]['prompt']
        return s.count(escaped('full'))==1 and s.replace(escaped('full'),escaped(arm))==io[j]['prompt']
    assert replaced(4,7,'masked') and replaced(4,11,'permuted')
    assert replaced(5,12,'permuted') and io[5]['system']==io[12]['system']
    assert io[4]['output']['letter']==io[11]['output']['letter']=='H'
    assert io[7]['output']['letter']=='B'
    assert io[5]['output'].strip()!=io[12]['output'].strip()
    audit.update(same_initial_action=True, second_differs_only_in_receipt=True,
                 swapped_final_prompt_differs_only_in_receipt=True)
    with Path('audit.json').open('x') as f:
        json.dump(audit,f,indent=2,allow_nan=False)
    print('Verified single example, observations, actions and final prompts')


if __name__=='__main__':
    main()
