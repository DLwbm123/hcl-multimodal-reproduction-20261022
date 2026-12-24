"""Sanity-check the saved input fields without disclosing any question or response."""
from pathlib import Path
import json


def main():
    load=lambda p:json.loads(Path(p).read_text())
    info=load('replay.json')
    raw=[json.loads(s) for s in Path('probe/private_io.jsonl').read_text().splitlines()]
    logs=[json.loads(s) for s in Path('probe/ref.jsonl').read_text().splitlines()]
    sample=load('private_cases.json')['masked_gain']['index']
    results=load('episodes/%03d.json'%sample)['results']
    def receipt(k):
        return json.dumps(json.dumps(results[k],ensure_ascii=False),ensure_ascii=False)[1:-1]
    def differs_only_in_receipt(i):
        p=raw[i]['prompt']
        return p.count(receipt('full'))==1 and p.replace(receipt('full'),receipt('masked'))==raw[i+4]['prompt']
    assert len(raw)==info['recorded_calls']==info['original_calls']==11
    assert all(info['branch_checks'].values()) and info['prefix'] and info['unchanged']
    assert len(logs)==2 and logs[0]['reference_ids']==logs[1]['reference_ids']
    assert all(raw[i]['system']==raw[i+4]['system'] for i in range(3,7))
    assert all(raw[i]['prompt']==raw[i+4]['prompt'] for i in (3,5))
    assert all(differs_only_in_receipt(i) for i in (4,6))
    assert all(raw[i]['output']==raw[i+4]['output'] for i in (3,4,5))
    assert raw[6]['output']!=raw[10]['output']
    print('paired replay, prompts and references verified')


if __name__=='__main__':
    main()
