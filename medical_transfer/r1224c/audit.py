"""Post-hoc count of gains on already-vocabulary-valid old outputs. No policy changes."""
from pathlib import Path
import json,sys
from collections import Counter
p=Path.cwd().parent;sys.path.insert(0,str(p/'medical_transfer_v1/src'))
from medical_hcl.evaluation import normalize,score_case
def load(path):return json.loads(path.read_text())
def keys(x):return {x['metadata']['group_id'],x['metadata']['pixel_id']}
result={};examples={}
for panel,source,arm in [('visual','agent_visual_20261115','GN'),('stable','agent_stable_20261115','GR')]:
    d=p/source
    rows=load(d/'private_confirmation.json')
    banned=set().union(*[keys(x) for x in rows])
    support=load(p/'r1224b'/'support.json')
    vocab={group[0]['question']:{normalize(z['answer']) for z in group if keys(z).isdisjoint(banned)} for group in support}
    choices=load(Path('private_'+panel+'.json'))
    answers={x['prediction']['task_id']:x['prediction']['answer'] for x in map(json.loads,open(d/('confirm_'+arm)/'private_predictions.jsonl'))}
    data=Counter();case={}
    for i,x in enumerate(rows):
        k=x['task_id'];obs=choices.get(k,{})
        if not obs.get('auto'):continue
        a=answers[k] or '';m=obs['memory']
        correct=lambda ans: int(score_case(x,ans,())[1])
        group='known' if normalize(a) in vocab[x['question']] else 'other'
        data[group+'_n']+=1
        data[group+'_old']+=correct(a);data[group+'_new']+=correct(m)
        data[group+'_majority']+=correct(obs['majority'])
        if correct(a)!=correct(m):
            outcome='gain' if correct(m) else 'loss'
            data[group+'_'+outcome]+=1
            if correct(m) and not correct(obs['majority']):
                data[group+'_gain_against_prior']+=1
                case.setdefault(group,(x['question'],a,m,obs['majority'],obs['margin']))
    result[panel]=dict(data);examples[panel]=case
Path('audit.json').write_text(json.dumps(result,indent=2))
Path('private_audit.json').write_text(json.dumps(examples,indent=2))
print(result)
