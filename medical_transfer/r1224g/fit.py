import json,sys
from pathlib import Path
import numpy as np
root=Path.cwd().parent
B=root/'r1224b';D=root/'r1224d';E=root/'r1224e';F=root/'r1224f'
sys.path[:0]=[str(B),str(E),str(root/'medical_transfer_v1/src')]
from policy import advantage,decide
from medical_hcl.evaluation import score_case
from toolspec import NAMES
def load(path):return json.loads(Path(path).read_text())
def save(name,obj):Path(name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def main():
    assert load(E/'done.json')['unchanged'] and (F/'locked.json').exists()
    support=load(B/'support.json')
    hist={};summary=[]
    with np.load(D/'bank.npz') as bank:
        for t,rows in enumerate(support):
            replies=[load(F/'training'/f'{t}_{j:02d}.json') for j in range(len(rows))]
            assert all(x['id']==r['id'] for x,r in zip(rows,replies))
            grade=lambda j,a:score_case({**rows[j],'task_name':'visual_qa'},a,())[1]
            for n in (24,96):
                data=advantage(bank[str(t)][:n],[x['answer'] for x in rows[:n]],[x['answer'] for x in replies[:n]],grade)
                hist[t,n]=data
                summary.append(dict(t=t,n=n,gain=sum(x['benefit']==1 for x in data),loss=sum(x['benefit']==-1 for x in data)))
    locked={}
    for i in range(240):
        # Completed episode, but only the executed tool and its response enter decide().
        e=load(E/'episodes'/f'{i:03d}.json')
        action=e['selected']
        locked[e['id']]={str(n):decide(hist[NAMES.index(action),n],e['memory'][str(n)]) for n in (24,96)} if action in NAMES else {}
    assert len(locked)==240
    save('hist.json',summary);save('locked.json',locked)
if __name__=='__main__':main()
