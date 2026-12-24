"""Descriptive audit of output vocabulary mismatch and paired visual signal."""
from report import load,save,grade
from medical_hcl.evaluation import normalize
from collections import Counter,defaultdict
import numpy as np
data=load('scoring.json')
choices=load('decisions.json')
vocab=[{normalize(x['answer']) for x in r} for r in load('support.json')]
tab=defaultdict(Counter)
rows=[]
for i,x in enumerate(data):
    r=load(f'episodes/{i:03d}.json');assert r['id']==x['id'];t=r['t']
    v=choices[r['id']]['96'];g=grade(x,r['graph']);m=grade(x,v['memory']);a=grade(x,r['answer'])
    p=grade(x,v['majority']);k=grade(x,v['knn']);s=grade(x,v['shuffled'])
    rows.append([t,m,k,p,s])
    for name in ['all',str(t),'known' if normalize(r['graph']) in vocab[t] else 'other']:
        u=tab[name];u.update(dict(n=1,gn=g,mem=m,policy=a,majority=p,knn=k,shuffled=s,
                    policy_gain=int(a>g),policy_harm=int(a<g),gains_off_prior=int(a>g and not p),
                    mem_gain=int(m>g),mem_harm=int(m<g),outside=int(normalize(x['answer']) not in vocab[t])))
arr=np.array(rows);rng=np.random.default_rng(241225)
idx=np.concatenate([rng.choice(np.flatnonzero(arr[:,0]==t),size=(5000,32)) for t in range(8)],axis=1)
extra={}
for j,key in enumerate(('knn','prior','shuffle'),start=2):
    d=arr[:,1]-arr[:,j];extra[key]=dict(gain=int(sum(d>0)),loss=int(sum(d<0)),ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
save('audit.json',dict(summary=dict(tab),memory=extra))
print(tab['known'],tab['other'],extra)
