import os,json,time,random,math
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path.cwd().parent
data=root/'medical_transfer_v1/prepared_data'
cfg=json.loads((root/'agent_visual_20261115/protocol.json').read_text())
tasks=[('Are there any abnormalities in the image? Check all that are present.',['polyp','ulcerative colitis','oesophagitis']),('How many polyps are in the image?',['0','1']),('How many instrumnets are in the image?',['0','1'])]
rng=random.Random(241224)
used=set()
def panel(split,n):
    def rows(k):
        with open(data/k/'visual_qa'/(split+'.jsonl')) as f:
            yield from map(json.loads,f)
    visible={x['id']:x for x in rows('visible')}
    pools=defaultdict(list)
    for x in rows('private'):
        v=visible[x['id']]
        for t,(q,opts) in enumerate(tasks):
            if v['question']==q and x['answer'] in opts:
                m=x['metadata']
                pools[t,opts.index(x['answer'])].append((m['group_id'],m['pixel_id'],v))
    result=[[] for _ in tasks]
    for t,y in sorted(pools,key=lambda k:len(pools[k])):
        pool=pools[t,y];rng.shuffle(pool);count=0
        for g,p,v in pool:
            if g in used or p in used:continue
            used.update([g,p]);result[t].append((v,y));count+=1
            if count==n:break
        assert count==n,(split,t,y,count)
    for a,(_,opts) in zip(result,tasks):
        assert len(a)==n*len(opts)
        rng.shuffle(a)
    return result
