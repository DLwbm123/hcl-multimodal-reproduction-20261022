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
base=panel('h_search',52)
print('allocated',list(map(len,base)),flush=True)
import torch
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from PIL import Image
torch.set_grad_enabled(False)
path=cfg['model_path']
proc=AutoProcessor.from_pretrained(path,min_pixels=256*784,max_pixels=256*784,local_files_only=True)
net=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
ids=[proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in 'ABC']
print('ready',ids,flush=True)
def img(v):
    with Image.open(v['image']) as im:return im.convert('RGB')
def infer(t,v,refs=()):
    q,opts=tasks[t];parts=[];images=[]
    for u,y in refs:
        images.append(img(u))
        parts.extend([dict(type='image'),dict(type='text',text='Historical example: '+opts[y]+'\n')])
    images.append(img(v))
    parts.extend([dict(type='image'),dict(type='text',text='Current image only. '+q+' '+ ' '.join(chr(65+j)+'. '+s for j,s in enumerate(opts))+' Answer with the letter only.')])
    text=proc.apply_chat_template([dict(role='user',content=parts)],tokenize=False,add_generation_prompt=True)
    batch=proc(text=[text],images=images,return_tensors='pt').to('cuda')
    feats=[]
    def capture(module,args,out):
        feats.append(out.float().mean(0).cpu().numpy())
    hook=net.visual.register_forward_hook(capture)
    try:logits=net(**batch,use_cache=False).logits[0,-1,ids[:len(opts)]].float()
    finally:hook.remove()
    return feats[0],logits.softmax(0).cpu().numpy()
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def predict(bank,z,prob):
    X,Y,mu,sh=bank
    k=norm(z-mu)@X.T
    W=k@np.linalg.inv(X@X.T+.1*np.eye(len(X)))
    def ridge(y):
        p=W@(y-y.mean(0))+y.mean(0)
        return np.exp(5*p)/np.exp(5*p).sum(1,keepdims=True)
    return ridge(Y),ridge(sh),Y[np.argsort(-k,axis=1)[:,:5]].mean(1),k
banks=[];weights=[];examples=[]
for t,items in enumerate(base):
    C=len(tasks[t][1]);train=[];dev=[]
    for y in range(C):
        b=[a for a in items if a[1]==y];train+=b[:40];dev+=b[40:]
    examples.append(train[::40])
    Z=[]
    for i,(v,y) in enumerate(train):
        b=proc.image_processor(images=[img(v)],return_tensors='pt').to('cuda')
        f=net.visual(b.pixel_values.to(net.dtype),grid_thw=b.image_grid_thw)
        Z.append(f.float().mean(0).cpu().numpy())
        if i%30==0:print('bank',t,i,flush=True)
    mu=np.mean(Z,0);Y=np.eye(C)[[y for v,y in train]]
    bank=(norm(np.stack(Z)-mu),Y,mu,np.random.default_rng(241224+t).permutation(Y))
    banks.append(bank)
    z,p=map(np.stack,zip(*(infer(t,v) for v,y in dev)))
    m=predict(bank,z,p)[0];truth=[y for v,y in dev]
    scores=[int((((1-w)*p+w*m).argmax(1)==truth).sum()) for w in (0,.5,1)]
    weights.append(int(np.argmax(scores))*.5)
    print('dev',t,scores,weights[-1],flush=True)
Path('locked.json').write_text(json.dumps(weights))
held=panel('validation',36)
rows=[]
for t,items in enumerate(held):
    z=[];p=[];fixed=[]
    for i,(v,y) in enumerate(items):
        f,a=infer(t,v);z.append(f);p.append(a)
        fixed.append(infer(t,v,examples[t])[1])
        if i%12==0:print('eval',t,i,flush=True)
    p=np.stack(p);m,sh,kn,k=predict(banks[t],np.stack(z),p);w=weights[t]
    preds={name:np.argmax(x,1) for name,x in dict(direct=p,fixed=fixed,knn=kn,ridge=m,shuffle=sh,policy=(1-w)*p+w*m).items()}
    for i,(v,y) in enumerate(items):
        rows.append(dict(id=v['id'],t=t,y=y,**{key:int(val[i]) for key,val in preds.items()},similarities=k[i].tolist()))
    Path('private.json').write_text(json.dumps(rows))
def report(r):
    hits={a:np.array([int(x[a]==x['y']) for x in r]) for a in preds}
    out={'n':len(r),'correct':{a:int(v.sum()) for a,v in hits.items()}}
    gen=np.random.default_rng(241224)
    for a,v in hits.items():
        d=hits['policy']-v
        samples=np.zeros(5000)
        for g in sorted(set((x['t'],x['y']) for x in r)):
            b=d[[(x['t'],x['y'])==g for x in r]]
            samples+=gen.choice(b,(5000,len(b))).sum(1)
        out[a]=[int((d>0).sum()),int((d<0).sum()),np.quantile(samples/len(r),[.025,.975]).tolist()]
    return out
result=[report(rows)]+[report([x for x in rows if x['t']==t]) for t in range(3)]
Path('result.json').write_text(json.dumps(result,indent=2))
print('complete',result[0],flush=True)
