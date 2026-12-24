"""A question-scoped feedback memory with calibration from out-of-fold hits."""
import numpy as np
from queries import SEED
def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
def score(X,Y,Z):
    mu=X.mean(0)
    x=unit(X-mu)
    z=unit(Z-mu)
    similarity=z@x.T
    W=np.linalg.solve(x@x.T+0.1*np.eye(len(X)),Y-Y.mean(0))
    return similarity@W+Y.mean(0),similarity
def margin(p):
    return np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]
def calibrate(X,Y):
    # Each row here belongs to a different group within a question.
    p=np.zeros_like(Y)
    for k in range(5):
        idx=np.arange(len(X))%5==k
        p[idx]=score(X[~idx],Y[~idx],X[idx])[0]
    hit=p.argmax(1)==Y.argmax(1)
    m=margin(p)
    z=1.64485362695
    for cut in sorted(set(m)):
        ids=m>=cut
        n=int(ids.sum())
        if n<12:break
        r=hit[ids].mean()
        lo=(r+z*z/(2*n)-z*np.sqrt(r*(1-r)/n+z*z/(4*n*n)))/(1+z*z/n)
        if lo>=0.75:
            return dict(threshold=float(cut),covered=n,hits=int(hit[ids].sum()),lower=float(lo))
    return dict(threshold=None,covered=0,hits=0,lower=None)
def route(t,features,answers,query):
    vocabulary=sorted(set(answers))
    Y=np.eye(len(vocabulary))[[vocabulary.index(a) for a in answers]]
    if len(vocabulary)<2:raise ValueError('constant support')
    rule=calibrate(features,Y)
    scores,similarity=score(features,Y,query)
    neg=score(features,np.random.default_rng(SEED+t).permutation(Y),query)[0]
    margin_values=margin(scores)
    votes=Y[np.argsort(-similarity,axis=1)[:,:5]].mean(1)
    def name(vec):return vocabulary[int(np.argmax(vec))]
    results=[]
    for j,m in enumerate(margin_values):
        results.append(dict(auto=rule['threshold'] is not None and bool(m>=rule['threshold']),
                            margin=float(m),memory=name(scores[j]),knn=name(votes[j]),
                            majority=name(Y.mean(0)),shuffled=name(neg[j])))
    return rule,results
