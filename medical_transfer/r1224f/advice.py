"""Feedback model. Labels enter only on support rows."""
import numpy as np
from memory import score,margin,unit,calibrate
def train(X,answers,direct,grade):
    vocab=sorted(set(answers))
    Y=np.eye(len(vocab))[[vocab.index(a) for a in answers]]
    gate=calibrate(X,Y)
    p=np.empty_like(Y)
    for k in range(5):
        val=np.arange(len(X))%5==k
        p[val]=score(X[~val],Y[~val],X[val])[0]
    direct_hit=np.array([int(grade(i,a)) for i,a in enumerate(direct)])
    use=np.zeros(len(X),bool) if gate['threshold'] is None else margin(p)>=gate['threshold']
    outcomes=np.array([int(grade(i,vocab[int(j)])) for i,j in enumerate(p.argmax(1))])
    gains=np.where(use,outcomes-direct_hit,0)
    return gains,dict(n=len(X),direct_correct=int(direct_hit.sum()),accepted=int(use.sum()),
                      gains=int((gains>0).sum()),harms=int((gains<0).sum()),mean=float(gains.mean()))
def choose(X,Z,gains):
    mx=X.mean(0)
    sim=unit(Z-mx)@unit(X-mx).T
    neighbors=np.argsort(-sim,axis=1)[:,:12]
    local=(gains[neighbors].sum(1)+8*gains.mean())/20
    return [{'estimate':float(a),'local':bool(a>0.05),'global':bool(gains.mean()>0.05)} for a in local]
