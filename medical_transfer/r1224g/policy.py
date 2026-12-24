"""Estimate whether an additional direct answer should replace an available skill output."""
from math import isqrt,sqrt
import numpy as np
from memory import score,margin

def advantage(X,labels,answers,grade):
    classes=sorted(set(labels))
    if len(classes)<2: raise ValueError('at least two answer classes required')
    Y=np.eye(len(classes))[[classes.index(y) for y in labels]]
    oof=np.zeros_like(Y)
    for j in range(5):
        test=np.arange(len(labels))%5==j
        oof[test]=score(X[~test],Y[~test],X[test])[0]
    return [dict(predicted=classes[i],margin=float(m),benefit=int(grade(l,classes[i]))-int(grade(l,answers[l])))
            for l,(i,m) in enumerate(zip(oof.argmax(1),margin(oof)))]

def decide(history,visual):
    average=sum(x['benefit'] for x in history)/len(history)
    candidates=[x for x in history if x['predicted']==visual['memory']]
    near=sorted(candidates,key=lambda a:abs(a['margin']-visual['margin']))[:isqrt(len(history))]
    k=len(near)
    local=(sum(a['benefit'] for a in near)+sqrt(k)*average)/(k+sqrt(k)) if k else average
    return dict(local=local,average=average,k=k,pick=local>=0,global_pick=average>=0)
