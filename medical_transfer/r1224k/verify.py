"""The check sees a received value, the target image representation and the support bank."""
from collections import Counter
import numpy as np
from memory import unit

EMPTY={'status':'abstain'}
CONDITIONS=('normal','checked','stale','stale_checked','masked')


def neighbors(bank,labels,z):
    center=bank.mean(0)
    similarity=unit(z-center)@unit(bank-center).T
    nearest=np.argsort(-similarity,axis=1)[0,:5]
    return Counter(labels[i] for i in nearest)


def verify(received,votes):
    if received['status']=='ok' and votes.get(received['answer'],0)>=3:
        return received
    return EMPTY


def variants(original,votes,prev):
    stale=prev if prev is not None and original['status']=='ok' else original
    return dict(normal=original,checked=verify(original,votes),stale=stale,
                stale_checked=verify(stale,votes),masked=EMPTY)


def previous(history,t,current):
    if t not in history:return None
    key,receipt=history[t]
    assert key!=current and receipt['status']=='ok'
    return receipt


def remember(history,episode):
    r=episode['results']
    if r and r['normal']['status']=='ok':
        history[episode['t']]=(episode['id'],r['normal'])
