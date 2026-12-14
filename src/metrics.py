import numpy as np
from src.common import LABELS, STEP


def matrix(y, pred):
    return np.bincount((y+1)*3+pred+1, minlength=9).reshape(3,3)


def summarize(y, pred):
    m = matrix(y,pred)
    tp = np.diag(m)
    row, col = m.sum(axis=1), m.sum(axis=0)
    f = 2*tp / np.maximum(row+col, 1)
    per_class = {
        name: dict(precision=float(tp[i]/max(col[i],1)), recall=float(tp[i]/max(row[i],1)),
                   f1=float(f[i]), support=int(row[i]), predicted=int(col[i]))
        for i,name in enumerate(LABELS)}
    return dict(n=len(y), macro_f1=float(f.mean()), accuracy=float(tp.sum()/len(y)),
                confusion_matrix=m.tolist(), per_class=per_class)


def adjacent(d):
    return (np.diff(d["t"]) == STEP) & (np.diff(d["instrument"]) == 0)


def runs(y, connected):
    start = np.r_[0,np.flatnonzero(~connected | (np.diff(y) != 0))+1]
    return start, np.diff(np.r_[start,len(y)])


def temporal(d, pred):
    y = d["y"]
    connected = adjacent(d)
    s, lengths = runs(pred, connected)
    # A-B-A with B lasting 1 or 2 minutes, while the reference stays constant.
    i = np.arange(1, len(s)-1)
    i = i[(lengths[i]<=2) & (pred[s[i-1]]==pred[s[i+1]]) &
          connected[s[i]-1] & connected[s[i+1]-1]]
    same = (y[s[i]-1]==y[s[i]]) & (y[s[i]]==y[s[i+1]]) & (y[s[i]]==y[s[i+1]-1])
    switches = int((connected & (np.diff(pred)!=0)).sum())
    a, n = runs(y, connected)
    a, n = a[y[a]!=0], n[y[a]!=0]
    delay = np.full(len(a),-1,dtype="int32")
    for k in range(10):
        idx = np.flatnonzero((delay<0) & (n>k))
        hits = idx[pred[a[idx]+k]==y[a[idx]]]
        delay[hits] = k
    found = delay >= 0
    return dict(switches=switches, switches_per_1000=1000*switches/max(int(connected.sum()),1),
                short_false_switches=int(same.sum()), false_per_1000=1000*int(same.sum())/max(int(connected.sum()),1),
                mean_duration_min=float(lengths.mean()), median_duration_min=float(np.median(lengths)),
                mean_by_class_min={name:float(lengths[pred[s]==i].mean()) if (pred[s]==i).any() else None
                                 for i,name in zip((-1,0,1),LABELS)},
                direction_runs=len(a), missed_share=float(1-found.mean()) if len(a) else None,
                mean_delay_min=float(delay[found].mean()) if found.any() else None)
