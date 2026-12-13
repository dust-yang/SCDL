"""Fixed window-level weak labeling functions; no access to labels or generator."""
import numpy as np
from scipy import signal
from scipy.fft import next_fast_len, rfft, irfft
from data import ds

NAMES=('ncc','gcc_phat','difference_ncc','bandlimited_ncc','multiscale_ncc')
BAND=(.02,.25) # cycles/sample; fixed before evaluation
SCALES=(2,4,5,10)

def abs_corr(a,b):
    a=a-a.mean(axis=-1,keepdims=True); b=b-b.mean(axis=-1,keepdims=True)
    denom=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide(np.abs(np.sum(a*b,axis=-1)),denom,out=np.zeros_like(denom),where=denom>1e-12)

def block(a,s):
    return a.reshape(*a.shape[:-1],-1,s).mean(axis=-1)

def scores(x,y):
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    d=ds.MAX_LAG; w=ds.WINDOW
    a=np.stack([x[d-t:d-t+w] for t in range(d+1)])
    ncc=abs_corr(a,y)
    # Linear cross-correlation with y aligned to the final W samples, zero padded
    # outside observed support. Positive lag means delayed output.
    yp=np.r_[np.zeros(d),y-y.mean()]; xx=x-x.mean()
    n=next_fast_len(len(xx)+len(yp)-1)
    cross=rfft(yp,n)*np.conj(rfft(xx,n)); mag=np.abs(cross)
    phat=irfft(np.divide(cross,mag,out=np.zeros_like(cross),where=mag>1e-12),n)[:d+1]
    diff=abs_corr(np.diff(a,axis=-1),np.diff(y))
    sos=signal.butter(2,BAND,btype='bandpass',fs=1.,output='sos')
    band=abs_corr(signal.sosfiltfilt(sos,a,axis=-1),signal.sosfiltfilt(sos,y))
    multi=np.mean([abs_corr(block(a,s),block(y,s)) for s in SCALES],axis=0)
    return np.stack([ncc,np.abs(phat),diff,band,multi])

def extract(split):
    names=['ul_train_seen'] if split=='train' else ['ul_test_seen','ul_test_unseen']
    keys=[]; vals=[]; margins=[]
    for name in names:
        for rec in ds.visible_records(name):
            for k in range(rec.count):
                s=scores(*ds.window(rec,k)); vals.append(s.argmax(axis=1)); margins.append(np.sort(s,axis=1)[:,-1]-np.sort(s,axis=1)[:,-2]); keys.append((rec.rid,k,rec.mode))
    assert len(keys)==(1065 if split=='train' else 426)
    return np.array(vals),keys,np.array(margins)
