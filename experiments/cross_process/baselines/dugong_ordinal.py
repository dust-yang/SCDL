"""Exploratory ordinal adaptation of Dugong (Sala et al., NeurIPS 2019).
Binary moments, source-tree dependencies, tied parameters and two task resolutions.
Not a full reproduction: independent threshold models and restricted graphical model.
"""
import itertools
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import isotonic_regression
from scipy import signal
from scipy.fft import next_fast_len,rfft,irfft
from weak_sources import abs_corr,block,BAND,SCALES
from data import ds

EDGES=((0,3),(0,4)) # source tree; other correlations via the shared parent
INDEPENDENT=tuple((i,j) for i,j in itertools.combinations(range(5),2) if not (i in (0,3,4) and j in (0,3,4)))
M=np.array([[int(k in (i,j)) for k in range(5)] for i,j in INDEPENDENT],float)
SIGNS=np.array([s for s in itertools.product((-1.,1.),repeat=5) if sum(s)>0])
EPS=1e-5
STATES=np.array(list(itertools.product((0,1),repeat=3)))

def coarse_scores(x,y):
    # Same five labeling functions over three consecutive windows.
    d=ds.MAX_LAG; w=len(y); x=np.asarray(x,float); y=np.asarray(y,float)
    a=np.stack([x[d-t:d-t+w] for t in range(d+1)])
    yp=np.r_[np.zeros(d),y-y.mean()]; xx=x-x.mean(); n=next_fast_len(len(xx)+len(yp)-1)
    cross=rfft(yp,n)*np.conj(rfft(xx,n)); mag=np.abs(cross)
    phat=irfft(np.divide(cross,mag,out=np.zeros_like(cross),where=mag>1e-12),n)[:d+1]
    sos=signal.butter(2,BAND,btype='bandpass',fs=1.,output='sos')
    return np.stack([abs_corr(a,y),np.abs(phat),abs_corr(np.diff(a,axis=-1),np.diff(y)),abs_corr(signal.sosfiltfilt(sos,a,axis=-1),signal.sosfiltfilt(sos,y)),np.mean([abs_corr(block(a,s),block(y,s)) for s in SCALES],axis=0)])

def extract(split):
    from weak_sources import scores
    fine=[]; coarse=[]; keys=[]; groups=[]
    for name in (['ul_train_seen'] if split=='train' else ['ul_test_seen','ul_test_unseen']):
        for r in ds.visible_records(name):
            start=len(fine)
            for k in range(r.count):
                fine.append(scores(*ds.window(r,k)).argmax(1)); keys.append((r.rid,k,0))
            for k in range(0,r.count-2,3):
                s=k*ds.WINDOW; w=3*ds.WINDOW; d=ds.MAX_LAG
                coarse.append(coarse_scores(r.x[s:s+d+w],r.y[s+d:s+d+w]).argmax(1)); groups.append([start+k+i for i in range(3)])
    assert len(keys)==(1716 if split=='train' else 454)
    return np.array(fine),np.array(coarse),keys,np.array(groups)

def fit_binary(v,p):
    # Algorithm 1, singleton-coverage specialization; sign ambiguity resolved
    # by positive majority assumption. Log-LS for Eq. 3, then products-to-joints.
    s=2*v.astype(float)-1; n=len(s); mean=s.mean(0); ymean=2*p-1
    c=np.array([(s[:,i]*s[:,j]).mean() for i,j in INDEPENDENT]); mag=np.exp(np.linalg.lstsq(M,np.log(np.maximum(np.abs(c),EPS)),rcond=None)[0]); sign=SIGNS[np.argmin(((np.array([SIGNS[:,i]*SIGNS[:,j] for i,j in INDEPENDENT]).T*mag[[i for i,j in INDEPENDENT]]*mag[[j for i,j in INDEPENDENT]]-c)**2).sum(1))]; raw=mag*sign
    # E[L Y] admissible range given marginals. Project empirical estimates to feasible joint probabilities.
    l=(1+mean)/2; low=4*np.maximum(0,l+p-1)-2*l-2*p+1; high=4*np.minimum(l,p)-2*l-2*p+1
    agree=np.clip(raw,low,high); joint=(1+mean+ymean+agree)/4
    # p(L=+ | Y=-,+); eps smoothing for finite likelihoods.
    mu=np.stack([(l-joint)/(1-p),joint/p]); mu=np.clip(mu,EPS,1-EPS)
    pair=[]; pair_adjust=[]; pair_raw=[]
    for i,j in EDGES:
        # Generalized agreement for product L_i L_j with independent reference sources.
        refs=np.array([1,2]); c3=np.array([(s[:,i]*s[:,j]*s[:,r]).mean() for r in refs]); a=agree[refs]
        mixed=float(np.dot(a,c3)/(np.dot(a,a)+EPS**2)); corr=float((s[:,i]*s[:,j]).mean())
        # E[L_i L_j | Y]; recover conditional joint probability then project to Frechet bounds.
        cond=np.array([(corr-mixed)/(2*(1-p)),(corr+mixed)/(2*p)])
        pp=(cond+2*mu[:,i]+2*mu[:,j]-1)/4
        lo=np.maximum(0,mu[:,i]+mu[:,j]-1); hi=np.minimum(mu[:,i],mu[:,j]); q=np.clip(pp,lo,hi)
        pair_raw.append(pp.tolist()); pair_adjust.append(float(np.max(np.abs(q-pp))))
        tab=np.stack([1-mu[:,i]-mu[:,j]+q,mu[:,j]-q,mu[:,i]-q,q],axis=1).reshape(2,2,2)
        # small uniform mixing ensures positive likelihood; exact marginals preserved via conditional smoothing of child instead
        pair.append(np.maximum(tab,0))
    residual=float(np.sqrt(np.mean((np.array([agree[i]*agree[j] for i,j in INDEPENDENT])-c)**2)))
    return dict(p=float(p),mu=mu.tolist(),pair=np.array(pair).tolist(),raw_agreement=raw.tolist(),agreement=agree.tolist(),moment_rmse=residual,single_projected=int(np.sum(np.abs(raw-agree)>1e-8)),pair_projected=int(np.sum(np.array(pair_adjust)>1e-8)),pair_max_adjust=pair_adjust,rank=int(np.linalg.matrix_rank(M)),raw_pair_pp=pair_raw)

def likelihood(v,model):
    v=np.asarray(v,int); mu=np.array(model['mu']); pair=np.array(model['pair']); out=np.zeros((len(v),2))
    # P(L0|Y) P(L1|Y) P(L2|Y) P(L3|L0,Y) P(L4|L0,Y).
    for y in (0,1):
        for i in (0,1,2): out[:,y]+=np.log(np.where(v[:,i],mu[y,i],1-mu[y,i]))
        for t,(i,j) in enumerate(EDGES):
            tab=pair[t,y]; cond=tab/tab.sum(1,keepdims=True); cond=(1-2*EPS)*cond+EPS
            out[:,y]+=np.log(cond[v[:,i],v[:,j]])
    return out

def fit(fine,coarse):
    models=[]
    for t in range(1,ds.N_CANDIDATES):
        p=(ds.N_CANDIDATES-t)/ds.N_CANDIDATES; pc=3*p*p-2*p**3
        models.append(dict(threshold=t,fine=fit_binary(fine>=t,p),coarse=fit_binary(coarse>=t,pc)))
    return models

def predict(fine,coarse,groups,models,use_coarse=True):
    out=np.empty((len(fine),ds.MAX_LAG))
    for j,model in enumerate(models):
        t=j+1; p=model['fine']['p']; lf=likelihood(fine>=t,model['fine']); prior=np.log([1-p,p]); logits=lf+prior
        prob=np.exp(logits[:,1]-logsumexp(logits,axis=1));
        if use_coarse:
            lc=likelihood(coarse>=t,model['coarse']); majority=(STATES.sum(1)>=2).astype(int)
            # Exact eight-state block posterior; prior is i.i.d. uniform ordinal, coarse median deterministic.
            log_joint=sum(logits[groups[:,k,None],STATES[None,:,k]] for k in range(3))+lc[:,majority]
            q=np.exp(log_joint-logsumexp(log_joint,axis=1,keepdims=True)); prob[groups]=(q@STATES)
        out[:,j]=prob
    # Independent binary models need monotone ordinal reconstruction (equal-weight PAVA).
    projected=np.array([isotonic_regression(row,increasing=False).x for row in out]); post=np.maximum(np.column_stack([np.ones(len(out)),projected])-np.column_stack([projected,np.zeros(len(out))]),0); assert np.allclose(post.sum(1),1)
    return out,projected,post
