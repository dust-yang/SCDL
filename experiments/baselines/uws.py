"""Gaussian graph weak supervision (UWS adaptation)."""
import numpy as np
from itertools import combinations

NCC_EDGES=((0,3),(0,4),(3,4))

def fit_gaussian(l,edges=NCC_EDGES):
    """Appendix D distance triplets; correlated Gaussian MLE (Eq. 3).
    Nonedge error cross-moments are zero under the working graph assumption.
    Negative MLE coefficients are allowed by a positive definite covariance.
    """
    l=np.asarray(l,dtype=float); n,m=l.shape; E={tuple(sorted(x)) for x in edges}
    d=((l[:,:,None]-l[:,None,:])**2).mean(axis=0)
    estimates=[]
    for i in range(m):
        t=[(d[i,j]+d[i,k]-d[j,k])/2 for j,k in combinations([q for q in range(m) if q!=i],2) if not any(tuple(sorted(p)) in E for p in ((i,j),(i,k),(j,k))) ]
        if not t: raise ValueError(f'No eligible triplet for LF {i}')
        estimates.append(t)
    v=np.array([np.mean(t) for t in estimates]); cov=np.diag(v)
    for i,j in E: cov[i,j]=cov[j,i]=(v[i]+v[j]-d[i,j])/2
    eig=np.linalg.eigvalsh(cov)
    if eig.min()<=0: raise ValueError(f'Non-positive-definite error covariance: {eig}')
    precision=np.linalg.inv(cov); theta=precision@np.ones(m); w=theta/theta.sum()
    return dict(method='appendix_D_gaussian_MLE',distance_moments=d.tolist(),error_second_moments=v.tolist(),error_covariance=cov.tolist(),error_eigenvalues=eig.tolist(),weights=w.tolist(),precision=precision.tolist(),canonical_accuracy=theta.tolist(),condition_number=float(np.linalg.cond(cov)),negative_weights=int((w<0).sum()),triplet_estimates=[list(map(float,t)) for t in estimates],assumed_dependencies=sorted(E),correlation=np.corrcoef(l,rowvar=False).tolist(),prior_used=False)
