"""Reusable marginal-preserving Gaussian factor copula, NumPy/SciPy only.
Input one crash at a time; exact support, numerical quadrature. No fitting.
Caller must compare increasing orders; no guarantee of convergence for arbitrary inputs.
"""
import numpy as np
from scipy.special import ndtr, ndtri, roots_hermitenorm, log_ndtr, logsumexp
from functools import lru_cache

def order(q):
    if isinstance(q,(bool,np.bool_)) or not isinstance(q,(int,np.integer)) or not 2<=q<=384: raise ValueError('quadrature order must be integer 2–384')
    return int(q)

@lru_cache(maxsize=16)
def _rule(q):
    x,w=roots_hermitenorm(q); w=w/np.sqrt(2*np.pi); x.setflags(write=False); w.setflags(write=False); return x,w

def rule(q): return _rule(order(q))

def probabilities(prob):
    a=np.asarray(prob,float)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all() or not ((a>0)&(a<1)).all(): raise ValueError('nonempty one-dimensional probabilities strictly between zero and one required')
    return a

def validated_pmf(pmf,n):
    if pmf.shape!=(n+1,) or not np.isfinite(pmf).all() or (pmf< -1e-10).any() or abs(pmf.sum()-1)>1e-8: raise RuntimeError('invalid count PMF')
    return pmf

def valid_unit(v):
    # Require nonmissing, hashable scalar identifiers; do not coerce arbitrary objects to strings.
    if isinstance(v,(bool,np.bool_)): return False
    if isinstance(v,(str,np.str_)): return bool(v.strip()) and v.strip().upper() not in {'NA','N/A','NULL','NONE','NAN','<NA>','UNKNOWN'}
    if isinstance(v,(int,np.integer,float,np.floating)): return bool(np.isfinite(v))
    return False

def polynomial(prob):
    prob=np.asarray(prob,float); out=np.ones(prob.shape[:-1]+(1,))
    for i in range(prob.shape[-1]):
        t=prob[...,i,None]; nxt=np.zeros(out.shape[:-1]+(out.shape[-1]+1,)); nxt[...,:-1]+=out*(1-t); nxt[...,1:]+=out*t; out=nxt
    return out

def count_one_factor(prob,rho,q=192):
    prob=probabilities(prob); q=order(q)
    if np.ndim(rho)!=0 or not np.isfinite(rho) or not 0<=rho<1: raise ValueError('invalid correlation')
    if rho==0: return validated_pmf(polynomial(prob),len(prob))
    x,w=rule(q); a=ndtr((ndtri(prob)[None,:]+np.sqrt(rho)*x[:,None])/np.sqrt(1-rho)); return validated_pmf(w@polynomial(a),len(prob))

def pair_joint(a,b,rho,q=192):
    a,b,rho=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float),np.asarray(rho,float)); shape=a.shape; a=a.ravel(); b=b.ravel(); rho=rho.ravel(); out=np.empty_like(a); x,w=rule(q)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(rho).all() and ((a>0)&(a<1)&(b>0)&(b<1)&(rho>=0)&(rho<1)).all()): raise ValueError('invalid pair inputs')
    for i in range(0,len(a),4096):
        sl=slice(i,i+4096); r=rho[sl,None]; z=np.sqrt(r)*x[None,:]; scale=np.sqrt(1-r)
        out[sl]=(ndtr((ndtri(a[sl,None])+z)/scale)*ndtr((ndtri(b[sl,None])+z)/scale))@w
    return out.reshape(shape)

def crash_distribution(prob,unit,motor,tau_c,tau_v,q=192,outcome=None):
    """Return count PMF and optional joint probability of a specified binary outcome vector.
    Unit IDs need only be unique within this crash. Noneligible people have crash effect only.
    """
    prob=probabilities(prob); q=order(q); n=len(prob)
    unit=np.asarray(unit,dtype=object); motor=np.asarray(motor,dtype=object)
    if unit.shape!=(n,) or motor.shape!=(n,): raise ValueError('unit and motor arrays must match one-dimensional probabilities')
    if not all(isinstance(v,(bool,np.bool_)) for v in motor): raise ValueError('motor eligibility must contain explicit Boolean values')
    motor=motor.astype(bool)
    if not all(valid_unit(v) for v in unit[motor]): raise ValueError('valid unit identifier required for every motor-eligible person')
    # Noneligible unit IDs are ignored. Replace to avoid ambiguous equality (e.g. pandas.NA).
    unit=unit.copy(); unit[~motor]=None
    if np.ndim(tau_c)!=0 or np.ndim(tau_v)!=0 or not np.isfinite([tau_c,tau_v]).all() or min(tau_c,tau_v)<0: raise ValueError('invalid scales')
    if outcome is not None:
        outcome=np.asarray(outcome); 
        if outcome.shape!=(n,) or not np.isin(outcome,[0,1]).all(): raise ValueError('binary outcome required')
    x,w=rule(q); groups=[np.flatnonzero(motor&(unit==u)) for u in dict.fromkeys(unit[motor])]+[np.array([i]) for i in np.flatnonzero(~motor)]
    poly=np.ones((q,1)); log_joint=np.zeros(q); logw=np.full(q,-np.inf); np.log(w,out=logw,where=w>0)
    for idx in groups:
        v=tau_v if motor[idx[0]] else 0.; a=ndtri(prob[idx])*np.sqrt(1+tau_c*tau_c+v*v)
        if len(idx)==1 or v==0:
            eta=(a[None,:]+tau_c*x[:,None])/np.sqrt(1+v*v); pr=ndtr(eta); gp=polynomial(pr)
            if outcome is not None: j=log_ndtr(eta*(2*outcome[idx].astype(float)-1)).sum(-1)
        else:
            eta=a[None,None,:]+tau_c*x[:,None,None]+v*x[None,:,None]; pr=ndtr(eta); gp=np.einsum('q,rqk->rk',w,polynomial(pr))
            if outcome is not None: j=logsumexp(log_ndtr(eta*(2*outcome[idx].astype(float)-1)).sum(-1)+logw[None,:],axis=1)
        nxt=np.zeros((q,poly.shape[1]+gp.shape[1]-1))
        for k in range(gp.shape[1]): nxt[:,k:k+poly.shape[1]]+=poly*gp[:,k,None]
        poly=nxt
        if outcome is not None: log_joint+=j
    pmf=validated_pmf(w@poly,n)
    lj=None if outcome is None else float(logsumexp(logw+log_joint))
    return {'distribution':pmf,'any':float(1-pmf[0]),'multiple':float(pmf[2:].sum()),'expected':float(pmf@np.arange(n+1)),'joint_probability':None if lj is None else float(np.exp(lj)),'joint_log_probability':lj}
