"""Classical probit comparison: fixed complete-crash sample; joint likelihood, not a plug-in copula fit."""
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr, log_ndtr, expit
from scipy.optimize import minimize
from collections import defaultdict
import run_pilot as p
from run_recovery import stable_gh

RIDGE=1e-4
LEVEL_CAP=32
FIT_LADDER=(24,40,64,96,128,160,192)

def encoder(f,cols):
    spec=[]; names=['intercept']
    for k in cols:
        if pd.api.types.is_numeric_dtype(f[k]):
            a=f[k].to_numpy(float); a=a[np.isfinite(a)]; mu=float(a.mean()) if len(a) else 0.; sd=float(a.std()) if len(a) else 1.; sd=sd if sd>=1e-6 else 1.
            spec.append((k,'num',mu,sd)); names.extend([k,k+'__missing'])
        else:
            levels=sorted(f[k].astype(str).value_counts().items(),key=lambda t:(-t[1],t[0])); levels=[str(t[0]) for t in levels[:LEVEL_CAP]]
            spec.append((k,'cat',levels)); names.extend([k+'='+v for v in levels[1:]]+[k+'=<OTHER>'])
    return {'spec':spec,'columns':names}

def design(f,enc):
    x=np.empty((len(f),len(enc['columns'])),np.float64); x[:,0]=1.; j=1
    for k,kind,*params in enc['spec']:
        if kind=='num':
            mu,sd=params; a=f[k].to_numpy(float); ok=np.isfinite(a); x[:,j]=np.where(ok,(a-mu)/sd,0.); x[:,j+1]=~ok; j+=2
        else:
            lev=params[0]; a=f[k].astype(str).to_numpy();
            for v in lev[1:]: x[:,j]=(a==v); j+=1
            x[:,j]=~np.isin(a,lev); j+=1
    assert j==x.shape[1] and np.isfinite(x).all()
    return x

def linear_fit(x,y,link):
    y=np.asarray(y,float); assert len(np.unique(y))==2 and np.isin(y,[0,1]).all(); sign=2*y-1
    def fun(beta):
        eta=x@beta
        if link=='probit':
            z=sign*eta; lp=log_ndtr(z); loss=-lp; g=-sign*np.exp(-.5*z*z-.5*np.log(2*np.pi)-lp)
        else:
            loss=np.logaddexp(0,eta)-y*eta; g=expit(eta)-y
        b=beta.copy(); b[0]=0
        return float(loss.mean()+RIDGE*(b@b)/2), x.T@g/len(y)+RIDGE*b
    init=np.zeros(x.shape[1]); res=minimize(fun,init,jac=True,method='L-BFGS-B',options={'maxiter':800,'ftol':1e-12,'gtol':2e-7,'maxls':40})
    if not res.success or np.max(abs(res.jac))>2e-5: raise RuntimeError(f'{link} optimizer failed: {res.message}; gradient {max(abs(res.jac))}')
    return {'beta':res.x.tolist(),'objective':float(res.fun),'max_gradient':float(max(abs(res.jac))),'iterations':int(res.nit),'link':link}

def pack(f,x):
    # Sort within each crash and form confirmed motor groups; other persons are singletons.
    patterns=defaultdict(list); ids=f.CRN.to_numpy(str); units=f.UNIT_NUM.to_numpy(str); motor=f.motor.to_numpy(bool); y=f.target.to_numpy(float)
    if not np.isin(y,[0,1]).all(): raise ValueError('classical sample must be complete')
    cuts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        groups=defaultdict(list); other=[]
        for i in range(a,b):
            if motor[i]: groups[units[i]].append(i)
            else: other.append((-1,[i]))
        gs=sorted(other+[(len(g),g) for g in groups.values()],key=lambda z:z[0]); shape=tuple(k for k,_ in gs); patterns[shape].append([i for _,g in gs for i in g])
    return [(shape,np.array(ind,dtype=np.int64)) for shape,ind in patterns.items()],torch.from_numpy(x),torch.from_numpy(y)

def nested_objective(packed,q):
    groups,x,y=packed; nodes,lw=stable_gh(q,'cpu'); n=len(y); d=x.shape[1]
    # Compute all fixed effects once; differentiate batch likelihood in eta and scales,
    # then use the exact chain rule X' grad_eta. This avoids replicating X per quadrature node.
    def fun(par):
        eta=(x@torch.as_tensor(par[:d])).detach(); eta.requires_grad_(); raw=torch.tensor(par[d:],dtype=torch.float64,requires_grad=True)
        val=0.; ge=torch.zeros_like(eta); gr=torch.zeros_like(raw)
        for shape,indices in groups:
            step=max(1,min(256,p.BATCH_ELEMENTS//max(1,q*q*max(abs(k) for k in shape))))
            for start in range(0,len(indices),step):
                idx=torch.from_numpy(indices[start:start+step]); ee=eta.detach()[idx].requires_grad_(); yy=y[idx]; tc,tv=p.SCALE_MAX*torch.sigmoid(raw); base=tc*nodes[None,:]; ll=torch.zeros((len(idx),q),dtype=torch.float64); off=0
                for k in shape:
                    m=abs(k); z=ee[:,off:off+m]; outcome=yy[:,off:off+m]; v=tv if k>0 else tv*0
                    if m==1:
                        z=(z[:,None,:]+base[:,:,None])/torch.sqrt(1+v*v)
                        ll=ll+torch.where(outcome[:,None,:]>0,torch.special.log_ndtr(z),torch.special.log_ndtr(-z)).sum(-1)
                    else:
                        z=z[:,None,None,:]+base[:,:,None,None]+v*nodes[None,None,:,None]
                        term=torch.where(outcome[:,None,None,:]>0,torch.special.log_ndtr(z),torch.special.log_ndtr(-z)).sum(-1)
                        ll=ll+torch.logsumexp(term+lw[None,None,:],dim=2)
                    off+=m
                loss=-torch.logsumexp(ll+lw[None,:],dim=1).sum()/n
                a,b=torch.autograd.grad(loss,(ee,raw)); ge.index_add_(0,idx.flatten(),a.flatten()); gr+=b; val+=float(loss.detach())
        beta=np.asarray(par[:d]).copy(); beta[0]=0; val+=RIDGE*(beta@beta)/2; grad=np.r_[(x.T@ge).numpy()+RIDGE*beta,gr.numpy()]
        if not np.isfinite(val) or not np.isfinite(grad).all(): raise RuntimeError('classical nested nonfinite objective')
        return val,grad
    return fun

def fit_nested(f,x,p1):
    packed=pack(f,x); d=x.shape[1]; bounds=[(None,None)]*d+[(-9.,7.)]*2; theta=np.r_[np.asarray(p1['beta'])*1.15,-1.5,-1.5]; history=[]
    def gradmax(v,g):
        return float(max(np.max(abs(g[:d])),p.projected_grad(v[d:],g[d:],bounds[d:])))
    for q,ref in zip(FIT_LADDER[:-1],FIT_LADDER[1:]):
        fn=nested_objective(packed,q); calls=0
        def logged(a):
            nonlocal calls
            v,g=fn(a); calls+=1
            if calls==1 or calls%10==0: p.log(f'P2 q={q} call={calls} objective={v:.8f} RSS={p.rss_mb()} MiB')
            return v,g
        res=minimize(logged,theta,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':650,'ftol':1e-12,'gtol':2e-7,'maxls':40}); theta=res.x
        v,g=nested_objective(packed,ref)(theta); check={'q_fit':q,'q_reference':ref,'objective':float(res.fun),'reference_objective':float(v),'objective_difference':float(abs(v-res.fun)),'fit_projected_gradient':gradmax(theta,res.jac),'reference_projected_gradient':gradmax(theta,g),'optimizer_success':bool(res.success),'iterations':int(res.nit),'message':str(res.message)}
        check['passed']=bool(res.success and check['fit_projected_gradient']<=2e-5 and check['reference_projected_gradient']<=2e-5 and check['objective_difference']<=2e-4); history.append(check); p.log(str(check))
        if check['passed']:
            return {'beta':theta[:d].tolist(),'theta':theta[d:].tolist(),'kind':'D2','history':history,'scale_crash':float(p.SCALE_MAX*expit(theta[-2])),'scale_vehicle':float(p.SCALE_MAX*expit(theta[-1])),'scale_at_bound':[bool(min(abs(t+9),abs(t-7))<1e-4) for t in theta[-2:]],'n_crashes':len(f.CRN.unique())}
    raise RuntimeError('classical nested fit did not converge: '+str(history))

def predict(f,enc,fit):
    # Chunk dense design; marginalize over the fitted conditional random intercepts.
    beta=np.asarray(fit['beta']); raw=[]
    for start in range(0,len(f),20000):
        z=f.iloc[start:start+20000]; eta=design(z,enc)@beta
        if 'theta' in fit:
            tc,tv=p.SCALE_MAX*expit(fit['theta']); eta/=np.sqrt(1+tc*tc+tv*tv*z.motor.to_numpy(bool))
        raw.append(ndtr(eta))
    return np.concatenate(raw)
