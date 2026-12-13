"""Steps 6A–6C only. Read trusted 2016–22 checkpoints; no raw data or protected years."""
import pathnorm
from pathlib import Path
import argparse, gc, hashlib, json, os, platform, traceback, zipfile
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, ndtri, ndtr
from scipy.stats import spearmanr
import shutil
import run_pilot as p
import run_step5 as s
from run_recovery import stable_gh, recover_quadrature
import classical as cl

HERE=Path(__file__).resolve().parent
REF=json.loads((HERE/'reference.json').read_text()); VERSION='6ABC-1.1'; YEARS=tuple(range(2016,2023)); SAMPLE_PER_YEAR=4000; TOL=5e-7
# v1.1 additions (fixed before any v1.1 output is seen; development-only, not confirmatory gates).
NI_REL_MARGIN=0.01   # non-inferiority margin: first model's any-KA Brier may exceed the comparator's by at most 1% of the comparator's Brier
PAIR_GH=96           # Gauss-Hermite nodes for bivariate normal pair probabilities
MIN_CELL=200         # minimum crashes per crash-type cell used in rank summaries
TOP_K=3              # top-k cells compared in rank summaries
# Pickles that v1.0 and v1.1 compute identically (same classical.py, run_pilot.py, run_recovery.py, run_step5.py and inputs).
REUSABLE=('probit_encoder.pkl','P1.pkl','P2.pkl','matched_CB.pkl','matched_D1.pkl','matched_D2.pkl','selection_logit.pkl')
REUSABLE_PREFIX=('eval_',)
REUSE_SAME_CODE=('classical.py','run_pilot.py','run_recovery.py','run_step5.py','audit_source.py','reference.json','step5_reference.json','expected_source_metadata.json')
KEEP=s.KEEP+['p_PERSON_TYPE','p_SEAT_POSITION','v_UNIT_TYPE']
SPECS={'M2':'conservative','M2_expanded':'expanded'}
SIZE_LABELS=['1','2','3–4','5–9','10+']

def load(path):
    if not path.is_file(): raise FileNotFoundError(f'Missing required local checkpoint {path}; no automatic retraining of prior models')
    return s.load(path)
def frame(f,prob):
    z=f[KEEP].copy(); z['p']=np.clip(np.asarray(prob,float),p.EPS,1-p.EPS)
    if not np.isfinite(z.p).all(): raise RuntimeError('nonfinite predictions')
    return z

def get_year(source,y,strict):
    if y not in YEARS: raise ValueError('protected year')
    f,c=s.get_year(source,y,strict)
    z=f.groupby('CRN').agg(n=('target','size'),known=('target','count'),k=('target','sum'),complete=('complete','all'))
    a=c[['CRN','c_people','complete','target']].set_index('CRN').join(z,how='outer',lsuffix='_x',rsuffix='_y');
    if a.n.isna().any() or a.c_people.isna().any() or not a.n.eq(a.c_people).all() or not a.complete_x.eq(a.complete_y).all() or not a.complete_x.eq(a.known.eq(a.n)).all() or not a.target.eq(a.k.gt(0)).all(): raise RuntimeError(f'{y} roster or outcome inconsistency')
    return f,c

def size_bin(n): return pd.cut(n,[0,1,2,4,9,np.inf],labels=SIZE_LABELS)
def group_bounds(z):
    g=z.groupby('CRN',sort=True); b=g.agg(n=('p','size'),known=('target','count'),k=('target','sum'),lower=('p','max'),expected=('p','sum')); b['upper']=b.expected.clip(upper=1); b['ind']=-np.expm1(g.p.apply(lambda a:np.log1p(-a).sum())); b['missing']=b.n-b.known; b['obs_lower']=b.k.gt(0).astype(int); b['obs_upper']=(b.k+b.missing).gt(0).astype(int); b['complete']=b.missing.eq(0); return b.reset_index()

def check_ev(ev,b,complete=True):
    x=b[b.complete] if complete else b; a=ev.merge(x,on='CRN',suffixes=('','_ref'),validate='one_to_one');
    if len(a)!=len(ev) or len(a)!=len(x) or not a.n.eq(a.n_ref).all() or not a.k.eq(a.k_ref).all(): raise RuntimeError('evaluation roster mismatch')
    if not np.isfinite(a[['p_any','p_multiple','expected_count','rps']].to_numpy(float)).all() or ('jnll' in a and not np.isfinite(a.jnll).all()): raise RuntimeError('nonfinite cached scores')
    if 'p_c1' in a and (not np.isfinite(a.p_c1).all() or not a.p_c1.between(0,1).all()): raise RuntimeError('invalid direct C1 probability')
    for r in a.itertuples():
        dist=np.asarray(r.distribution,float)
        if len(dist)!=r.n+1 or not np.isfinite(dist).all() or (dist<-1e-10).any() or abs(dist.sum()-1)>1e-8 or abs(1-dist[0]-r.p_any)>1e-8 or abs(dist[2:].sum()-r.p_multiple)>1e-8 or abs(dist@np.arange(r.n+1)-r.expected_count)>1e-8: raise RuntimeError('invalid count distribution in cached evaluation')
    return a

def reproduce(ev,name,refs,strict):
    rows=[]; s.add_metrics(name,ev,rows); got={(pop,m):v for _,pop,m,v,_ in rows}; got.update({(pop,'joint_nll'):v for (_,pop,m,v,_) in rows if m=='joint_NLL'})
    checks=[]
    for r in refs:
        if r['model']!=name: continue
        k=(r['population'],r['metric']); actual=got.get(k)
        if actual is None: continue
        diff=abs(actual-r['value']); checks.append({'model':name,'population':k[0],'metric':k[1],'expected':r['value'],'observed':actual,'absolute_difference':diff,'passed':diff<=TOL})
    if strict and (not checks or not all(c['passed'] for c in checks)): raise RuntimeError(f'baseline reproduction failed: {name} {checks}')
    return checks

def checked_eval(z,kind,fit,run,name):
    b=p.build_patterns(z)
    if kind=='IND': return p.cache(run/f'eval_{name}.pkl',lambda:p.evaluate(b,kind,{},'cpu'))
    ev,checks=p.cache(run/f'eval_{name}.pkl',lambda:recover_quadrature(b,kind,fit,'cpu',name)); p.save_json(run/f'{name}_quadrature.json',checks)
    if ev is None or not checks[-1]['passed']: raise RuntimeError(f'{name}: numerical convergence failed')
    return ev

def sample_training(source,strict,run,per_year):
    frames=[]; manifest=[]; ids=set()
    for year in YEARS[:5]:
        f,c=get_year(source,year,strict); allids=set(c.CRN); assert not ids&allids; ids.update(allids)
        eligible=np.sort(c.loc[c.complete,'CRN'].astype(str).to_numpy()); rng=np.random.default_rng(p.SEED+year); sel=rng.choice(eligible,min(per_year,len(eligible)),replace=False); a=f[f.CRN.isin(sel)].copy(); frames.append(a); manifest.append({'year':year,'eligible':len(eligible),'sample_crashes':len(sel),'sample_people':len(a),'sample_KA':int(a.target.sum()),'sample_id_sha256':hashlib.sha256('\n'.join(sorted(sel)).encode()).hexdigest()}); del f,c; gc.collect()
    p.save_json(run/'classical_sample.json',manifest); return pd.concat(frames,ignore_index=True).sort_values(['CRN','UNIT_NUM','PERSON_NUM']).reset_index(drop=True),ids

def train_new(source,run,threads,strict,per_year):
    f,ids=sample_training(source,strict,run,per_year); cols=p.feature_cols(f,'M2'); enc=p.cache(run/'probit_encoder.pkl',lambda:cl.encoder(f,cols)); p.save_json(run/'probit_encoder.json',enc)
    x=cl.design(f,enc); p1=p.cache(run/'P1.pkl',lambda:cl.linear_fit(x,f.target,'probit')); p2=p.cache(run/'P2.pkl',lambda:cl.fit_nested(f,x,p1)); p.save_json(run/'classical_parameters.json',{'P1':p1,'P2':p2}); del x
    cb=p.cache(run/'matched_CB.pkl',lambda:p.fit_cat(f,'M2',threads)); del f; gc.collect()
    f,c=get_year(source,2021,strict); assert not ids&set(c.CRN); ids.update(c.CRN); calids=p.split_cal(c); s.verify_split(source/'split_2021.csv',c,calids,required=True); m=f.complete&f.CRN.isin(calids)
    b1=s.checked_calibrate(cl.predict(f.loc[m],enc,p1),f.loc[m,'target']); b2=s.checked_calibrate(cl.predict(f.loc[m],enc,p2),f.loc[m,'target']); cbcal=s.checked_calibrate(p.pred(cb,f.loc[m]),f.loc[m,'target']); cb21=frame(f,p.cal_apply(p.pred(cb,f),cbcal)); b=p.build_patterns(cb21[cb21.complete&~cb21.CRN.isin(calids)]); d1=p.cache(run/'matched_D1.pkl',lambda:p.fit_dep(b,'D1','cpu')); d2=p.cache(run/'matched_D2.pkl',lambda:p.fit_dep(b,'D2','cpu',d1['theta'])); del b,cb21
    aggs={}
    for name in SPECS:
        mod=load(source/f'{name}_model.pkl'); cal=load(source/f'{name}_calibration.pkl')[1]; z=frame(f.loc[m],p.cal_apply(p.pred(mod,f.loc[m]),cal)); b=group_bounds(z); aggs[name]=s.checked_calibrate(b.ind,b.k.gt(0)).tolist(); del z,b,mod
    # Selection model uses only crash/context covariates, no injury labels or completeness-derived inputs.
    ccols=p.feature_cols(c,'C1'); ccal=c[c.CRN.isin(calids)]; se=cl.encoder(ccal,ccols); sx=cl.design(ccal,se); sel=p.cache(run/'selection_logit.pkl',lambda:cl.linear_fit(sx,ccal.complete,'logit')); pr=expit(sx@np.asarray(sel['beta'])); w=1/np.maximum(pr,1e-12); cap=float(np.quantile(w[ccal.complete.to_numpy(bool)],.99)); del sx
    params={'P1_cal':b1.tolist(),'P2_cal':b2.tolist(),'matched_CB_cal':cbcal.tolist(),'aggregate':aggs,'selection_trim_2021_p99':cap}; p.save_json(run/'new_calibrations.json',params); p.save_json(run/'selection_model.json',{'encoder':se,'fit':sel,'weight_cap':cap,'training_n':len(ccal),'training_complete':int(ccal.complete.sum())}); p.save_json(run/'matched_dependence_parameters.json',{'D1':d1,'D2':d2}); del f,c,ccal; gc.collect()
    return enc,p1,p2,cb,cbcal,d2,b1,b2,aggs,se,sel,cap,ids

def prob_metrics(y,a):
    y=np.asarray(y,float); a=np.asarray(a,float); q=np.clip(a,p.EPS,1-p.EPS)
    return {'brier':float(np.mean((a-y)**2)),'logloss':float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),'mean_probability':float(a.mean()),'observed':float(y.mean()),'expected_crashes':float(a.sum()),'observed_crashes':int(y.sum()),'bias_count':float(a.sum()-y.sum())}

def agg_reports(b,evs,cal,directs,name):
    z=b[b.complete].copy(); z['C3']=p.cal_apply(z.ind,cal)
    for model,ev in evs.items():
        a=check_ev(ev,b); assert np.max(abs(a.expected_count-a.expected))<p.QTOL['max_mean_error']; z=z.merge(ev[['CRN','p_any','p_multiple','expected_count']].rename(columns={'p_any':model,'p_multiple':model+'_multiple','expected_count':model+'_expected'}),on='CRN',validate='one_to_one')
    for model,ev in directs.items(): z=z.merge(ev,on='CRN',validate='one_to_one')
    rows=[]; coh=[]; pairs=[]; bins=[]
    groups=[('all',z),('multi',z[z.n>=2])]+[(f'size_{k}',g) for k,g in z.groupby(size_bin(z.n),observed=True)]
    methods=['ind','D1','D2','C3']+[col for a in directs.values() for col in a if col!='CRN' and not col.endswith(('_expected','_multiple'))]
    for pop,g in groups:
        if not len(g): continue
        y=g.k.gt(0); n=len(g)
        for method in ['lower','upper']+methods:
            a=g[method]; m=prob_metrics(y,a); rows.append({'feature_set':name,'population':pop,'model':method,'n':n,**m,'bound_only':method in ['lower','upper'],'expected_KA_persons_fixed':float(g.expected.sum()),'observed_KA_persons':int(g.k.sum())})
            if method not in ['lower','upper']:
                viol=np.maximum.reduce([g.lower-a,a-g.upper,np.zeros(n)]); coh.append({'feature_set':name,'population':pop,'model':method,'n':n,'bound_violations':int((viol>1e-6).sum()),'max_violation':float(viol.max()),'mean_violation':float(viol.mean())})
                if pop in ['all','multi']:
                    for label,h in g.assign(bin=pd.cut(a,[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001])).groupby('bin',observed=True): bins.append({'feature_set':name,'population':pop,'model':method,'bin':str(label),'n':len(h),'mean_prediction':float(h[method].mean()),'observed':float(h.k.gt(0).mean())})
        direct_cols=[d for d in ['direct_crash','direct_count'] if d in g]
        plist=[('C3','ind'),('C3','D2')]+([('direct_crash','direct_count')] if {'direct_crash','direct_count'}.issubset(g) else [])+[(m,d) for d in direct_cols for m in ['D2','D1','ind']]
        for a,bm in plist:
            pairs.append(pair_compare(g,y,a,bm,name,pop))
        # C3 is a scalar recalibration, not a joint model. Compare against retained independent count distribution.
        for a,bm in [('C3','ind')]+([('direct_crash','direct_count')] if {'direct_crash','direct_count'}.issubset(g) else []):
            d=abs(g[a]-g[bm]); coh.append({'feature_set':name,'population':pop,'model':a+' vs '+bm+' count-implied any','n':n,'bound_violations':None,'mean_abs_inconsistency':float(d.mean()),'max_abs_inconsistency':float(d.max()),'fraction_inconsistent_gt_1e_6':float((d>1e-6).mean())})
        if 'direct_count_expected' in g:
            d=g.direct_count_expected-g.expected; coh.append({'feature_set':name,'population':pop,'model':'direct_count mean vs sum of person marginals','n':n,'mean_abs_inconsistency':float(abs(d).mean()),'max_abs_inconsistency':float(abs(d).max()),'fraction_inconsistent_gt_1e_6':float((abs(d)>1e-6).mean())})
        # Logically impossible combinations: no single joint distribution can have P(N>=2) > P(N>=1).
        for label,multi,anyc in [('direct_count P(N>=2) vs direct_crash P(any)','direct_count_multiple','direct_crash')]+[(f'{k} internal P(N>=2) vs P(any)',f'{k}_multiple',k) for k in ['IND','D1','D2']]:
            if {multi,anyc}.issubset(g):
                d=g[multi]-g[anyc]; coh.append({'feature_set':name,'population':pop,'model':'impossible pair: '+label,'n':n,'impossible_count':int((d>1e-6).sum()),'impossible_fraction':float((d>1e-6).mean()),'max_excess':float(max(0.,d.max()))})
    return rows,coh,pairs,bins,z

def pair_compare(g,y,a,bm,name,pop):
    """Paired crash-level comparison of any-KA predictions. Non-inferiority is descriptive on development data."""
    yy=y.to_numpy(float); fa=g[a].to_numpy(float); fb=g[bm].to_numpy(float); delta=fa-fb; diff=(fa-yy)**2-(fb-yy)**2
    qa=np.clip(fa,p.EPS,1-p.EPS); qb=np.clip(fb,p.EPS,1-p.EPS); ll=(-yy*np.log(qa)-(1-yy)*np.log1p(-qa))-(-yy*np.log(qb)-(1-yy)*np.log1p(-qb))
    ci=p.bootstrap(diff); margin=NI_REL_MARGIN*float(np.mean((fb-yy)**2))
    return {'feature_set':name,'population':pop,'first':a,'second':bm,'n':len(g),'signed_probability_difference':float(delta.mean()),'mean_abs_difference':float(abs(delta).mean()),'p95_abs_difference':float(np.quantile(abs(delta),.95)),'fraction_abs_difference_gt_0_01':float((abs(delta)>.01).mean()),'Brier_first_minus_second':float(diff.mean()),'CI':ci,'logloss_first_minus_second':float(ll.mean()),'logloss_CI':p.bootstrap(ll),'NI_relative_margin':NI_REL_MARGIN,'NI_absolute_margin':margin,'NI_upper_CI_below_margin':bool(ci[1]<margin),'superiority_upper_CI_below_zero':bool(ci[1]<0),'note':'development data; descriptive only'}

def screening_report(zagg,people,name):
    """Crash-type cells (collision type, urban/rural). County/district are not in the cached features, so this is a
    proxy for screening by crash type, not geographic network screening."""
    attrs=people.groupby('CRN',sort=False).agg(collision=('c_COLLISION_TYPE','first'),urban_rural=('c_URBAN_RURAL','first')).reset_index()
    a=zagg.merge(attrs,on='CRN',validate='one_to_one'); a['collision_x_urban_rural']=a.collision.astype(str)+'|'+a.urban_rural.astype(str); a['observed']=a.k.gt(0).astype(float)
    methods=[m for m in ['ind','D1','D2','C3','direct_crash','direct_count'] if m in a]; cells=[]; ranks=[]
    for pop,g0 in [('all',a),('multi',a[a.n>=2])]:
        for grouping in ['collision','urban_rural','collision_x_urban_rural']:
            t=g0.groupby(grouping).agg(n=('observed','size'),observed=('observed','sum'),**{m:(m,'sum') for m in methods}).reset_index()
            for r in t.itertuples(index=False):
                row={'feature_set':name,'population':pop,'grouping':grouping,'cell':str(getattr(r,grouping)),'n':int(r.n),'observed_KA_crashes':float(r.observed),'observed_rate':float(r.observed/r.n)}
                for m in methods: row[f'{m}_expected']=float(getattr(r,m)); row[f'{m}_rate']=float(getattr(r,m)/r.n); row[f'{m}_relative_bias']=float((getattr(r,m)-r.observed)/max(r.observed,1e-12))
                cells.append(row)
            big=t[t.n>=MIN_CELL].copy()
            if len(big)<3: continue
            big['obs_rate']=big.observed/big.n; topo=set(big.nlargest(TOP_K,'obs_rate')[grouping].astype(str))
            for m in methods:
                rate=big[m]/big.n; rho=spearmanr(rate,big.obs_rate).statistic; topm=set(big.assign(r=rate).nlargest(TOP_K,'r')[grouping].astype(str)); rho_ind=spearmanr(rate,big['ind']/big.n).statistic
                ranks.append({'feature_set':name,'population':pop,'grouping':grouping,'model':m,'cells_used':len(big),'min_cell':MIN_CELL,'spearman_rate_vs_observed':float(rho),'spearman_rate_vs_independence':float(rho_ind),f'top{TOP_K}_overlap_with_observed':len(topm&topo),'total_relative_bias':float((big[m].sum()-big.observed.sum())/max(big.observed.sum(),1e-12)),'max_abs_cell_relative_bias':float(abs((big[m]-big.observed)/big.observed.clip(lower=1e-12)).max())})
    return cells,ranks

def bvn_both(za,zb,rho,q=PAIR_GH):
    """P(Z_a<=za, Z_b<=zb) for standard bivariate normal with 0<=rho<1, via the one-factor representation."""
    x,w=np.polynomial.hermite.hermgauss(q); u=x*np.sqrt(2); w=w/np.sqrt(np.pi); za=np.asarray(za,float); zb=np.asarray(zb,float); rho=np.broadcast_to(np.asarray(rho,float),za.shape); out=np.empty(len(za))
    for i in range(0,len(za),50000):  # chunked to bound memory on statewide pair counts
        r=np.clip(rho[i:i+50000],0,1-1e-12)[:,None]; sr=np.sqrt(r); t=np.sqrt(1-r)
        out[i:i+50000]=(ndtr((za[i:i+50000,None]-sr*u[None,:])/t)*ndtr((zb[i:i+50000,None]-sr*u[None,:])/t)*w[None,:]).sum(1)
    return out

def latent_scales(fit,kind):
    if kind=='IND': return 0.,0.
    th=np.asarray(fit['theta'],float); tc=p.SCALE_MAX*expit(th[0]); tv=p.SCALE_MAX*expit(th[1]) if kind=='D2' else 0.
    return float(tc),float(tv)

def crash_boot(num,den,seed=p.SEED):
    """Crash-cluster bootstrap of a ratio of per-crash sums."""
    num=np.asarray(num,float); den=np.asarray(den,float); rng=np.random.default_rng(seed); n=len(num); vals=[]
    for _ in range(p.BOOT):
        i=rng.integers(0,n,n); d=den[i].sum(); vals.append(num[i].sum()/d if d>0 else np.nan)
    return [float(np.nanquantile(vals,.025)),float(np.nanquantile(vals,.975))]

def pair_joint_report(people,fits,name):
    """Outputs only a joint model provides: probabilities that two specific people are both KA and conditional
    probabilities such as P(passenger KA | driver KA in the same vehicle), checked against observed 2022 pairs."""
    x=people[people.complete].copy(); x=x[x.groupby('CRN').CRN.transform('size')>=2].reset_index(drop=True); x['i']=np.arange(len(x)); x['role']=x.p_PERSON_TYPE.astype(str)
    cols=['CRN','UNIT_NUM','motor','p','target','role','c_units','i']; a=x[cols].merge(x[cols],on='CRN',suffixes=('_a','_b')); a=a[a.i_a<a.i_b].reset_index(drop=True)
    ma=a.motor_a.to_numpy(bool); mb=a.motor_b.to_numpy(bool); same=ma&mb&(a.UNIT_NUM_a.to_numpy(str)==a.UNIT_NUM_b.to_numpy(str)); cross=ma&mb&~same
    da=a.role_a.eq('1').to_numpy(); db=a.role_b.eq('1').to_numpy(); pa=a.role_a.eq('2').to_numpy(); pb=a.role_b.eq('2').to_numpy()
    types={'same_motor':same,'cross_motor':cross,'same_driver_passenger':same&((da&pb)|(pa&db)),'two_unit_cross_drivers':cross&da&db&a.c_units_a.eq(2).to_numpy()}
    za=ndtri(np.clip(a.p_a.to_numpy(float),p.EPS,1-p.EPS)); zb=ndtri(np.clip(a.p_b.to_numpy(float),p.EPS,1-p.EPS)); ya=a.target_a.to_numpy(float); yb=a.target_b.to_numpy(float); both=ya*yb
    joint={}
    for kind,fit in fits.items():
        tc,tv=latent_scales(fit,kind); sa=1+tc**2+tv**2*ma; sb=1+tc**2+tv**2*mb; rho=(tc**2+tv**2*same)/np.sqrt(sa*sb); joint[kind]=bvn_both(za,zb,rho) if kind!='IND' else a.p_a.to_numpy(float)*a.p_b.to_numpy(float)
    rows=[]; crn=a.CRN.to_numpy(str)
    for label,mask in types.items():
        if not mask.any(): continue
        codes,crash=np.unique(crn[mask],return_inverse=True); csum=lambda v:np.bincount(crash,weights=np.asarray(v,float)[mask],minlength=len(codes))
        # Directed conditional for driver -> passenger; symmetric otherwise.
        if label=='same_driver_passenger':
            cond=np.where(da,ya,yb); condp=np.where(da,a.p_a,a.p_b)
        else:
            cond=None
        obs_both=csum(both)
        for kind,pj in joint.items():
            pr=csum(pj); brier_pair=csum((pj-both)**2)
            if cond is not None: den_o=csum(cond); den_p=csum(condp); target='P(passenger KA | driver KA, same vehicle)'
            else: den_o=csum(ya+yb)/2; den_p=csum(a.p_a.to_numpy()+a.p_b.to_numpy())/2; target='P(other person KA | one person KA), symmetric'
            obs_c=obs_both.sum()/max(den_o.sum(),1e-12); pred_c=pr.sum()/max(den_p.sum(),1e-12)
            row={'feature_set':name,'pair_type':label,'model':kind,'n_pairs':int(mask.sum()),'n_crashes':len(codes),'observed_both_KA_pairs':float(obs_both.sum()),'predicted_both_KA_pairs':float(pr.sum()),'both_KA_relative_bias':float((pr.sum()-obs_both.sum())/max(obs_both.sum(),1e-12)),'pair_both_KA_Brier':float(brier_pair.sum()/mask.sum()),'conditional_target':target,'observed_conditional':float(obs_c),'predicted_conditional':float(pred_c),'observed_conditional_CI':crash_boot(obs_both,den_o) if obs_both.sum()>=30 else [None,None]}
            if kind!='IND':
                ind_b=csum((joint['IND']-both)**2); row['pair_Brier_gain_vs_IND']=float((ind_b.sum()-brier_pair.sum())/mask.sum()); row['pair_Brier_gain_CI']=crash_boot(ind_b-brier_pair,np.bincount(crash,minlength=len(codes)).astype(float))
            rows.append(row)
    return rows

def fit_timings(run):
    path=run/'stage_timings.jsonl'
    if not path.exists(): return
    rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines() if l.strip()]
    keep=[dict(r,source='this_run') for r in rows if r['stage'].startswith(('P1','P2','matched_','selection_','probit_'))]
    prev=run/'reused_stage_timings.jsonl'
    if prev.exists(): keep+=[dict(json.loads(l),source='reused_from_previous_run') for l in prev.read_text(encoding='utf8').splitlines() if l.strip()]
    pd.DataFrame(keep).to_csv(run/'fit_timings.csv',index=False)

def reuse_previous(prev,run,meta):
    """Copy fits and evaluations from a completed or partial earlier Step 6 run whose inputs and fitting code are
    identical, so nothing already computed is refitted. Only files absent from the new run are copied."""
    prev=prev.resolve(); pm=s.json_read(prev/'run_metadata.json')
    for k in ['years','source_hashes','direct_eval_sha256','sample_per_year']:
        if pm.get(k)!=meta[k]: raise RuntimeError(f'--reuse-run refused: {k} differs from the previous run')
    for k in REUSE_SAME_CODE:
        if pm['code'].get(k)!=meta['code'].get(k): raise RuntimeError(f'--reuse-run refused: {k} changed since the previous run')
    names=[n for n in REUSABLE if (prev/n).exists()]+sorted(f.name for f in prev.iterdir() if f.name.startswith(REUSABLE_PREFIX) and f.suffix=='.pkl')
    copied=[]
    for n in names:
        if (run/n).exists(): continue
        tmp=run/(n+'.copying'); shutil.copy2(prev/n,tmp); os.replace(tmp,run/n); copied.append({'file':n,'sha256':p.sha(run/n)})
    for n in [f.name for f in prev.iterdir() if f.name.endswith('_quadrature.json')]:
        if not (run/n).exists(): shutil.copy2(prev/n,run/n)
    st=prev/'stage_timings.jsonl'
    if st.exists():
        rows=[l for l in st.read_text(encoding='utf8').splitlines() if l.strip() and json.loads(l)['status']=='DONE' and json.loads(l)['stage'] in names]
        if rows: (run/'reused_stage_timings.jsonl').write_text('\n'.join(rows)+'\n',encoding='utf8')
    p.save_json(run/'reuse_manifest.json',{'previous_run':str(prev),'previous_version':pm.get('version'),'packages_previous':pm.get('packages'),'packages_now':meta['packages'],'packages_identical':pm.get('packages')==meta['packages'],'copied':copied})
    p.log(f'Reused {len(copied)} checkpoint(s) from {prev}')

def selection_report(f,c,z,b,evs,sel_enc,sel_fit,cap,run):
    c=c.copy(); c['propensity']=np.concatenate([expit(cl.design(c.iloc[i:i+20000],sel_enc)@np.asarray(sel_fit['beta'])) for i in range(0,len(c),20000)]); w=c[['CRN','propensity']]; rows=[]
    for pop,g in [('complete',b[b.complete]),('incomplete',b[~b.complete]),('verified_all',b)]:
        if not len(g): continue
        rows.append({'population':pop,'crashes':len(g),'people':int(g.n.sum()),'known_people':int(g.known.sum()),'missing_people':int(g.missing.sum()),'known_KA':int(g.k.sum()),'known_person_KA_rate':float(g.k.sum()/max(1,g.known.sum())),'KA_count_lower':int(g.k.sum()),'KA_count_upper':int((g.k+g.missing).sum()),'any_KA_lower':float(g.obs_lower.mean()),'any_KA_upper':float(g.obs_upper.mean()),'multiple_KA_lower':float(g.k.ge(2).mean()),'multiple_KA_upper':float((g.k+g.missing).ge(2).mean()),'all_unknown_crashes':int(g.known.eq(0).sum())})
    pd.DataFrame(rows).to_csv(run/'roster_bounds.csv',index=False)
    cov=[]
    for k in p.feature_cols(c,'C1'):
        if pd.api.types.is_numeric_dtype(c[k]):
            for comp,g in c.groupby('complete'): cov.append({'field':k,'level':'numeric','complete':bool(comp),'n':len(g),'mean':float(g[k].mean()),'missing_fraction':float(g[k].isna().mean())})
        else:
            for (comp,lev),n in c.groupby(['complete',k]).size().items(): cov.append({'field':k,'level':str(lev),'complete':bool(comp),'n':int(n),'fraction':float(n/(c.complete.eq(comp).sum()))})
    pd.DataFrame(cov).to_csv(run/'roster_covariates.csv',index=False)
    a=evs['IND'].merge(evs['D2'],on='CRN',suffixes=('_i','_d'),validate='one_to_one').merge(w,on='CRN',validate='one_to_one'); results=[]; rng=np.random.default_rng(p.SEED)
    for pop,g in [('all',a),('multi',a[a.n_i>=2])]:
        if not len(g): continue
        prob=g.propensity.to_numpy(); weight=1/np.maximum(prob,1e-12); y=g.k_i.gt(0).to_numpy();
        for label,ww in [('unweighted',np.ones(len(g))),('IPW',weight),('IPW_trimmed_2021_p99',np.minimum(weight,cap))]:
            for metric,base,new in [('joint_nll',g.jnll_i,g.jnll_d),('count_RPS',g.rps_i,g.rps_d),('any_Brier',(g.p_any_i-y)**2,(g.p_any_d-y)**2)]:
                base=np.asarray(base); new=np.asarray(new); delta=base-new; vals=[]
                for _ in range(p.BOOT):
                    idx=rng.integers(0,len(g),len(g)); vals.append(np.average(delta[idx],weights=ww[idx]))
                results.append({'population':pop,'weighting':label,'metric':metric,'n':len(g),'effective_n':float(ww.sum()**2/(ww@ww)),'min_propensity':float(prob.min()),'max_weight':float(ww.max()),'mean_weight':float(ww.mean()),'base':float(np.average(base,weights=ww)),'D2':float(np.average(new,weights=ww)),'improvement':float(np.average(delta,weights=ww)),'CI_conditional_on_fitted_weights':np.quantile(vals,[.025,.975]).tolist()})
    p.save_json(run/'IPW_sensitivity.json',results); p.save_json(run/'selection_diagnostics.json',{'2022_complete_rate':float(c.complete.mean()),'mean_predicted_complete':float(c.propensity.mean()),'brier':float(((c.propensity-c.complete)**2).mean()),'propensity_quantiles':np.quantile(c.propensity,[0,.01,.05,.5,.95,.99,1]).tolist(),'trim_cap':cap,'assumption':'conditional exchangeability and positivity; bootstrap conditions on fitted 2021 weights'})
    # Known-person likelihood integrates missing labels out by removing their factors.
    inc=z[~z.complete&z.target.notna()].copy()
    if len(inc):
        obs={kind:checked_eval(inc,kind,load(run/f'original_{kind}.pkl') if kind!='IND' else {},run,'incomplete_observed_'+kind) for kind in ['IND','D1','D2']}
        out=[]
        for kind,e in obs.items():
            q=obs['IND'].merge(e,on='CRN',suffixes=('_i','_m'),validate='one_to_one')
            for label,g in [('all_observed',q),('two_plus_observed',q[q.n_i>=2])]:
                if len(g): out.append({'model':kind,'population':label,'n_crashes':len(g),'n_observed_people':int(g.n_i.sum()),'joint_NLL':float(g.jnll_m.mean()),'gain_vs_IND':float((g.jnll_i-g.jnll_m).mean()),'CI':p.bootstrap(g.jnll_i-g.jnll_m)})
        p.save_json(run/'observed_person_likelihood.json',out)
    # All-verified model P(any KA), including unlabeled people. Zero labels encode the event N=0 only, not imputation.
    full=z.copy(); full['target']=0.; ev=checked_eval(full,'D2',load(run/'original_D2.pkl'),run,'verified_zero_event_D2'); q=b.merge(ev[['CRN','p_any','expected_count']],on='CRN',validate='one_to_one'); rows=[]
    for label,g in [('all_verified',q),('incomplete',q[~q.complete]),('complete',q[q.complete])]:
        if len(g): rows.append({'population':label,'n':len(g),'observed_any_lower':float(g.obs_lower.mean()),'observed_any_upper':float(g.obs_upper.mean()),'IND_mean_any':float(g.ind.mean()),'D2_mean_any':float(g.p_any.mean()),'expected_people':float(g.expected.sum()),'observed_people_lower':int(g.k.sum()),'observed_people_upper':int((g.k+g.missing).sum())})
    pd.DataFrame(rows).to_csv(run/'verified_prevalence_bounds.csv',index=False)

def residual_diagnostics(z,name):
    rows=[]
    for crn,g in z[z.complete].groupby('CRN',sort=False):
        n=len(g)
        if n<2: continue
        a=(g.target.to_numpy()-g.p.to_numpy())/np.sqrt(g.p.to_numpy()*(1-g.p.to_numpy())); i,j=np.triu_indices(n,1); units=g.UNIT_NUM.to_numpy(); m=g.motor.to_numpy(bool); role=g.p_PERSON_TYPE.to_numpy(str); seat=g.p_SEAT_POSITION.to_numpy(str); same=m[i]&m[j]&(units[i]==units[j]); cross=m[i]&m[j]&(units[i]!=units[j]); driver=role=='1'; passenger=role=='2'; masks={'all':np.ones(len(i),bool),'same_motor':same,'cross_motor':cross,'same_driver_passenger':same&((driver[i]&passenger[j])|(passenger[i]&driver[j])),'same_passenger_passenger':same&passenger[i]&passenger[j]}
        masks['same_seat_1_vs_other']=same&((seat[i]=='1')^(seat[j]=='1'))
        if g.c_units.iloc[0]==2 and len(set(units[m]))==2:
            dr=cross&driver[i]&driver[j]; masks['two_units_cross_drivers']=dr; masks['two_units_drivers_collision_'+str(g.c_COLLISION_TYPE.iloc[0])]=dr
            vt=g.v_VEH_TYPE.to_numpy(str); masks['two_units_drivers_same_vehicle_type']=dr&(vt[i]==vt[j]); masks['two_units_drivers_different_vehicle_type']=dr&(vt[i]!=vt[j])
        for label,mask in masks.items():
            k=int(mask.sum())
            if k:
                aa=a[i[mask]]; bb=a[j[mask]]; rows.append((str(crn),label,k,float((aa*bb).sum()),float((aa+bb).sum()/2),float((aa*aa+bb*bb).sum()/2)))
    r=pd.DataFrame(rows,columns=['CRN','pair_type','pairs','product_sum','mean_sum','square_sum']); out=[]
    for label,g in r.groupby('pair_type'):
        for w in ['pair','crash']:
            den=g.pairs.sum() if w=='pair' else len(g); scale=1 if w=='pair' else g.pairs; prod=(g.product_sum/scale).sum()/den; mu=(g.mean_sum/scale).sum()/den; sq=(g.square_sum/scale).sum()/den; var=sq-mu**2; corr=(prod-mu**2)/var if var>1e-12 else None; ci=p.residual_ci(g,w) if len(g)>=30 and corr is not None else [None,None]; out.append({'feature_set':name,'pair_type':label,'weighting':w,'n_crashes':len(g),'n_pairs':int(g.pairs.sum()),'correlation':float(corr) if corr is not None else None,'CI_low':ci[0],'CI_high':ci[1],'sparse_group':len(g)<30})
    return out

def run_all(source,step5,run,threads,strict=True,per_year=SAMPLE_PER_YEAR):
    enc,p1,p2,cb,cbcal,md2,b1,b2,aggs,se,sel,cap,ids=train_new(source,run,threads,strict,per_year)
    f,c=get_year(source,2022,strict); assert not ids&set(c.CRN); allrows=[]; coherence=[]; comparisons=[]; bins=[]; repro=[]; diag=[]; summary=[]; ev_primary={}; z_primary=None; bounds_primary=None; full_metrics=[]; pair_scores=[]; screen_cells=[]; screen_ranks=[]; joint_pairs=[]
    direct=load(step5/'direct_eval.pkl'); direct_checks=reproduce(direct,'direct_count',REF['step5_metrics'],strict); c1rows=[]
    for pop,g in [('all',direct),('multi',direct[direct.n>=2])]:
        a=float(((g.p_c1-g.k.gt(0))**2).mean()); ref=next(r['value'] for r in REF['step5_metrics'] if r['model']=='direct_C1' and r['population']==pop and r['metric']=='any_Brier'); c1rows.append({'model':'direct_C1','population':pop,'metric':'any_Brier','expected':ref,'observed':a,'absolute_difference':abs(a-ref),'passed':abs(a-ref)<=TOL})
    if strict and not all(r['passed'] for r in c1rows): raise RuntimeError('direct C1 did not reproduce')
    repro+=direct_checks+c1rows
    s.add_metrics('direct_count_expanded',direct,full_metrics)
    for pop,g in [('all',direct),('multi',direct[direct.n>=2])]:
        full_metrics.append(('direct_crash_expanded',pop,'any_Brier',float(((g.p_c1-g.k.gt(0))**2).mean()),len(g)))
    for name,label in SPECS.items():
        mod=load(source/f'{name}_model.pkl'); cal=load(source/f'{name}_calibration.pkl')[1]; z=frame(f,p.cal_apply(p.pred(mod,f),cal)); b=group_bounds(z); evs={}; fits={}
        for kind in ['IND','D1','D2']:
            fit=load(source/f'{name}_{kind}.pkl') if kind!='IND' else {}; fits[kind]=fit; ev=checked_eval(z[z.complete],kind,fit,run,name+'_'+kind); check_ev(ev,b); evs[kind]=ev; repro+=reproduce(ev,name+'_'+kind,REF['pilot_metrics'],strict); s.add_metrics(name+'_'+kind,ev,full_metrics)
            if kind!='IND':
                if (ev.p_any.to_numpy()-evs['IND'].p_any.to_numpy()>1e-6).any(): raise RuntimeError('positive-dependence bound failed')
                pair_scores.append(p.comparison(evs['IND'],ev,name+' IND vs '+kind))
        # All direct count/crash comparators use expanded features; conservative original C1 is separate.
        check_ev(direct,b)
        if name=='M2':
            cm=load(source/'C1_model.pkl'); cc=load(source/'C1_calibration.pkl')[1]; ccframe=c[c.complete].copy(); dmap={'direct':pd.DataFrame({'CRN':ccframe.CRN,'direct_crash':p.cal_apply(p.pred(cm,ccframe),cc)})}; z_primary=z; bounds_primary=b; ev_primary=evs
            for kind in ['D1','D2']: p.atomic_pickle(run/f'original_{kind}.pkl',load(source/f'M2_{kind}.pkl'))
        else: dmap={'direct':direct[['CRN','p_c1','p_any','p_multiple','expected_count']].rename(columns={'p_c1':'direct_crash','p_any':'direct_count','p_multiple':'direct_count_multiple','expected_count':'direct_count_expected'})}
        a,h,j,k,zagg=agg_reports(b,evs,aggs[name],dmap,label); allrows+=a; coherence+=h; comparisons+=j; bins+=k
        sc,sr=screening_report(zagg,z,label); screen_cells+=sc; screen_ranks+=sr; del zagg
        joint_pairs+=pair_joint_report(z,fits,label)
        diag+=residual_diagnostics(z,label)
        for kind,ev in evs.items():
            for size,g in ev.groupby(size_bin(ev.n),observed=True):
                for metric,v in [('joint_nll',g.jnll),('count_RPS',g.rps),('any_Brier',(g.p_any-g.k.gt(0))**2),('multiple_Brier',(g.p_multiple-g.k.ge(2))**2)]: summary.append({'feature_set':label,'model':kind,'roster_size':str(size),'n':len(g),'metric':metric,'value':float(v.mean())})
        del mod,evs,b,z; gc.collect()
    pd.DataFrame(repro).to_csv(run/'baseline_reproduction.csv',index=False); pd.DataFrame(allrows).to_csv(run/'aggregation_metrics.csv',index=False); pd.DataFrame(coherence).to_csv(run/'coherence_checks.csv',index=False); p.save_json(run/'aggregate_comparisons.json',comparisons); pd.DataFrame(bins).to_csv(run/'aggregate_calibration.csv',index=False); pd.DataFrame(diag).to_csv(run/'residual_diagnostics.csv',index=False); pd.DataFrame(summary).to_csv(run/'crash_size_scores.csv',index=False)
    pd.DataFrame(screen_cells).to_csv(run/'crash_type_cells.csv',index=False); pd.DataFrame(screen_ranks).to_csv(run/'crash_type_rank_summary.csv',index=False); p.save_json(run/'joint_pair_outputs.json',joint_pairs); pd.DataFrame(joint_pairs).to_csv(run/'joint_pair_outputs.csv',index=False)
    ni=[r for r in comparisons if r['first'] in ('D2','D1','ind') and r['second'] in ('direct_crash','direct_count')]; p.save_json(run/'noninferiority_vs_direct.json',ni)
    # Classical raw fits and calibrated sensitivity. The latter retain the fitted P2 scales, not an end-to-end re-fit.
    classical_evs={}; marginal=[]
    raw1=cl.predict(f,enc,p1); raw2=cl.predict(f,enc,p2); cbraw=p.pred(cb,f)
    for name,raw,fit,cal in [('P1',raw1,{},None),('P2',raw2,p2,None),('P1_cal',raw1,{},b1),('P2_cal',raw2,p2,b2),('matched_CB_IND',cbraw,{},cbcal),('matched_CB_D2',cbraw,md2,cbcal)]:
        prob=np.clip(raw,p.EPS,1-p.EPS) if cal is None else p.cal_apply(raw,cal); z=frame(f,prob); k='D2' if 'theta' in fit else 'IND'; ev=checked_eval(z[z.complete],k,fit,run,name); classical_evs[name]=ev; s.add_metrics(name,ev,full_metrics); mask=f.complete.to_numpy(bool); y=f.target.to_numpy()[mask]; q=prob[mask]; marginal.append({'model':name,'n':int(mask.sum()),'logloss':float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),'brier':float(np.mean((q-y)**2)),'mean_prediction':float(q.mean()),'observed':float(y.mean()),'raw_probability_clipped':int(((raw<p.EPS)|(raw>1-p.EPS)).sum())}); del z
    for a,b in [('P1','P2'),('P1_cal','P2_cal'),('P2','matched_CB_D2'),('P2_cal','matched_CB_D2'),('matched_CB_IND','matched_CB_D2')]: pair_scores.append(p.comparison(classical_evs[a],classical_evs[b],a+' vs '+b))
    pd.DataFrame(marginal).to_csv(run/'classical_marginal_scores.csv',index=False); pd.DataFrame(full_metrics,columns=['model','population','metric','value','n']).to_csv(run/'joint_scores.csv',index=False); p.save_json(run/'joint_comparisons.json',pair_scores)
    del classical_evs; gc.collect()
    selection_report(f,c,z_primary,bounds_primary,ev_primary,se,sel,cap,run)
    # Separate count score comparison and pair bootstrap for expanded D2 versus direct count.
    exp_ev,_=load(run/'eval_M2_expanded_D2.pkl'); p.save_json(run/'direct_count_comparison.json',s.compare_counts(direct,exp_ev,'direct_count vs expanded D2'))
    fit_timings(run)
    decision={'status':'DEVELOPMENT_ANALYSES_COMPLETE','protected_years_accessed':False,'Montana_accessed':False,'neural_training':False,'confirmatory_validation_started':False,'notes':'2022 exploratory only; no automatic opening of protected data; inspect classical benchmark, selection sensitivity, bounds, residual diagnostics before final freeze.'}; p.save_json(run/'STATUS.json',decision); (run/'SUMMARY.md').write_text('# Steps 6A–6C completed\n\n'+json.dumps(decision,indent=2)+'\n',encoding='utf8'); return decision

def review_zip(run):
    tmp=run/'REVIEW_RESULTS.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run.iterdir()):
            if f.is_file() and f.suffix in ['.csv','.json','.jsonl','.md','.txt']: z.write(f,f.name)
    os.replace(tmp,run/'REVIEW_RESULTS.zip')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source-run',type=Path,default=p.OUTPUT/'Phase_1_4_Dependence_Pilot'/'44bca156a94191b0'); ap.add_argument('--step5-run',type=Path); ap.add_argument('--output',type=Path,default=p.OUTPUT); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--batch-elements',type=int,default=p.BATCH_ELEMENTS); ap.add_argument('--reuse-run',type=Path,help='earlier Step 6 run folder (for example the v1.0 run) whose fits and evaluations should be copied instead of recomputed'); args=ap.parse_args()
    if args.threads<1 or args.batch_elements<1: ap.error('positive threads and batch-elements required')
    source=args.source_run.resolve(); step5=(args.step5_run or args.output/'Phase_5_Relational_Feasibility'/hashlib.sha256(json.dumps(REF['step5_metadata'],sort_keys=True).encode()).hexdigest()[:16]).resolve();
    if not pathnorm.same(s.json_read(source/'run_metadata.json'),REF['source_metadata']): raise RuntimeError('source metadata mismatch')
    if not pathnorm.same(s.json_read(step5/'run_metadata.json'),REF['step5_metadata']): raise RuntimeError('Step 5 run does not match uploaded reports')
    if s.json_read(step5/'GO_NO_GO.json')['decision']!='NEURAL_FEASIBILITY_NOT_ESTABLISHED_REVIEW_STATISTICAL_PAPER': raise RuntimeError('wrong Step 5 run')
    names=[f'prep_{y}.pkl' for y in YEARS]+['split_2021.csv','C1_model.pkl','C1_calibration.pkl']+[f'{n}_{k}.pkl' for n in SPECS for k in ['model','calibration','D1','D2']]; hashes={}
    for name in names:
        digest=p.sha(source/name); hashes[name]=digest
        if digest!=REF['source_hashes'].get(name): raise RuntimeError(f'checkpoint mismatch {name}')
    # All input checkpoint hashes were previously recorded, except direct_eval.pkl; its aggregates are reproduced against uploaded metrics.
    direct_hash=p.sha(step5/'direct_eval.pkl'); p.BATCH_ELEMENTS=args.batch_elements; torch.set_num_threads(args.threads); p.gh=stable_gh
    meta={'version':VERSION,'years':list(YEARS),'source':str(source),'step5':str(step5),'source_hashes':hashes,'direct_eval_sha256':direct_hash,'code':{k:p.sha(HERE/k) for k in ['run_step6.py','classical.py','run_pilot.py','run_recovery.py','run_step5.py','audit_source.py','reference.json','STEP6_PROTOCOL.md','step5_reference.json','expected_source_metadata.json']},'v1_1_settings':{'NI_REL_MARGIN':NI_REL_MARGIN,'PAIR_GH':PAIR_GH,'MIN_CELL':MIN_CELL,'TOP_K':TOP_K},'threads':args.threads,'batch_elements':args.batch_elements,'sample_per_year':SAMPLE_PER_YEAR,'packages':{k:version(k) for k in ['numpy','pandas','scipy','catboost','torch','psutil']},'python':platform.python_version(),'platform':platform.platform(),'raw_data_access':False}
    run=args.output/'Phase_6ABC_Development'/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]; run.mkdir(parents=True,exist_ok=True)
    with s.run_lock(run/'RUNNING.lock'):
        mp=run/'run_metadata.json'
        if mp.exists() and s.json_read(mp)!=meta: raise RuntimeError('resume fingerprint mismatch')
        p.save_json(mp,meta); (run/'STEP6_PROTOCOL.md').write_bytes((HERE/'STEP6_PROTOCOL.md').read_bytes()); p.STAGE_LOG=run/'stage_timings.jsonl'; p.log('RUN '+str(run))
        if args.reuse_run: reuse_previous(args.reuse_run,run,meta)
        try:
            run_all(source,step5,run,args.threads); (run/'ERROR.txt').unlink(missing_ok=True)
        except (Exception,KeyboardInterrupt) as e:
            (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(run/'STATUS.json',{'status':'FAILED_OR_INTERRUPTED','error':str(e),'confirmatory_validation_started':False}); raise
        finally: review_zip(run); p.STAGE_LOG=None
        p.log('DONE '+str(run/'REVIEW_RESULTS.zip'))
if __name__=='__main__': main()
