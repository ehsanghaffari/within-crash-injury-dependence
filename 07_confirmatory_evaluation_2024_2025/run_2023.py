"""Step 6E: frozen prediction only. No raw year except 2023 may be opened."""
import pathnorm
from pathlib import Path
from types import FunctionType
import argparse, gc, hashlib, json, traceback, re, zipfile
from tempfile import TemporaryDirectory
import evaluation_checks as ec
import numpy as np
import pandas as pd
import torch
import audit_source as audit
import run_pilot as p
import run_step5 as s
import run_step6 as a
import run_step6_final as f6
import classical as cl
from run_recovery import stable_gh
H=Path(__file__).resolve().parent
YEAR=2023

def j(name): return json.loads((H/name).read_text(encoding='utf8'))
# Reuse the exact previously fingerprinted implementation with a private year allowlist.
# Do not modify audit_source.YEARS or other inherited modules' global guards.
_source=FunctionType(audit.source.__code__,dict(audit.source.__globals__,YEARS=(YEAR,)),name='_source_2023')
def source(root,year,table):
    if year!=YEAR or table not in p.CORE: raise ValueError('only the four 2023 PennDOT tables are permitted')
    root=Path(root)
    if (root/f'Statewide_{YEAR}').exists():
        folder=root/f'Statewide_{YEAR}'
        if folder.resolve()!=root.resolve()/folder.name: raise RuntimeError('redirected annual folder refused')
    return _source(root,year,table)
_preprocess=FunctionType(p.preprocess.__code__,dict(p.preprocess.__globals__,source=source),name='_preprocess_2023')
def preprocess(root,year):
    if year!=YEAR: raise ValueError('protected year')
    return _preprocess(root,year)

def read_columns(src,cols):
    x,_=audit.read(src,usecols=lambda k:k.strip().upper() in cols); x.columns=x.columns.str.strip().str.upper()
    if set(x)!=set(cols): raise RuntimeError('missing required columns: '+str(set(cols)-set(x)))
    return x

def raw_semantics(root,verified_ids):
    c=read_columns(source(root,YEAR,'CRASH'),['CRN','CRASH_YEAR','FATAL_COUNT','SUSP_SERIOUS_INJ_COUNT'])
    x=read_columns(source(root,YEAR,'PERSON'),['CRN','INJ_SEVERITY'])
    if not audit.integer(c.CRASH_YEAR).eq(YEAR).fillna(False).all(): raise RuntimeError('wrong annual year')
    c.CRN=audit.key(c.CRN); x.CRN=audit.key(x.CRN)
    raw=p.norm(x.INJ_SEVERITY); counts={str(k):int(v) for k,v in raw.value_counts().items()}
    # 5 is the existing excluded special code; never recode an undocumented new outcome.
    unexpected=set(counts)-{'0','1','2','3','4','5','8','9','<MISSING>'}
    if unexpected: raise RuntimeError('unrecognized injury codes: '+str(sorted(unexpected)))
    y=x.assign(K=raw.eq('1'),A=raw.eq('2')).groupby('CRN')[['K','A']].sum()
    c=c.join(y,on='CRN'); c[['K','A']]=c[['K','A']].fillna(0)
    mismatches={}; eligible=c.CRN.isin(verified_ids)
    for k,col in [('K','FATAL_COUNT'),('A','SUSP_SERIOUS_INJ_COUNT')]:
        n=audit.integer(c[col]); bad=n.isna()|~n.eq(c[k]).fillna(False)
        mismatches[col]={'raw_mismatches':int(bad.sum()),'verified_mismatches':int((bad&eligible).sum())}
        if (bad&eligible).any(): raise RuntimeError(f'{col} disagrees with person outcomes in {int((bad&eligible).sum())} verified crashes; no remapping allowed')
    return {'raw_crashes':len(c),'raw_people':len(x),'injury_code_counts':counts,'raw_KA_people':int(c.K.sum()+c.A.sum()),'raw_KA_crashes':int(((c.K+c.A)>0).sum()),'reconciliation':mismatches,'verified_fatal_serious_counts_reconciled':True}

def roster_check(f,c):
    if not f.year.eq(YEAR).all() or not c.year.eq(YEAR).all(): raise RuntimeError('wrong year in prepared tables')
    z=f.groupby('CRN').agg(n=('target','size'),known=('target','count'),k=('target','sum'),complete=('complete','all'))
    v=c[['CRN','c_people','complete','target']].set_index('CRN').join(z,how='outer',lsuffix='_x',rsuffix='_y')
    if v.n.isna().any() or not v.n.eq(v.c_people).all() or not v.complete_x.eq(v.complete_y).all() or not v.complete_x.eq(v.known.eq(v.n)).all() or not v.target.eq(v.k.gt(0)).all(): raise RuntimeError('roster/target mismatch')
    if not (v.complete_x & v.n.ge(2)).any(): raise RuntimeError('no complete multiperson cohort')
    return v

def geo_metadata(root,ids):
    src=source(root,YEAR,'CRASH'); g=read_columns(src,['CRN','CRASH_YEAR','COUNTY','DISTRICT'])
    if not audit.integer(g.CRASH_YEAR).eq(YEAR).fillna(False).all(): raise RuntimeError('geographic metadata year mismatch')
    g.CRN=audit.key(g.CRN)
    if g.CRN.isna().any() or g.CRN.duplicated().any(): raise RuntimeError('invalid geographic keys')
    g=g[g.CRN.isin(ids)].copy()
    if set(g.CRN)!=set(ids): raise RuntimeError('geographic join incomplete')
    info={}
    for col,allowed in f6.GEO_CODES.items():
        raw=g[col].astype('string').str.strip(); normalized=audit.key(raw)
        missing=raw.isna()|raw.str.upper().isin(['','NA','N/A','NULL','NAN','NONE','<NA>'])
        unknown=~missing&(normalized.isin(['0','99'])|raw.str.upper().isin(['UNKNOWN','UNK'])); valid=normalized.isin(allowed)
        info[col]={'valid':int(valid.sum()),'missing':int(missing.sum()),'unknown_or_unlisted_placeholder':int(unknown.sum()),'invalid':int((~(missing|unknown|valid)).sum()),'valid_groups':int(normalized[valid].nunique())}
        g[col]=normalized.where(valid)
    return g.drop(columns='CRASH_YEAR'),info

def bootstrap_primary(x,draws=2000):
    # One crash per row, identical paired draws for all primary contrasts.
    x=x.sort_values('CRN'); m=x.n.ge(2); g=x[m]; y=x.y.to_numpy(float); ym=g.y.to_numpy(float)
    if not len(g): raise RuntimeError('empty multiperson cohort')
    arrays=np.column_stack([g.IND_jnll-g.D2_jnll,g.IND_rps-g.D2_rps,g.IND-ym,g.D2-ym]); rng=np.random.default_rng(p.SEED); sims=[]
    for _ in range(draws):
        v=arrays[rng.integers(0,len(g),len(g))].mean(0); sims.append([*v,abs(v[2])-abs(v[3])])
    sims=np.array(sims); ci=np.quantile(sims,[.025,.975],axis=0,method='inverted_cdf'); vals=arrays.mean(0); reduction=1-abs(vals[3])/abs(vals[2]) if abs(vals[2])>=.001 else None
    ni=f6.relative_ni(y,x.D2,x.C1,draws=draws,seed=p.SEED,years=np.full(len(x),YEAR)); ni.pop('development_only',None)
    return {'year':YEAR,'role':'secondary_temporal_not_primary_confirmatory','n_all':len(x),'n_multi':len(g),'draws':draws,'seed':p.SEED,'joint_NLL_IND_minus_D2':float(vals[0]),'joint_NLL_CI':ci[:,0].tolist(),'count_RPS_IND_minus_D2':float(vals[1]),'count_RPS_CI':ci[:,1].tolist(),'joint_and_count_criteria_met':bool(ci[0,0]>0 and ci[0,1]>0),'IND_signed_bias':float(vals[2]),'D2_signed_bias':float(vals[3]),'observed_KA_crashes_multi':int(ym.sum()),'IND_expected_KA_crashes_multi':float(g.IND.sum()),'D2_expected_KA_crashes_multi':float(g.D2.sum()),'IND_relative_bias_multi':float(vals[2]/ym.mean()) if ym.mean()>0 else None,'D2_relative_bias_multi':float(vals[3]/ym.mean()) if ym.mean()>0 else None,'IND_bias_CI':ci[:,2].tolist(),'D2_bias_CI':ci[:,3].tolist(),'absolute_bias_reduction_CI':ci[:,4].tolist(),'relative_absolute_bias_reduction':None if reduction is None else float(reduction),'bias_criterion_met':bool(vals[2]>=.001 and reduction is not None and reduction>=.5),'noninferiority_all':ni,'primary_confirmatory_claim_authorized':False}

def joint(z,kind,fit,run,name):
    e=a.checked_eval(z[z.complete],kind,fit,run,name); a.check_ev(e,a.group_bounds(z))
    if not np.isfinite(e[['marginal_mean_error','marginal_person_error']].to_numpy(float)).all() or e.marginal_mean_error.max()>p.QTOL['max_mean_error'] or e.marginal_person_error.max()>p.QTOL['max_person_error']: raise RuntimeError('marginal preservation failed')
    return e

def align(b,evs,c1,cal,direct=None):
    x=b[b.complete].copy(); x['y']=x.k.gt(0).astype(int); x['C3']=p.cal_apply(x.ind,cal)
    for k,e in evs.items():
        a.check_ev(e,b); x=x.merge(e[['CRN','p_any','p_multiple','expected_count','jnll','rps']].rename(columns={'p_any':k,'p_multiple':k+'_multiple','expected_count':k+'_expected','jnll':k+'_jnll','rps':k+'_rps'}),on='CRN',validate='one_to_one')
    x=x.merge(c1,on='CRN',validate='one_to_one')
    if direct is not None:
        a.check_ev(direct,b); x=x.merge(direct[['CRN','p_any','p_multiple','expected_count']].rename(columns={'p_any':'C2','p_multiple':'C2_multiple','expected_count':'C2_expected'}),on='CRN',validate='one_to_one')
    if len(x)!=int(b.complete.sum()): raise RuntimeError('prediction alignment mismatch')
    return x

def marginal_report(z,label):
    out=[]; bins=[]
    for pop,g in [('complete',z[z.complete]),('incomplete_known',z[~z.complete&z.target.notna()])]:
        if not len(g): continue
        y=g.target.to_numpy(float); q=g.p.to_numpy(float); out.append({'model':label,'population':pop,'n':len(g),'logloss':float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),'Brier':float(np.mean((q-y)**2)),'mean_prediction':float(q.mean()),'observed':float(y.mean())})
        for k,b in g.groupby(pd.cut(g.p,[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True),observed=True): bins.append({'model':label,'population':pop,'bin':str(k),'n':len(b),'mean_prediction':float(b.p.mean()),'observed':float(b.target.mean())})
    return out,bins

def aggregate_bins(x,label):
    rows=[]
    for pop,g in [('all',x),('multi',x[x.n>=2])]:
        for model in ['IND','D1','D2','C1','C3']+(['C2'] if 'C2' in x else []):
            for lev,b in g.groupby(pd.cut(g[model],[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True),observed=True):
                rows.append({'feature_set':label,'population':pop,'model':model,'bin':str(lev),'n':len(b),'mean_prediction':float(b[model].mean()),'observed':float(b.y.mean())})
    return rows

def subgroup(x,z,label):
    t=z[['CRN','c_COLLISION_TYPE','c_URBAN_RURAL']].drop_duplicates(); x=x.merge(t,on='CRN',validate='one_to_one'); rows=[]
    groups=[('all','all',x),('population','multi',x[x.n>=2])]
    for k in ['c_COLLISION_TYPE','c_URBAN_RURAL']: groups.extend((k,str(v),g) for v,g in x.groupby(k))
    groups.extend(('size',str(v),g) for v,g in x.groupby(a.size_bin(x.n),observed=True))
    for field,lev,g in groups:
        if not len(g): continue
        for model in ['IND','D1','D2','C1','C3']+(['C2'] if 'C2' in x else []):
            r={'feature_set':label,'stratum':field,'level':lev,'model':model,'n':len(g),'KA_crashes':int(g.y.sum()),'multiple_KA_crashes':int(g.k.ge(2).sum()),**a.prob_metrics(g.y,g[model])}
            r.update(signed_bias_pp=100*float(g[model].mean()-g.y.mean()),relative_bias=float((g[model].mean()-g.y.mean())/g.y.mean()) if g.y.mean()>0 else None)
            if model+'_jnll' in g:r.update(joint_NLL=float(g[model+'_jnll'].mean()),count_RPS=float(g[model+'_rps'].mean()))
            rows.append(r)
    return rows

def eval_all(f,c,geo,models,run):
    p.gh=stable_gh
    allmetrics=[]; marg=[]; mbins=[]; coh=[]; gr=[]; ranks=[]; cond=[]; unit=[]; uc=[]; strata=[]; resid=[]; pairs=[]; ni=[]; abins=[]; comparisons=[]; disagreement=[]; pairchecks=[]
    direct=p.cache(run/'direct_eval.pkl',lambda:s.direct_eval(models['direct'],models['direct_cal'],s.Roster(f,c,models['direct_enc']),models['direct_enc']))
    for name,label in a.SPECS.items():
        mod,cal,fits=models[name]; z=p.cache(run/f'{name}_marginals.pkl',lambda:a.frame(f,p.cal_apply(p.pred(mod,f),cal))); b=a.group_bounds(z)
        mm,bb=marginal_report(z,label); marg+=mm; mbins+=bb
        evs={k:joint(z,k,fit,run,name+'_'+k) for k,fit in fits.items()}
        for k,e in evs.items(): s.add_metrics(name+'_'+k,e,allmetrics)
        if name=='M2':
            cc=c[c.complete]; cm,cb=models['C1']; c1=pd.DataFrame({'CRN':cc.CRN,'C1':p.cal_apply(p.pred(cm,cc),cb)}); dc=None
        else: c1=direct[['CRN','p_c1']].rename(columns={'p_c1':'C1'}); dc=direct; s.add_metrics('direct_count_expanded',direct,allmetrics)
        x=align(b,evs,c1,models['cal']['aggregate'][name],dc)
        abins+=aggregate_bins(x,label); disagreement+=ec.direct_disagreement(x,label)
        for k in ['D1','D2']: comparisons.append(p.comparison(evs['IND'],evs[k],name+' IND vs '+k))
        for pop,g in [('all',x),('multi',x[x.n>=2])]:
            for k in ['C1','C3']: allmetrics.append((label+'_'+k,pop,'any_Brier',float(((g[k]-g.y)**2).mean()),len(g)))
            coh+=f6.coherence_report(g,label,pop); q=f6.relative_ni(g.y,g.D2,g.C1,years=np.full(len(g),YEAR)); q.pop('development_only',None); ni.append({'feature_set':label,'population':pop,'year':YEAR,'secondary_only':True,**q})
        f6.enforce_coherence(coh,run/'coherence_extended.csv')
        if name=='M2':
            p.save_json(run/'secondary_endpoint_results.json',bootstrap_primary(x)); primary=(z,b,evs)
        else: p.save_json(run/'direct_count_comparison.json',s.compare_counts(direct,evs['D2'],'direct_count vs expanded D2'))
        # Local only: per-crash outputs are excluded from review ZIP.
        p.atomic_pickle(run/f'{name}_aligned.pkl',x)
        r,k=f6.geographic(x,geo,label); gr+=r; ranks+=k; strata+=subgroup(x,z,label)
        cond+=p.cache(run/f'{name}_conditional.pkl',lambda:f6.conditional_scores(z,fits,label))
        ur,us,checks=p.cache(run/f'{name}_unit.pkl',lambda:f6.unit_counts(z,fits,label)); unit+=ur; uc+=checks
        for kind,sm in us:
            e=evs[kind].set_index('CRN').expected_count; diff=abs(sm.reindex(e.index)-e)
            if diff.isna().any() or diff.max()>2*p.QTOL['max_mean_error']: raise RuntimeError('unit/crash mean mismatch')
            coh.append({'feature_set':label,'population':'all','model':kind,'test':'unit_crash_mean','internal':True,'violations':0,'maximum':float(diff.max()),'n':len(diff)})
        resid+=p.cache(run/f'{name}_residual.pkl',lambda:a.residual_diagnostics(z,label)); pr,pc=p.cache(run/f'{name}_pair.pkl',lambda:ec.pair_report(z,fits,label)); pairs+=pr; pairchecks+=pc
    for filename,rows in [('geographic_counts',gr),('geographic_rankings',ranks),('stratified_scores',strata),('coherence_extended',coh),('unit_count_scores',unit),('residual_diagnostics',resid),('aggregate_calibration',abins)]: pd.DataFrame(rows).to_csv(run/(filename+'.csv'),index=False)
    for filename,rows in [('relative_noninferiority',ni),('conditional_scores',cond),('unit_quadrature',uc),('joint_pair_outputs',pairs),('joint_comparisons',comparisons),('direct_model_disagreement',disagreement),('pair_quadrature',pairchecks)]: p.save_json(run/(filename+'.json'),rows)
    # Archived classical estimates; calibrated P2 retains the original latent scales.
    enc=models['probit_enc']; pars=models['probit']; bcal=models['cal']; raw1=cl.predict(f,enc,pars['P1']); raw2=cl.predict(f,enc,pars['P2']); rawcb=p.pred(models['matched_CB'],f)
    for name,raw,fit,cal in [('P1',raw1,{},None),('P2',raw2,pars['P2'],None),('P1_cal',raw1,{},bcal['P1_cal']),('P2_cal',raw2,pars['P2'],bcal['P2_cal']),('matched_CB_IND',rawcb,{},bcal['matched_CB_cal']),('matched_CB_D2',rawcb,models['matched_dep']['D2'],bcal['matched_CB_cal'])]:
        z=a.frame(f,np.clip(raw,p.EPS,1-p.EPS) if cal is None else p.cal_apply(raw,cal)); mm,bb=marginal_report(z,name); marg+=mm; mbins+=bb; e=joint(z,'D2' if 'theta' in fit else 'IND',fit,run,name); s.add_metrics(name,e,allmetrics)
    pd.DataFrame(allmetrics,columns=['model','population','metric','value','n']).to_csv(run/'joint_scores.csv',index=False); pd.DataFrame(marg).to_csv(run/'marginal_scores.csv',index=False); pd.DataFrame(mbins).to_csv(run/'marginal_calibration.csv',index=False)
    sel=models['selection']; z,b,evs=primary
    for k in ['D1','D2']: p.atomic_pickle(run/f'original_{k}.pkl',models['M2'][2][k])
    # Reuse frozen selection diagnostics. The inherited JSON uses a 2022 field label; correct that label only.
    a.selection_report(f,c,z,b,evs,sel['encoder'],sel['fit'],sel['weight_cap'],run)
    d=s.json_read(run/'selection_diagnostics.json'); d={k.replace('2022','2023'):v for k,v in d.items()}; p.save_json(run/'selection_diagnostics.json',d); (run/'IPW_LIMITATION.md').write_text('Untrimmed IPW is a diagnostic only because overlap failed in development. Trimmed results are descriptive and not a full-population adjustment. No missing outcomes are imputed.\n',encoding='utf8')
    r,ext=f6.selection_diagnosis(c,sel['encoder'],sel['fit'],sel['weight_cap']); pd.DataFrame(r).to_csv(run/'IPW_overlap.csv',index=False); ext.to_csv(run/'IPW_extreme_predictors.csv',index=False)

def model_preflight(src,step5,old,final):
    protocol=f6.verify_protocol(H); meta=j('expected_step6_metadata.json'); finalmeta=j('expected_final_metadata.json')
    if not pathnorm.same(s.json_read(final/'run_metadata.json'),finalmeta) or s.json_read(final/'STATUS.json')['status']!='EVALUATION_COMPLETE': raise RuntimeError('wrong final development run')
    if protocol!=finalmeta['protocol_sha256']: raise RuntimeError('protocol differs from completed run')
    for k,h in meta['code'].items():
        if p.sha(H/k)!=h: raise RuntimeError('inherited implementation differs: '+k)
    if not pathnorm.same(s.json_read(old/'run_metadata.json'),meta) or s.json_read(old/'STATUS.json')['status']!='DEVELOPMENT_ANALYSES_COMPLETE': raise RuntimeError('wrong Step6ABC run')
    if not pathnorm.same(s.json_read(src/'run_metadata.json'),j('expected_source_metadata.json')): raise RuntimeError('wrong original source run')
    if not pathnorm.same(s.json_read(step5/'run_metadata.json'),j('expected_step5_metadata.json')): raise RuntimeError('wrong Step5 run')
    for k,h in meta['source_hashes'].items():
        if p.sha(src/k)!=h: raise RuntimeError('frozen checkpoint changed: '+k)
    if p.sha(step5/'direct_eval.pkl')!=meta['direct_eval_sha256']: raise RuntimeError('archived direct score changed')
    for k,h in finalmeta['old_evals'].items():
        if p.sha(old/k)!=h: raise RuntimeError('archived evaluation changed: '+k)
    for local,arch in [('selection_model.json','archived_selection_model.json'),('new_calibrations.json','archived_calibrations.json'),('classical_parameters.json','archived_classical_parameters.json'),('probit_encoder.json','archived_probit_encoder.json'),('matched_dependence_parameters.json','archived_matched_dependence.json')]:
        if s.json_read(old/local)!=j(arch): raise RuntimeError('archived statistical object differs: '+local)
    for local,arch in [('direct_calibration.json','expected_direct_calibration.json'),('direct_feature_manifest.json','expected_direct_manifest.json')]:
        if s.json_read(step5/local)!=j(arch): raise RuntimeError('archived direct metadata differs: '+local)
    env=f6.software_environment()
    if env['packages']!=meta['packages']: raise RuntimeError('use original Python package versions; no automatic updates')
    if not env['python'].startswith(meta['python']+' '): raise RuntimeError('use original Python version')
    m={}
    for name in a.SPECS:
        m[name]=(a.load(src/f'{name}_model.pkl'),a.load(src/f'{name}_calibration.pkl')[1],{'IND':{},**{k:a.load(src/f'{name}_{k}.pkl') for k in ['D1','D2']}})
    m['C1']=(a.load(src/'C1_model.pkl'),a.load(src/'C1_calibration.pkl')[1]); m['direct']=a.load(step5/'direct_models.pkl'); m['direct_enc']=a.load(step5/'encoder.pkl'); m['direct_cal']=a.load(step5/'direct_calibration.pkl')
    if list(map(list,m['direct_cal']))!=j('expected_direct_calibration.json'): raise RuntimeError('direct calibration mismatch')
    manifest=j('expected_direct_manifest.json'); enc=m['direct_enc']
    if s.direct_columns(enc)!=manifest['columns'] or {k:enc['levels'][k][:s.DIRECT_LEVEL_CAP] for k in enc['cats']}!=manifest['category_levels']: raise RuntimeError('direct encoder mismatch')
    m.update(cal=j('archived_calibrations.json'),selection=j('archived_selection_model.json'),probit=j('archived_classical_parameters.json'),probit_enc=j('archived_probit_encoder.json'),matched_dep=j('archived_matched_dependence.json'),matched_CB=a.load(old/'matched_CB.pkl'))
    # Extra hashes are fixed locally before opening 2023. They were not exported in the original review ZIP.
    extra={str(path):p.sha(path) for path in [step5/'direct_models.pkl',step5/'encoder.pkl',step5/'direct_calibration.pkl',old/'matched_CB.pkl']}
    return m,{'protocol_sha256':protocol,'source_hashes':meta['source_hashes'],'additional_local_checkpoint_hashes':extra,'environment':env}

def replay_scores(f,c,models,run):
    """Fresh scoring only, in an empty temporary directory. Never load archived evaluation scores as predictions."""
    metrics=[]; marginal=[]; agg=[]; checks=[]
    direct=s.direct_eval(models['direct'],models['direct_cal'],s.Roster(f,c,models['direct_enc']),models['direct_enc']); s.add_metrics('direct_count_expanded',direct,metrics)
    for pop,g in [('all',direct),('multi',direct[direct.n>=2])]: metrics.append(('direct_crash_expanded',pop,'any_Brier',float(((g.p_c1-g.k.gt(0))**2).mean()),len(g)))
    for name,label in a.SPECS.items():
        mod,cal,fits=models[name]; z=a.frame(f,p.cal_apply(p.pred(mod,f),cal)); b=a.group_bounds(z); evs={k:joint(z,k,fit,run,name+'_'+k) for k,fit in fits.items()}
        for k,e in evs.items(): s.add_metrics(name+'_'+k,e,metrics)
        if name=='M2':
            cc=c[c.complete]; cm,cb=models['C1']; c1=pd.DataFrame({'CRN':cc.CRN,'C1':p.cal_apply(p.pred(cm,cc),cb)})
        else: c1=direct[['CRN','p_c1']].rename(columns={'p_c1':'C1'})
        x=align(b,evs,c1,models['cal']['aggregate'][name],None)
        for pop,g in [('all',x),('multi',x[x.n>=2])]:
            for k,n in [('C1','direct_crash'),('C3','C3')]: agg.append({'feature_set':label,'population':pop,'model':n,'n':len(g),**a.prob_metrics(g.y,g[k])})
        q=evs['IND'].merge(b,on='CRN',validate='one_to_one'); err=float(abs(q.p_any-q.ind).max()); checks.append({'model':name,'quantity':'independent any probability identity','difference':err,'passed':err<=1e-8})
        del z,b,evs,x; gc.collect()
    enc=models['probit_enc']; pars=models['probit']; cal=models['cal']; raw1=cl.predict(f,enc,pars['P1']); raw2=cl.predict(f,enc,pars['P2']); rawcb=p.pred(models['matched_CB'],f); mask=f.complete.to_numpy(bool); y=f.target.to_numpy()[mask]
    for name,raw,fit,cb in [('P1',raw1,{},None),('P2',raw2,pars['P2'],None),('P1_cal',raw1,{},cal['P1_cal']),('P2_cal',raw2,pars['P2'],cal['P2_cal']),('matched_CB_IND',rawcb,{},cal['matched_CB_cal']),('matched_CB_D2',rawcb,models['matched_dep']['D2'],cal['matched_CB_cal'])]:
        prob=np.clip(raw,p.EPS,1-p.EPS) if cb is None else p.cal_apply(raw,cb); z=a.frame(f,prob); e=joint(z,'D2' if 'theta' in fit else 'IND',fit,run,name); s.add_metrics(name,e,metrics); q=prob[mask]
        marginal.append({'model':name,'n':len(y),'logloss':float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),'brier':float(np.mean((q-y)**2)),'mean_prediction':float(q.mean()),'observed':float(y.mean()),'raw_probability_clipped':int(((raw<p.EPS)|(raw>1-p.EPS)).sum())}); del z,e
    return pd.DataFrame(metrics,columns=['model','population','metric','value','n']),pd.DataFrame(marginal),pd.DataFrame(agg),direct,checks

def reproduce_2022(src,step5,old,models):
    f,c=a.get_year(src,2022,True)
    # A fresh replay on every launch, even when the subsequent 2023 stages resume.
    with TemporaryDirectory(prefix='penndot_2022_replay_') as tmp:
        scores,marg,agg,direct,checks=replay_scores(f,c,models,Path(tmp))
    refs=pd.read_csv(H/'archived_joint_scores.csv'); checks+=ec.compare_required(scores,refs,['model','population','metric'],['value','n'])
    refs=pd.read_csv(H/'archived_classical_marginal_scores.csv'); checks+=ec.compare_required(marg,refs,['model'],['n','logloss','brier','mean_prediction','observed','raw_probability_clipped'])
    refs=pd.read_csv(H/'archived_aggregate_scores.csv'); checks+=ec.compare_required(agg,refs,['feature_set','population','model'],['n','brier','logloss','mean_probability','observed'])
    prev=a.load(step5/'direct_eval.pkl'); direct=direct.sort_values('CRN').reset_index(drop=True); prev=prev.sort_values('CRN').reset_index(drop=True)
    if not direct[['CRN','n','k']].equals(prev[['CRN','n','k']]): raise RuntimeError('direct model reproduction roster mismatch')
    for k in ['p_any','p_multiple','p_c1','expected_count','rps']:
        err=float(abs(direct[k]-prev[k]).max()); checks.append({'model':'direct','quantity':k,'difference':err,'passed':err<=5e-7})
    err=max(float(np.max(np.abs(np.asarray(x)-np.asarray(y)))) for x,y in zip(direct.distribution,prev.distribution)); checks.append({'model':'direct','quantity':'maximum PMF difference','difference':err,'passed':err<=5e-7})
    if not all(row['passed'] for row in checks): raise RuntimeError('2022 checkpoint reproduction failed: '+json.dumps([r for r in checks if not r['passed']]))
    return checks

def compatibility(src,f,c,stats,freq,diag,run):
    refs=[]; cohorts=[]; ranges=[]; processed=[]; catrows=[]
    for y in range(2016,2023):
        ff,cc,ss,fr,dd=a.load(src/f'prep_{y}.pkl'); refs.append(fr); ranges+=ec.raw_range_checks(fr,y)
        counts=dd.groupby('classification').n.sum(); total=int(counts.sum()); cohorts.append({'year':y,'raw_crashes':ss['raw_crashes'],'verified_crashes':len(cc),'complete_crashes':int(cc.complete.sum()),'verified_retention':len(cc)/ss['raw_crashes'],'complete_retention':int(cc.complete.sum())/len(cc),'raw_classified_people':total,**{k+'_rate':int(counts.get(k,0))/total for k in ['motor','nonmotor','unresolved']}})
        if y==2022:
            cols=p.feature_cols(f,'M2',True,True); processed=ec.numeric_drift(ff,f,cols)
            for col in cols:
                if pd.api.types.is_numeric_dtype(f[col]): continue
                for tag,frame in [('reference',ff),('current',f)]:
                    for code,n in frame[col].value_counts(dropna=False).items(): catrows.append({'table':'prepared_person','field':col,'code':str(code),'n':int(n),'tag':tag})
        del ff,cc; gc.collect()
    counts=diag.groupby('classification').n.sum(); total=int(counts.sum()); cohorts.append({'year':YEAR,'raw_crashes':stats['raw_crashes'],'verified_crashes':len(c),'complete_crashes':int(c.complete.sum()),'verified_retention':len(c)/stats['raw_crashes'],'complete_retention':int(c.complete.sum())/len(c),'raw_classified_people':total,**{k+'_rate':int(counts.get(k,0))/total for k in ['motor','nonmotor','unresolved']}})
    ref=pd.concat(refs,ignore_index=True); drift=ec.raw_drift(ref[ref.year<=2020],freq,'2016–2020 pooled')+ec.raw_drift(ref[ref.year==2022],freq,'2022'); cat=pd.DataFrame(catrows)
    if not cat.empty: drift+=ec.raw_drift(cat[cat.tag=='reference'],cat[cat.tag=='current'],'2022 prepared')
    # Explicit new codes with their frequencies (not just the number of categories).
    keys=['table','field','code']; new=[]
    for label,r0 in [('2016–2020 pooled',ref[ref.year<=2020]),('2022',ref[ref.year==2022])]:
        joined=freq.merge(r0.groupby(keys).n.sum().rename('reference_n').reset_index(),on=keys,how='left'); new.extend(joined[joined.reference_n.isna()].assign(reference=label).drop(columns='reference_n').to_dict('records'))
    pd.DataFrame(drift).to_csv(run/'predictor_drift.csv',index=False); pd.DataFrame(new,columns=['year','table','field','code','n','reference']).to_csv(run/'new_raw_codes.csv',index=False); pd.DataFrame(processed).to_csv(run/'numeric_feature_drift.csv',index=False); pd.DataFrame(ranges+ec.raw_range_checks(freq,YEAR)).to_csv(run/'raw_range_diagnostics.csv',index=False); pd.DataFrame(cohorts).to_csv(run/'cohort_temporal_drift.csv',index=False)
    p.save_json(run/'compatibility_scope.json',{'status':'descriptive_drift_only','note':'Distribution shifts and new codes are not proof of semantic changes. No outcomes used to adjust features; range checks are frozen preprocessing screens, not official code definitions.'})

def data_manifest(root):
    result={}
    for t in p.CORE:
        src=source(root,YEAR,t)
        if src is None: raise FileNotFoundError(f'missing 2023 {t}')
        cols=audit.schema(src); required=set(p.REQ[t]); required|={'COUNTY','DISTRICT','FATAL_COUNT','SUSP_SERIOUS_INJ_COUNT'} if t=='CRASH' else set()
        if not required.issubset(cols): raise RuntimeError(f'2023 {t} required schema missing: {required-set(cols)}')
        result[t]={'path':str(src[0].resolve()),'member':src[1],'sha256':p.sha(src[0]),'schema':cols}
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,default=p.OUTPUT); ap.add_argument('--penndot-root',type=Path,default=audit.ROOT); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--source-run',type=Path); ap.add_argument('--step5-run',type=Path); ap.add_argument('--step6-run',type=Path); ap.add_argument('--final-run',type=Path); args=ap.parse_args()
    if args.threads<1: ap.error('positive threads required')
    # Verify packaged code and amendment before any data access. A fingerprint is not an external registration.
    manifest=j('EXECUTABLE_FINGERPRINT.json')
    for k,h in manifest['files'].items():
        if p.sha(H/k)!=h: raise RuntimeError('executable fingerprint mismatch: '+k)
    torch.set_num_threads(args.threads); p.gh=stable_gh
    src=args.source_run or args.output/'Phase_1_4_Dependence_Pilot'/'44bca156a94191b0'; st5=args.step5_run or args.output/'Phase_5_Relational_Feasibility'/'3d31487c5e4b82a8'; old=args.step6_run or args.output/'Phase_6ABC_Development'/'083407c69c6f009e'
    base=args.output/'Phase_6_Final_Evaluation'; candidates=[d for d in base.iterdir() if d.is_dir() and (d/'run_metadata.json').is_file() and pathnorm.same(s.json_read(d/'run_metadata.json'),j('expected_final_metadata.json'))] if args.final_run is None else [args.final_run]
    if len(candidates)!=1: raise RuntimeError('could not uniquely identify completed Step6 final run; use --final-run')
    models,meta=model_preflight(src,st5,old,candidates[0]); repro=reproduce_2022(src,st5,old,models); gc.collect(); p.log('2022 frozen checkpoint reproduction passed. Opening only 2023.')
    meta.update(version='6E-2023-1.1',years=[YEAR],role='secondary_temporal_only',threads=args.threads,code=manifest['files'],data=data_manifest(args.penndot_root),training=False,primary_confirmatory_years_opened=False,Montana_accessed=False)
    run=args.output/'Phase_6E_PennDOT_2023'/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]; run.mkdir(parents=True,exist_ok=True)
    with s.run_lock(run/'RUNNING.lock'):
        p.STAGE_LOG=run/'stage_timings.jsonl'; p.save_json(run/'run_metadata.json',meta); pd.DataFrame(repro).to_csv(run/'baseline_reproduction.csv',index=False)
        (run/'SCHEDULE_AMENDMENT.md').write_bytes((H/'SCHEDULE_AMENDMENT.md').read_bytes())
        try:
            if (run/'STATUS.json').is_file() and s.json_read(run/'STATUS.json').get('status')=='SECONDARY_EVALUATION_COMPLETE':
                p.log('Already completed: '+str(run)); return
            p.save_json(run/'STATUS.json',{'status':'RUNNING','years':[YEAR],'training':False})
            f,c,stats,freq,diag=p.cache(run/'prep_2023.pkl',lambda:preprocess(args.penndot_root,YEAR)); v=roster_check(f,c)
            raw=p.cache(run/'raw_semantics.pkl',lambda:raw_semantics(args.penndot_root,set(c.CRN))); p.save_json(run/'raw_semantics.json',raw)
            if p.feature_cols(f,'M2',True,True)!=s.COLS: raise RuntimeError('2023 feature schema differs from frozen expanded manifest')
            # Check identity against all existing development years, using only verified cached rows.
            ids=set(c.CRN)
            for y in range(2016,2023):
                f0,c0=a.get_year(src,y,True)
                if ids.intersection(c0.CRN): raise RuntimeError('cross-year CRN collision')
                del f0,c0; gc.collect()
            stats.update(verified_after_special_exclusion=len(c),complete_KA_crashes=int((v.complete_x&v.k.gt(0)).sum()),complete_KA_people=int(v.loc[v.complete_x,'k'].sum()),complete_people=int(v.loc[v.complete_x,'n'].sum()))
            p.save_json(run/'cohort_counts.json',stats); freq.to_csv(run/'code_frequencies_2023.csv',index=False); diag.to_csv(run/'classification_counts_2023.csv',index=False)
            compatibility(src,f,c,stats,freq,diag,run)
            geo,info=geo_metadata(args.penndot_root,ids); p.save_json(run/'geographic_metadata_diagnostics.json',info)
            eval_all(f,c,geo,models,run)
            if data_manifest(args.penndot_root)!=meta['data']: raise RuntimeError('raw inputs changed during evaluation')
            p.save_json(run/'STATUS.json',{'status':'SECONDARY_EVALUATION_COMPLETE','years':[YEAR],'training':False,'primary_confirmatory_years_opened':False,'Montana_accessed':False,'primary_confirmatory_claim_authorized':False}); (run/'ERROR.txt').unlink(missing_ok=True)
        except (Exception,KeyboardInterrupt):
            (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(run/'STATUS.json',{'status':'FAILED_OR_INTERRUPTED','years':[YEAR],'training':False}); raise
        finally: a.review_zip(run)
        p.log('DONE '+str(run/'REVIEW_RESULTS.zip'))
if __name__=='__main__': main()
