"""Evaluation-only extension of completed Step 6ABC v1.1; PennDOT 2022 only."""
import pathnorm
from pathlib import Path
import argparse, hashlib, json, time, traceback, platform, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr,kendalltau
import torch
import run_step6 as a
import run_pilot as p
import run_step5 as s
import classical as cl
from audit_source import source,read,key,integer,ROOT
from run_recovery import stable_gh,recover_quadrature
from dependence_layer import pair_joint, count_one_factor
H=Path(__file__).resolve().parent
META=json.loads((H/'expected_step6_metadata.json').read_text())
NI_MARGIN=.01; LADDER=(128,192,256,320,384)

def verify_protocol(directory=H):
    manifest=json.loads((directory/'PROTOCOL_FINGERPRINT.json').read_text(encoding='utf8'))
    actual=p.sha(directory/'CONFIRMATORY_PROTOCOL.md')
    if actual!=manifest['protocol_sha256']: raise RuntimeError('confirmatory protocol fingerprint mismatch')
    return actual

def software_environment():
    return {'python':sys.version,'platform':platform.platform(), 'packages':{k:version(k) for k in ['numpy','pandas','scipy','catboost','torch','psutil']}}

def relative_ni(y,first,ref,draws=2000,seed=61723,years=None):
    y,first,ref=map(lambda x:np.asarray(x,float),(y,first,ref))
    if y.ndim!=1 or not len(y) or not (y.shape==first.shape==ref.shape) or not np.isin(y,[0,1]).all() or not np.isfinite([first,ref]).all() or not ((first>=0)&(first<=1)&(ref>=0)&(ref<=1)).all(): raise ValueError('invalid paired inputs')
    if isinstance(draws,(bool,np.bool_)) or not isinstance(draws,(int,np.integer)) or draws<1: raise ValueError('positive integer draws required')
    if years is None: groups=[np.arange(len(y))]; strata={'single_population':len(y)}
    else:
        years=np.asarray(years)
        if years.shape!=y.shape or pd.isna(years).any(): raise ValueError('invalid year strata')
        groups=[np.flatnonzero(years==v) for v in np.unique(years)]; strata={str(v):int((years==v).sum()) for v in np.unique(years)}
    A=(first-y)**2; B=(ref-y)**2; rng=np.random.default_rng(seed); vals=np.full(draws,np.nan)
    for j in range(draws):
        i=np.concatenate([g[rng.integers(0,len(g),len(g))] for g in groups]); den=B[i].mean()
        if den>0: vals[j]=(A[i].mean()-den)/den
    undefined=~np.isfinite(vals)
    # Undefined draws cannot provide directional evidence. Use worst-case tails separately.
    lo=np.quantile(np.where(undefined,-np.inf,vals),.05,method='inverted_cdf')
    hi=np.quantile(np.where(undefined,np.inf,vals),.95,method='inverted_cdf')
    point=(A.mean()-B.mean())/B.mean() if B.mean()>0 else np.nan
    finite=lambda x:float(x) if np.isfinite(x) else None
    ni=bool(np.isfinite(point) and np.isfinite(hi) and hi<NI_MARGIN)
    inferior=bool(np.isfinite(point) and np.isfinite(lo) and lo>NI_MARGIN)
    status='undefined_reference_score' if not np.isfinite(point) else 'noninferior' if ni else 'inferior_beyond_margin' if inferior else 'inconclusive'
    return {'n':len(y),'Brier_D2':float(A.mean()),'Brier_reference':float(B.mean()),'absolute_difference':float(A.mean()-B.mean()),'relative_difference':finite(point),'lower_one_sided_95':finite(lo),'upper_one_sided_95':finite(hi),'margin':NI_MARGIN,'noninferiority_established':ni,'inferiority_beyond_margin_established':inferior,'status':status,'undefined_bootstrap_draws':int(undefined.sum()),'draws':int(draws),'seed':seed,'strata':strata,'development_only':True}

# PennDOT Crash Data Dictionary 05.2023, COUNTY and DISTRICT code lists, pp. 13–14.
GEO_SOURCE='https://gis.penndot.gov/gishub/crashZip/Crash%20Data%20Dictionary%2005.2023.pdf'
GEO_CODES={'COUNTY':set(map(str,range(1,68))),'DISTRICT':set(map(str,[1,2,3,4,5,6,8,9,10,11,12]))}

def geo_metadata(root,ids):
    src=source(root,2022,'CRASH')
    if src is None: raise FileNotFoundError('2022 CRASH table missing')
    cols={'CRN','CRASH_YEAR','COUNTY','DISTRICT'}; g,_=read(src,usecols=lambda k:k.strip().upper() in cols); g.columns=g.columns.str.strip().str.upper()
    if set(g)!=cols or not integer(g.CRASH_YEAR).eq(2022).fillna(False).all(): raise RuntimeError('geographic metadata year/schema mismatch')
    g.CRN=key(g.CRN)
    if g.CRN.isna().any() or g.CRN.duplicated().any(): raise RuntimeError('invalid geographic metadata keys')
    g=g[g.CRN.isin(ids)].copy()
    if set(g.CRN)!=set(ids): raise RuntimeError('geographic metadata incomplete')
    diagnostics={}
    for col,allowed in GEO_CODES.items():
        raw=g[col].astype('string').str.strip(); normalized=key(raw)
        missing=raw.isna()|raw.str.upper().isin(['','NA','N/A','NULL','NAN','NONE','<NA>'])
        # Zero and 99 are unlisted placeholders, not officially documented unknown codes.
        unknown=(~missing)&(normalized.isin(['0','99'])|raw.str.upper().isin(['UNKNOWN','UNK']))
        valid=normalized.isin(allowed); invalid=~(missing|unknown|valid)
        diagnostics[col]={'valid':int(valid.sum()),'missing':int(missing.sum()),'unknown_or_unlisted_placeholder':int(unknown.sum()),'invalid':int(invalid.sum()),'valid_groups':int(normalized[valid].nunique()),'excluded_code_counts':{str(k):int(v) for k,v in raw[~valid].fillna('<MISSING>').value_counts().items()}}
        g[col]=normalized.where(valid)
    return g.drop(columns='CRASH_YEAR'),{'file_sha256':p.sha(src[0]),'member':src[1],'rows':len(g),'code_source':GEO_SOURCE,'diagnostics':diagnostics,'missing_county':int(g.COUNTY.isna().sum()),'missing_district':int(g.DISTRICT.isna().sum())}

def geographic(z,geo,label):
    x=z.merge(geo,on='CRN',validate='one_to_one'); rows=[]; ranks=[]
    if len(x)!=len(z): raise RuntimeError('geography join lost crashes')
    methods=[m for m in ['IND','D1','D2','C3','C1','C2'] if m in x]
    for pop,sub in [('all',x),('multi',x[x.n>=2])]:
        for field in ['COUNTY','DISTRICT']:
            q=sub.dropna(subset=[field]).groupby(field).agg(n=('y','size'),observed=('y','sum'),**{m:(m,'sum') for m in methods}).reset_index()
            for m in methods:
                q[m+'_bias']=q[m]-q.observed; q[m+'_relative_bias']=q[m+'_bias']/q.observed.replace(0,np.nan); q[m+'_rank']=q[m].rank(ascending=False,method='average')
            q['observed_rank']=q.observed.rank(ascending=False,method='average'); q['feature_set']=label; q['population']=pop; q['grouping']=field; q=q.rename(columns={field:'code'}); rows.extend(q.to_dict('records'))
            for m in methods:
                def corr(u,v,fn): return float(fn(u,v).statistic) if len(u)>=2 and u.nunique()>1 and v.nunique()>1 else None
                r={'feature_set':label,'population':pop,'grouping':field,'model':m,'groups':len(q),'missing_crashes':int(sub[field].isna().sum()),'spearman_observed':corr(q[m],q.observed,spearmanr),'kendall_observed':corr(q[m],q.observed,kendalltau),'spearman_IND':corr(q[m],q.IND,spearmanr),'kendall_IND':corr(q[m],q.IND,kendalltau),'max_rank_shift_from_IND':float(abs(q[m+'_rank']-q.IND_rank).max()) if len(q) else None}
                for k in [5,10,20]:
                    if len(q)<k: continue
                    def top(col): return set(q.sort_values([col,'code'],ascending=[False,True]).head(k).code)
                    r[f'top{k}_overlap_observed']=len(top(m)&top('observed')); r[f'top{k}_overlap_IND']=len(top(m)&top('IND'))
                ranks.append(r)
    return rows,ranks

def conditional_scores(z,fits,label):
    x=z[z.complete].copy(); role=x.p_PERSON_TYPE.astype(str)
    # Count all recorded drivers before restricting to confirmed motor occupants.
    d=x[role.eq('1')]; ambiguous=d.duplicated(['CRN','UNIT_NUM'],keep=False)
    n_ambiguous=int(d.loc[ambiguous,['CRN','UNIT_NUM']].drop_duplicates().shape[0]); d=d[~ambiguous & d.motor]; t=x[role.eq('2')&x.motor]
    u=d.merge(t,on=['CRN','UNIT_NUM'],suffixes=('_d','_p'),validate='one_to_many'); u=u[u.target_d.eq(1)].copy(); rows=[]
    if not len(u):
        return [{'feature_set':label,'model':kind,'pairs_given_observed_KA_driver':0,'crashes':0,'ambiguous_driver_rows_excluded':int(ambiguous.sum()),'ambiguous_units_excluded':n_ambiguous,'status':'no_eligible_pairs','observed':None,'predicted':None,'Brier':None,'logloss':None,'Brier_gain_vs_IND':None,'paired_crash_CI':None,'quadrature':[]} for kind in fits]
    y=u.target_p.to_numpy(float); pd_=u.p_d.to_numpy(float); pp=u.p_p.to_numpy(float); ids,idx=np.unique(u.CRN,return_inverse=True); den=np.bincount(idx); base=(pp-y)**2
    for kind,fit in fits.items():
        tc,tv=a.latent_scales(fit,kind); rho=(tc*tc+tv*tv)/(1+tc*tc+tv*tv); checks=[]
        if kind=='IND': q=pp
        else:
            low=pair_joint(pd_,pp,rho,LADDER[0])/pd_
            for order in LADDER[1:]:
                q=pair_joint(pd_,pp,rho,order)/pd_; error=float(abs(q-low).max()); checks.append((order,error));
                if error<=.001: break
                low=q
            else: raise RuntimeError('conditional pair quadrature failed')
        if (q < -1e-8).any() or (q>1+1e-8).any(): raise RuntimeError('conditional probability bounds failed')
        q=np.clip(q,0,1); e=(q-y)**2; clip=np.clip(q,p.EPS,1-p.EPS)
        rows.append({'feature_set':label,'model':kind,'pairs_given_observed_KA_driver':len(y),'crashes':len(ids),'ambiguous_driver_rows_excluded':int(ambiguous.sum()),'ambiguous_units_excluded':n_ambiguous,'status':'scored','observed':float(y.mean()),'predicted':float(q.mean()),'Brier':float(e.mean()),'logloss':float((-y*np.log(clip)-(1-y)*np.log1p(-clip)).mean()),'Brier_gain_vs_IND':float((base-e).mean()),'paired_crash_CI':a.crash_boot(np.bincount(idx,weights=base-e),den),'quadrature':checks})
    return rows

def unit_counts(z,fits,label):
    # Unit PMFs use the same Gaussian factors and preserve the model's different motor eligibility rules.
    x=z[z.complete].copy()
    if x.empty: return ([{'feature_set':label,'model':kind,'population':pop,'units':0,'crashes':0,'status':'empty_population','RPS':None,'count_NLL':None,'any_Brier':None,'multiple_Brier':None,'mean_error_max':None} for kind in fits for pop in ['all_rostered_units','confirmed_motor_only','multiperson_confirmed_motor']],[],[])
    x['original_crash']=x.CRN; x['CRN']=x.groupby(['CRN','UNIT_NUM'],sort=True).ngroup().astype(str); lookup=x.groupby('CRN').agg(original_crash=('original_crash','first'),n_motor=('motor','sum'),expected=('p','sum')).reset_index(); batches=p.build_patterns(x); rows=[]; summaries=[]; checks=[]
    for kind,fit in fits.items():
        if kind=='IND': ev=p.evaluate(batches,kind,{},'cpu')
        else:
            ev,ch=recover_quadrature(batches,kind,fit,'cpu',label+'_unit_'+kind); checks.append({'model':kind,'checks':ch})
            if ev is None or not ch[-1]['passed']: raise RuntimeError('unit numerical validation failed')
        ev=ev.merge(lookup,on='CRN',validate='one_to_one'); err=float(abs(ev.expected_count-ev.expected).max())
        if not np.isfinite(err) or err>p.QTOL['max_mean_error']: raise RuntimeError('unit marginal mean error')
        if not np.isfinite(ev.marginal_person_error).all() or ev.marginal_person_error.max()>p.QTOL['max_person_error']: raise RuntimeError('unit person marginal error')
        for pop,g in [('all_rostered_units',ev),('confirmed_motor_only',ev[ev.n_motor.eq(ev.n)]),('multiperson_confirmed_motor',ev[ev.n_motor.eq(ev.n)&ev.n.ge(2)])]:
            rows.append({'feature_set':label,'model':kind,'population':pop,'units':len(g),'crashes':g.original_crash.nunique(),'status':'scored' if len(g) else 'empty_population','RPS':float(g.rps.mean()) if len(g) else None,'count_NLL':float(s.count_nll(g).mean()) if len(g) else None,'any_Brier':float(((g.p_any-g.k.gt(0))**2).mean()) if len(g) else None,'multiple_Brier':float(((g.p_multiple-g.k.ge(2))**2).mean()) if len(g) else None,'mean_error_max':err if len(g) else None})
        sums=ev.groupby('original_crash').expected_count.sum(); summaries.append((kind,sums))
    return rows,summaries,checks

def selection_diagnosis(c,enc,fit,cap):
    beta=np.asarray(fit['beta']); cols=enc['columns']; props=[]; extreme=[]
    if not np.isfinite(cap) or cap<=0: raise ValueError('invalid archived weight cap')
    # Numeric feature encoder stores training mean and SD, not training frequencies.
    stats={k:(mu,sd) for k,kind,*params in enc['spec'] if kind=='num' for mu,sd in [params]}
    max_encoded=np.zeros(len(cols)); max_contrib=np.zeros(len(cols))
    for start in range(0,len(c),10000):
        g=c.iloc[start:start+10000]; design=cl.design(g,enc); eta=design@beta
        if not np.isfinite(eta).all(): raise RuntimeError('nonfinite propensity linear predictor')
        pr=expit(eta); props.extend(pr)
        max_encoded=np.maximum(max_encoded,np.abs(design).max(0)); max_contrib=np.maximum(max_contrib,np.abs(design*beta).max(0))
        for j in np.flatnonzero(g.complete.to_numpy(bool)&(pr<.01)):
            contrib=design[j]*beta; order=np.argsort(contrib)[:5]; extreme.extend({'feature':cols[k],'contribution':float(contrib[k]),'encoded_value':float(design[j,k]),'propensity':float(pr[j])} for k in order)
    q=c[['complete','c_people']].copy(); q['p']=props; rows=[]
    for label,g in [('all',q),('complete',q[q.complete]),('incomplete',q[~q.complete])]:
        row={'population':label,'n':len(g),'min_p':float(g.p.min()) if len(g) else None,'p_below_0_01':int(g.p.lt(.01).sum()),'p_below_0_001':int(g.p.lt(.001).sum()),'ESS':None,'largest_weight_share':None,'trimmed_ESS':None,'n_trimmed':None,'weight_status':'complete_case_IPW_diagnostic_only' if label=='complete' else 'propensity_overlap_only'}
        if label=='complete' and len(g):
            w=1/np.maximum(g.p.to_numpy(),1e-12); wcap=np.minimum(w,cap)
            row.update(ESS=float(w.sum()**2/(w@w)),largest_weight_share=float(w.max()/w.sum()),trimmed_ESS=float(wcap.sum()**2/(wcap@wcap)),n_trimmed=int((w>cap).sum()),max_weight=float(w.max()),top_10_weight_share=float(np.sort(w)[-10:].sum()/w.sum()),weight_cap=float(cap))
        rows.append(row)
    e=pd.DataFrame(extreme); out=e.groupby('feature').agg(occurrences=('contribution','size'),min_contribution=('contribution','min'),mean_contribution=('contribution','mean'),max_abs_encoded_value=('encoded_value',lambda v:abs(v).max()),min_propensity=('propensity','min')).reset_index() if len(e) else pd.DataFrame(columns=['feature','occurrences','min_contribution','mean_contribution','max_abs_encoded_value','min_propensity'])
    # Export encoder SD and observed maxima for all columns, including rare numeric fractions not among top five.
    features=pd.DataFrame({'feature':cols,'training_mean':[stats.get(k,(None,None))[0] for k in cols],'training_sd':[stats.get(k,(None,None))[1] for k in cols],'max_abs_encoded_all':max_encoded,'max_abs_linear_contribution_all':max_contrib,'coefficient':beta})
    features['small_training_sd']=features.training_sd.lt(.01)
    return rows,features.merge(out,on='feature',how='left',validate='one_to_one')

def coherence_report(g,label,pop):
    rows=[]
    for m in ['IND','D1','D2','C1','C2','C3']:
        if m not in g: continue
        internal=m in ['IND','D1','D2']; tests=[('lower_bound',g.lower-g[m]),('upper_bound',g[m]-g.upper),('probability_nonnegative',-g[m]),('probability_le_one',g[m]-1)]
        if m=='IND': tests.append(('independent_reproduction',abs(g.IND-g.ind)))
        if m in ['D1','D2']: tests.append(('positive_dependence_upper_reference',g[m]-g.IND))
        if m+'_multiple' in g: tests.extend([('multiple_le_any',g[m+'_multiple']-g[m]),('multiple_nonnegative',-g[m+'_multiple']),('mean_count_consistency',abs(g[m+'_expected']-g.expected))])
        for test,err in tests:
            err=np.maximum(np.asarray(err,float),0)
            tol=(p.QTOL['max_mean_error'] if test=='mean_count_consistency' else 1e-6) if internal else 1e-8
            if test=='independent_reproduction': tol=1e-8
            if not np.isfinite(err).all(): raise RuntimeError(f'{label} {pop} {m} {test}: nonfinite coherence error')
            bad=err>tol; rows.append({'feature_set':label,'population':pop,'model':m,'test':test,'tolerance':tol,'n':len(g),'violations':int(bad.sum()),'mean_positive_violation':float(err[bad].mean()) if bad.any() else 0.,'maximum':float(err.max()) if len(err) else None,'internal':internal})
    if 'C2_multiple' in g:
        e=np.maximum(g.C2_multiple-g.C1,0); bad=e>1e-8; rows.append({'feature_set':label,'population':pop,'model':'C1+C2','test':'C2_multiple_le_C1_any','tolerance':1e-8,'n':len(g),'violations':int(bad.sum()),'mean_positive_violation':float(e[bad].mean()) if bad.any() else 0.,'maximum':float(e.max()) if len(e) else None,'internal':False})
    return rows

def enforce_coherence(rows,path=None):
    if path is not None: pd.DataFrame(rows).to_csv(path,index=False)
    bad=[r for r in rows if r.get('internal',False) and r['violations']]
    if bad: raise RuntimeError('internal coherence failure: '+json.dumps(bad))

def evaluate(source_run,step5,old,run,geo):
    f,c=a.get_year(source_run,2022,True)
    if not c.complete.any(): raise RuntimeError('no complete rosters for primary evaluation')
    direct=a.load(step5/'direct_eval.pkl'); cal=json.loads((H/'archived_calibrations.json').read_text()); sel=json.loads((H/'archived_selection_model.json').read_text()); rows,ext=selection_diagnosis(c,sel['encoder'],sel['fit'],sel['weight_cap']); pd.DataFrame(rows).to_csv(run/'IPW_overlap.csv',index=False); ext.to_csv(run/'IPW_extreme_predictors.csv',index=False)
    ni=[]; cond=[]; geo_rows=[]; geo_ranks=[]; units=[]; uc=[]; coherence=[]
    for name,label in a.SPECS.items():
        mod=a.load(source_run/f'{name}_model.pkl'); bcal=a.load(source_run/f'{name}_calibration.pkl')[1]; z=a.frame(f,p.cal_apply(p.pred(mod,f),bcal)); bounds=a.group_bounds(z); evs={}; fits={'IND':{}}
        for kind in ['IND','D1','D2']:
            e=a.load(old/f'eval_{name}_{kind}.pkl'); ev=e if kind=='IND' else e[0]; aligned=a.check_ev(ev,bounds); a.reproduce(ev,name+'_'+kind,a.REF['pilot_metrics'],True)
            if abs(aligned.expected_count-aligned.expected).max()>p.QTOL['max_mean_error']: raise RuntimeError('cached marginal mismatch')
            if not np.isfinite(ev.marginal_person_error).all() or ev.marginal_person_error.max()>p.QTOL['max_person_error']: raise RuntimeError('cached individual marginal mismatch')
            if kind!='IND':
                if not e[1][-1]['passed']: raise RuntimeError('archived quadrature failed')
                fits[kind]=a.load(source_run/f'{name}_{kind}.pkl')
            evs[kind]=ev
        x=bounds[bounds.complete].copy(); x['y']=x.k.gt(0).astype(int); x['C3']=p.cal_apply(x.ind,cal['aggregate'][name]);
        for kind,ev in evs.items(): x=x.merge(ev[['CRN','p_any','p_multiple','expected_count']].rename(columns={'p_any':kind,'p_multiple':kind+'_multiple','expected_count':kind+'_expected'}),on='CRN',validate='one_to_one')
        if name=='M2':
            cc=c[c.complete]; m=a.load(source_run/'C1_model.pkl'); b=a.load(source_run/'C1_calibration.pkl')[1]; x=x.merge(pd.DataFrame({'CRN':cc.CRN,'C1':p.cal_apply(p.pred(m,cc),b)}),on='CRN',validate='one_to_one')
        else:
            a.check_ev(direct,bounds); x=x.merge(direct[['CRN','p_c1','p_any','p_multiple','expected_count']].rename(columns={'p_c1':'C1','p_any':'C2','p_multiple':'C2_multiple','expected_count':'C2_expected'}),on='CRN',validate='one_to_one')
        if len(x)!=len(evs['IND']): raise RuntimeError('comparison alignment failed')
        for pop,g in [('all',x),('multi',x[x.n>=2])]:
            ni.append({'feature_set':label,'population':pop,**(relative_ni(g.y,g.D2,g.C1) if len(g) else {'n':0,'status':'empty_population','noninferiority_established':False,'inferiority_beyond_margin_established':False,'development_only':True})})
            coherence+=coherence_report(g,label,pop)
            enforce_coherence(coherence,run/'coherence_extended.csv')
        if geo is not None:
            r,k=geographic(x,geo,label); geo_rows+=r; geo_ranks+=k
        cond+=p.cache(run/f'{name}_conditional.pkl',lambda:conditional_scores(z,fits,label))
        ur,us,checks=p.cache(run/f'{name}_unit.pkl',lambda:unit_counts(z,fits,label)); units+=ur; uc+=checks
        for kind,sm in us:
            exp=evs[kind].set_index('CRN').expected_count; diff=abs(sm.reindex(exp.index)-exp)
            if diff.isna().any() or diff.max()>2*p.QTOL['max_mean_error']: raise RuntimeError('unit/crash expectation mismatch')
            coherence.append({'feature_set':label,'population':'all','model':kind,'test':'sum_unit_means_equals_crash_mean','tolerance':2*p.QTOL['max_mean_error'],'n':len(diff),'violations':int((diff>2*p.QTOL['max_mean_error']).sum()),'maximum':float(diff.max())})
    p.save_json(run/'relative_noninferiority.json',ni); p.save_json(run/'conditional_scores.json',cond); pd.DataFrame(units).to_csv(run/'unit_count_scores.csv',index=False); p.save_json(run/'unit_quadrature.json',uc); pd.DataFrame(coherence).to_csv(run/'coherence_extended.csv',index=False)
    if geo is not None: pd.DataFrame(geo_rows).to_csv(run/'geographic_counts.csv',index=False); pd.DataFrame(geo_ranks).to_csv(run/'geographic_rankings.csv',index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,default=p.OUTPUT); ap.add_argument('--source-run',type=Path); ap.add_argument('--step5-run',type=Path); ap.add_argument('--step6-run',type=Path); ap.add_argument('--penndot-root',type=Path,default=ROOT); ap.add_argument('--threads',type=int,default=8); args=ap.parse_args()
    protocol_hash=verify_protocol(); environment=software_environment()
    if args.threads<1: ap.error('positive threads required')
    source_run=args.source_run or args.output/'Phase_1_4_Dependence_Pilot'/'44bca156a94191b0'; step5=args.step5_run or args.output/'Phase_5_Relational_Feasibility'/'3d31487c5e4b82a8'; old=args.step6_run or args.output/'Phase_6ABC_Development'/'083407c69c6f009e'
    for name,digest in META['code'].items():
        if p.sha(H/name)!=digest: raise RuntimeError('inherited source fingerprint mismatch: '+name)
    if not pathnorm.same(s.json_read(old/'run_metadata.json'),META) or s.json_read(old/'STATUS.json')['status']!='DEVELOPMENT_ANALYSES_COMPLETE': raise RuntimeError('wrong or incomplete Step 6 run')
    for k,h in META['source_hashes'].items():
        if p.sha(source_run/k)!=h: raise RuntimeError('source checkpoint changed: '+k)
    if p.sha(step5/'direct_eval.pkl')!=META['direct_eval_sha256']: raise RuntimeError('direct evaluation changed')
    for k in ['selection_model.json','new_calibrations.json']:
        archive='archived_selection_model.json' if k.startswith('selection') else 'archived_calibrations.json'
        if s.json_read(old/k)!=s.json_read(H/archive): raise RuntimeError('archived fit metadata changed')
    torch.set_num_threads(args.threads); p.gh=stable_gh
    _,c=a.get_year(source_run,2022,True); geo,gm=geo_metadata(args.penndot_root,set(c.CRN)); del c
    meta={'version':'6-final-1.1','protocol_sha256':protocol_hash,'environment':environment,'years':[2022],'source_hashes':META['source_hashes'],'old_evals':{k:p.sha(old/k) for k in [f'eval_{n}_{m}.pkl' for n in a.SPECS for m in ['IND','D1','D2']]},'geography':gm,'threads':args.threads,'code':{f.name:p.sha(f) for f in H.iterdir() if f.is_file() and f.suffix in ['.py','.md','.json']}}
    run=args.output/'Phase_6_Final_Evaluation'/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]; run.mkdir(parents=True,exist_ok=True)
    with s.run_lock(run/'RUNNING.lock'):
        p.save_json(run/'run_metadata.json',meta); p.save_json(run/'geographic_metadata_diagnostics.json',gm); p.STAGE_LOG=run/'stage_timings.jsonl'; p.log('RUN '+str(run))
        try:
            evaluate(source_run,step5,old,run,geo); p.save_json(run/'STATUS.json',{'status':'EVALUATION_COMPLETE','years':[2022],'training':False,'protected_years_accessed':False,'Montana_accessed':False}); (run/'ERROR.txt').unlink(missing_ok=True)
        except (Exception,KeyboardInterrupt):
            (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(run/'STATUS.json',{'status':'FAILED_OR_INTERRUPTED','years':[2022]}); raise
        finally: a.review_zip(run)
        p.log('DONE '+str(run/'REVIEW_RESULTS.zip'))
if __name__=='__main__': main()
