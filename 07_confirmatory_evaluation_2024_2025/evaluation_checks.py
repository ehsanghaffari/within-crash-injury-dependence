"""2023-only scoring diagnostics; deliberately independent of inherited fitted code."""
import numpy as np
import pandas as pd
import run_pilot as p
import run_step6 as a
from dependence_layer import pair_joint
from run_recovery import LADDER


def compare_required(actual, reference, keys, fields, tolerance=5e-7):
    """Every reference key and field is mandatory, finite, and unique."""
    actual, reference = actual.copy(), reference.copy()
    if actual.duplicated(keys).any() or reference.duplicated(keys).any() or reference.empty:
        raise RuntimeError('duplicate or empty reproduction reference')
    merged=reference.merge(actual,on=keys,how='left',suffixes=('_ref','_actual'),validate='one_to_one',indicator=True)
    rows=[]
    for r in merged.to_dict('records'):
        for k in fields:
            e=r.get(k+'_ref'); v=r.get(k+'_actual'); valid=r['_merge']=='both' and e is not None and v is not None and np.isfinite(e) and np.isfinite(v)
            diff=abs(float(v)-float(e)) if valid else None
            rows.append({**{key:r[key] for key in keys},'quantity':k,'expected':float(e) if e is not None and np.isfinite(e) else None,'observed':float(v) if v is not None and np.isfinite(v) else None,'difference':diff,'passed':bool(valid and diff<=(0 if k in ('n','raw_probability_clipped') else tolerance))})
    if not all(r['passed'] for r in rows): raise RuntimeError('required reproduction metric failed: '+str([r for r in rows if not r['passed']][:12]))
    return rows


def direct_disagreement(x,label):
    if 'C2' not in x: return []
    rows=[]
    for pop,g in [('all',x),('multi',x[x.n>=2])]:
        diff=abs(g.C1-g.C2).to_numpy(float); violation=np.maximum(g.C2_multiple-g.C1,0).to_numpy(float)
        if not np.isfinite(diff).all() or not np.isfinite(violation).all(): raise RuntimeError('nonfinite direct disagreement')
        n=len(g); rows.append({'feature_set':label,'population':pop,'n':n,'mean_abs':float(diff.mean()) if n else None,'median_abs':float(np.median(diff)) if n else None,'p95_abs':float(np.quantile(diff,.95)) if n else None,'max_abs':float(diff.max()) if n else None,'fraction_above_1pp':float((diff>.01).mean()) if n else None,'contradictions_gt_1e-6':int((violation>1e-6).sum()),'contradiction_fraction':float((violation>1e-6).mean()) if n else None,'max_contradiction':float(violation.max()) if n else None})
    return rows


def safe_ratio(x,y): return float(x/y) if y>0 else None


def adaptive_pairs(pa,pb,rho):
    """Convergence of pair probabilities and both conditional directions."""
    if len(pa)==0: return np.empty(0),[]
    low=pair_joint(pa,pb,rho,LADDER[0]); checks=[]
    for q0,q1 in zip(LADDER[:-1],LADDER[1:]):
        high=pair_joint(pa,pb,rho,q1); delta=abs(high-low)
        err=float(delta.max()); conditional=float(np.maximum(delta/pa,delta/pb).max())
        passed=err<=p.QTOL['max_any'] and conditional<=p.QTOL['max_any']
        checks.append({'q_low':q0,'q_high':q1,'max_joint_error':err,'max_conditional_error':conditional,'passed':bool(passed)})
        if passed:
            if ((high<np.maximum(0,pa+pb-1)-1e-8)|(high>np.minimum(pa,pb)+1e-8)|(high<pa*pb-1e-8)).any(): raise RuntimeError('pair probability bounds failed')
            return high,checks
        low=high
    raise RuntimeError('aggregate pair numerical convergence failed: '+str(checks))


def pair_report(people,fits,name):
    x=people[people.complete].copy(); x=x[x.groupby('CRN').CRN.transform('size')>=2].reset_index(drop=True); x['i']=np.arange(len(x)); x['role']=x.p_PERSON_TYPE.astype(str)
    cols=['CRN','UNIT_NUM','motor','p','target','role','c_units','i']; pairs=x[cols].merge(x[cols],on='CRN',suffixes=('_a','_b')); pairs=pairs[pairs.i_a<pairs.i_b].reset_index(drop=True)
    ma=pairs.motor_a.to_numpy(bool); mb=pairs.motor_b.to_numpy(bool); same=ma&mb&(pairs.UNIT_NUM_a.to_numpy(str)==pairs.UNIT_NUM_b.to_numpy(str)); cross=ma&mb&~same
    da=pairs.role_a.eq('1').to_numpy(); db=pairs.role_b.eq('1').to_numpy(); ppa=pairs.role_a.eq('2').to_numpy(); ppb=pairs.role_b.eq('2').to_numpy()
    types={'same_motor':same,'cross_motor':cross,'same_driver_passenger':same&((da&ppb)|(ppa&db)),'two_unit_cross_drivers':cross&da&db&pairs.c_units_a.eq(2).to_numpy()}
    pa=pairs.p_a.to_numpy(float); pb=pairs.p_b.to_numpy(float); ya=pairs.target_a.to_numpy(float); yb=pairs.target_b.to_numpy(float); both=ya*yb; joint={'IND':pa*pb}; checks=[]
    for kind,fit in fits.items():
        if kind=='IND': continue
        tc,tv=a.latent_scales(fit,kind); sa=1+tc**2+tv**2*ma; sb=1+tc**2+tv**2*mb; rho=(tc**2+tv**2*same)/np.sqrt(sa*sb)
        joint[kind],ch=adaptive_pairs(pa,pb,rho); checks.append({'feature_set':name,'model':kind,'n_pairs':len(pa),'checks':ch})
    rows=[]; crn=pairs.CRN.to_numpy(str)
    for label,mask in types.items():
        if not mask.any():
            rows.extend({'feature_set':name,'pair_type':label,'model':kind,'n_pairs':0,'n_crashes':0,'observed_both_KA_pairs':0,'both_KA_relative_bias':None,'observed_conditional':None,'predicted_conditional':None,'status':'empty_population'} for kind in fits); continue
        codes,idx=np.unique(crn[mask],return_inverse=True)
        def csum(v): return np.bincount(idx,weights=np.asarray(v,float)[mask],minlength=len(codes))
        obs=csum(both); den_o=csum(np.where(da,ya,yb) if label=='same_driver_passenger' else (ya+yb)/2); den_p=csum(np.where(da,pa,pb) if label=='same_driver_passenger' else (pa+pb)/2)
        for kind,pj in joint.items():
            pr=csum(pj); bs=csum((pj-both)**2); observed=float(obs.sum()); predicted=float(pr.sum()); row={'feature_set':name,'pair_type':label,'model':kind,'n_pairs':int(mask.sum()),'n_crashes':len(codes),'observed_both_KA_pairs':observed,'predicted_both_KA_pairs':predicted,'both_KA_relative_bias':safe_ratio(predicted-observed,observed),'pair_both_KA_Brier':float(bs.sum()/mask.sum()),'conditional_target':'passenger given driver KA' if label=='same_driver_passenger' else 'symmetric other person given KA','observed_conditioning_count':float(den_o.sum()),'predicted_conditioning_count':float(den_p.sum()),'observed_conditional':safe_ratio(observed,den_o.sum()),'predicted_conditional':safe_ratio(predicted,den_p.sum()),'observed_conditional_CI':a.crash_boot(obs,den_o) if observed>=30 else [None,None],'status':'scored'}
            if kind!='IND':
                ind=csum((joint['IND']-both)**2); row['pair_Brier_gain_vs_IND']=float((ind.sum()-bs.sum())/mask.sum()); row['pair_Brier_gain_CI']=a.crash_boot(ind-bs,np.bincount(idx,minlength=len(codes)))
            rows.append(row)
    return rows,checks


def raw_drift(reference,current,label):
    keys=['table','field','code']; ref=reference.groupby(keys).n.sum(); cur=current.groupby(keys).n.sum(); x=pd.concat([ref.rename('ref'),cur.rename('cur')],axis=1).fillna(0).reset_index(); rows=[]
    for (table,field),g in x.groupby(['table','field']):
        nr,nc=g.ref.sum(),g.cur.sum(); r=g.ref/nr if nr else g.ref*0; c=g.cur/nc if nc else g.cur*0; missing=g.code.eq('<MISSING>'); new=g.ref.eq(0)&g.cur.gt(0); dropped=g.cur.eq(0)&g.ref.gt(0)
        rows.append({'reference':label,'table':table,'field':field,'reference_n':int(nr),'current_n':int(nc),'reference_missing_rate':float(r[missing].sum()) if nr else None,'current_missing_rate':float(c[missing].sum()) if nc else None,'missing_change_pp':100*float(c[missing].sum()-r[missing].sum()) if nr and nc else None,'TVD':float(abs(r-c).sum()/2) if nr and nc else None,'new_codes':int(new.sum()),'new_code_rows':int(g.loc[new,'cur'].sum()),'dropped_codes':int(dropped.sum())})
    return rows


def numeric_drift(ref,cur,cols):
    rows=[]
    for k in cols:
        if not pd.api.types.is_numeric_dtype(cur[k]): continue
        a0=pd.to_numeric(ref[k],errors='coerce').to_numpy(float); b0=pd.to_numeric(cur[k],errors='coerce').to_numpy(float); a1=a0[np.isfinite(a0)]; b1=b0[np.isfinite(b0)]
        row={'feature':k,'reference':'2022','reference_n':len(a0),'current_n':len(b0),'reference_missing_rate':1-len(a1)/len(a0),'current_missing_rate':1-len(b1)/len(b0)}
        for tag,v in [('reference',a1),('current',b1)]:
            for stat,fn in [('min',np.min),('max',np.max),('mean',np.mean),('p01',lambda x:np.quantile(x,.01)),('p99',lambda x:np.quantile(x,.99))]: row[tag+'_'+stat]=float(fn(v)) if len(v) else None
        row['outside_reference_observed_range']=int(((b1<a1.min())|(b1>a1.max())).sum()) if len(a1) else None
        rows.append(row)
    return rows


def raw_range_checks(freq,year):
    # These are the existing preprocessing plausibility screens, not official legal domains.
    checks={('PERSON','AGE'):(0,110),('VEHICLE','MODEL_YR'):(1900,year+1),('VEHICLE','TRAVEL_SPD'):(0,150),('ROADWAY','SPEED_LIMIT'):(5,85),('ROADWAY','LANE_COUNT'):(1,30)}; rows=[]
    for (t,k),(lo,hi) in checks.items():
        x=freq[(freq.table==t)&(freq.field==k)]; v=pd.to_numeric(x.code,errors='coerce'); missing=x.code.eq('<MISSING>'); numeric=v.notna(); bad=numeric&~v.between(lo,hi)
        rows.append({'year':year,'table':t,'field':k,'screen_min':lo,'screen_max':hi,'rows':int(x.n.sum()),'missing':int(x.loc[missing,'n'].sum()),'non_numeric_nonmissing':int(x.loc[~numeric&~missing,'n'].sum()),'outside_frozen_screen':int(x.loc[bad,'n'].sum())})
    return rows
