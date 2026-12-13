"""Implementation-only validation for 6FG. The archived statistical code is unchanged.
Local hashes detect accidental changes; these are not signatures or untrusted-pickle security.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib, json, time, pickle
import numpy as np
import pandas as pd
import run_pilot as p
import run_step6 as a

ORIGINAL_CHECK_EV = a.check_ev

def identity(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def verify_hashes(root, hashes):
    if not isinstance(hashes,dict) or not hashes: raise RuntimeError('missing artifact hash manifest')
    for name, expected in hashes.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts: raise RuntimeError('invalid artifact path')
        path=Path(root)/rel
        if not path.is_file() or p.sha(path)!=expected: raise RuntimeError('checkpoint/report fingerprint mismatch: '+str(path))

def sidecar(path):
    return path.with_name(path.name+'.integrity.json')

def verified_cache(path, fn, scope, scope_identity, allow_new=True):
    path=Path(path); start=time.perf_counter(); scope=Path(scope)
    rel=path.relative_to(scope).as_posix(); meta=sidecar(path)
    try:
        if meta.exists():
            record=read_json(meta)
            if record.get('identity')!=scope_identity or record.get('file')!=rel or record.get('status')!='complete' or not path.is_file():
                raise RuntimeError('checkpoint metadata mismatch: '+str(path))
            # Hash and deserialize the same open file; do not deserialize before checking.
            with path.open('rb') as fh:
                h=hashlib.sha256()
                for block in iter(lambda:fh.read(2**20),b''): h.update(block)
                if h.hexdigest()!=record.get('sha256'): raise RuntimeError('checkpoint fingerprint mismatch: '+str(path))
                fh.seek(0); obj=pickle.load(fh)
            p.stage_record(path.name,start,'RESUME_VERIFIED'); return obj
        if not allow_new: raise RuntimeError('missing frozen checkpoint metadata: '+str(path))
        # An interruption between atomic data commit and metadata commit can leave an orphan.
        # Never trust it; reconstruct only before the stage is sealed.
        if path.exists(): p.log('RECOMPUTE uncommitted checkpoint '+path.name)
        obj=fn(); p.atomic_pickle(path,obj)
        p.save_json(meta,{'identity':scope_identity,'file':rel,'status':'complete','sha256':p.sha(path)})
        p.stage_record(path.name,start,'DONE_VERIFIED'); return obj
    except Exception:
        p.stage_record(path.name,start,'FAILED'); raise

@contextmanager
def cache_scope(scope, scope_identity, allow_new=True):
    old=p.cache
    p.cache=lambda path,fn: verified_cache(path,fn,scope,scope_identity,allow_new)
    try: yield
    finally: p.cache=old

@contextmanager
def strict_scores():
    old=a.check_ev; a.check_ev=check_ev
    try: yield
    finally: a.check_ev=old

def check_ev(ev,b,complete=True):
    x=ORIGINAL_CHECK_EV(ev,b,complete)
    tol=1e-8
    for r in x.itertuples():
        n,k=int(r.n),int(r.k)
        if r.n!=n or r.k!=k or n<1 or not 0<=k<=n: raise RuntimeError('invalid outcome count')
        dist=np.asarray(r.distribution,float)
        if dist.ndim!=1: raise RuntimeError('invalid PMF dimension')
        expected=float(np.sum((np.cumsum(dist)[:-1]-(np.arange(n)>=k))**2))
        if r.rps<0 or r.rps>n+tol or abs(r.rps-expected)>tol: raise RuntimeError('invalid cached RPS')
        if hasattr(r,'jnll'):
            if r.jnll<0 or np.exp(-r.jnll)>dist[k]+1e-10: raise RuntimeError('invalid cached joint NLL or joint/count probability bound')
    return x

def primary_input(x,years=None):
    n=x.n.to_numpy(float); k=x.k.to_numpy(float) if 'k' in x else None
    if not np.isfinite(n).all() or (n<1).any() or (n%1!=0).any(): raise RuntimeError('invalid primary roster sizes')
    if k is not None and (not np.isfinite(k).all() or (k%1!=0).any() or (k<0).any() or (k>n).any() or not np.array_equal(k>0,x.y.to_numpy(bool))): raise RuntimeError('invalid primary outcome counts')
    for model in ('IND','D2'):
        if (x[model+'_jnll']<0).any() or (x[model+'_rps']<0).any() or (x[model+'_rps']>n+1e-8).any(): raise RuntimeError('invalid primary losses')
    if years is not None and set(x.year)!=set(years): raise RuntimeError('missing or unexpected pooled year')

def validate_aligned(x, expected, year):
    if not x.CRN.is_unique or not x.year.eq(year).all() or len(x)!=len(expected): raise RuntimeError('annual aligned keys/year mismatch')
    primary_input(x,[year]); z=x.merge(expected[['CRN','n','k']],on='CRN',validate='one_to_one',suffixes=('','_expected'))
    if len(z)!=len(x) or not z.n.eq(z.n_expected).all() or not z.k.eq(z.k_expected).all(): raise RuntimeError('annual aligned roster/outcome mismatch')

def validate_score_table(rows, counts):
    if not len(rows) or rows.duplicated(['year','model','population','metric']).any() or not np.isfinite(rows[['value','n']]).all().all(): raise RuntimeError('invalid annual score table')
    if (rows.n<=0).any() or (rows.n%1!=0).any() or (rows.value<0).any(): raise RuntimeError('invalid annual score/count')
    for t in rows.itertuples():
        if t.year not in counts or t.population not in counts[t.year] or t.n!=counts[t.year][t.population]: raise RuntimeError('annual score count does not match cohort')
    keys=['model','population','metric']
    if not rows.groupby(keys).year.nunique().eq(len(counts)).all(): raise RuntimeError('missing annual metric')

def check_primary_table(rows,x,name):
    label=a.SPECS[name]; groups=[('all',x),('multi',x[x.n>=2])]
    for pop,g in groups:
        for model in ('IND','D2','C1'):
            metrics={'any_Brier':float(((g[model]-g.y)**2).mean())}
            if model!='C1': metrics.update(joint_NLL=float(g[model+'_jnll'].mean()),count_RPS=float(g[model+'_rps'].mean()))
            for metric,v in metrics.items():
                key=(label if model=='C1' else name)+'_'+model
                q=rows[(rows.model==key)&(rows.population==pop)&(rows.metric==metric)]
                if len(q)!=1 or int(q.n.iloc[0])!=len(g) or not np.isclose(q.value.iloc[0],v,rtol=0,atol=1e-10): raise RuntimeError('score table does not reproduce aligned predictions: '+key+' '+metric)

def technical_report(run):
    raw=read_json(run/'raw_semantics.json'); c=pd.read_csv(run/'coherence_extended.csv'); internal=c[c.internal==True]
    if not len(internal) or not internal.violations.eq(0).all(): raise RuntimeError('annual internal coherence not established')
    for label in a.SPECS.values():
        for model in ('IND','D1','D2'):
            g=internal[(internal.feature_set==label)&(internal.model==model)]
            if not {'mean_count_consistency','unit_crash_mean','lower_bound','upper_bound'}.issubset(set(g.test)): raise RuntimeError('missing coherence checks')
    for name in [*['%s_%s'%(k,m) for k in a.SPECS for m in ('D1','D2')],'P2','P2_cal','matched_CB_D2']:
        ch=read_json(run/(name+'_quadrature.json'))
        if not ch or ch[-1].get('passed') is not True: raise RuntimeError('missing/failed crash quadrature '+name)
    for fn in ['unit_quadrature.json','pair_quadrature.json']:
        checks=read_json(run/fn)
        if len(checks)!=4 or any(not q['checks'] or q['checks'][-1].get('passed') is not True for q in checks): raise RuntimeError('missing/failed '+fn)
    for row in read_json(run/'conditional_scores.json'):
        if row['status']=='scored' and row['model']!='IND' and (not row['quadrature'] or row['quadrature'][-1][1]>.001): raise RuntimeError('conditional quadrature failed')
    if raw.get('verified_fatal_serious_counts_reconciled') is not True: raise RuntimeError('raw outcome reconciliation failed')
    # Every joint() call checks individual and count marginal error; all passed before this report.
    return {'marginal_preservation_passed':True,'coherence_passed':True,'numerical_convergence_passed':True,'data_compatibility_passed':True,'compatibility_scope':'Required schema, key, roster, injury-code and verified-count checks only; historical semantic equivalence is not certified.'}

def add_technical(out,reports):
    for k in ('marginal_preservation_passed','coherence_passed','numerical_convergence_passed','data_compatibility_passed'):
        out[k]=bool(reports and all(r.get(k) is True for r in reports))
    out['joint_NLL_criterion_met']=out['joint_NLL_CI'][0]>0
    out['count_RPS_criterion_met']=out['count_RPS_CI'][0]>0
    out['aggregation_bias_criterion_met']=out['bias_criterion_met']
    out['noninferiority_criterion_met']=out['noninferiority_all']['noninferiority_established']
    out['all_technical_criteria_met']=all(out[k] for k in ('marginal_preservation_passed','coherence_passed','numerical_convergence_passed','data_compatibility_passed'))
    out['primary_confirmatory_success']=bool(out['role']=='primary_pooled' and out['all_technical_criteria_met'] and out['all_statistical_criteria_met'])
    return out
