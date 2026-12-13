"""Final Pennsylvania confirmatory evaluation and conditional Montana transfer."""
import pathnorm
from pathlib import Path
from types import FunctionType
import argparse, gc, hashlib, json, os, traceback, zipfile, uuid
import final_integrity as fi
import key_amendment_2024 as ka
import numpy as np
import pandas as pd
import torch
import run_2023 as r
import run_pilot as p
import run_step5 as s
import run_step6 as a
import run_step6_final as f6
import audit_source as audit
import montana_transfer as mt
from publication_outputs import render
H=Path(__file__).resolve().parent
YEARS=(2024,2025)

def annual_api(year):
    if year not in YEARS: raise ValueError('Only 2024/2025 permitted')
    # Private function globals; inherited year restrictions and fingerprints remain unchanged.
    g=dict(r.__dict__,YEAR=year)
    g['_source']=FunctionType(audit.source.__code__,dict(audit.source.__globals__,YEARS=(year,)))
    for name in ('source','raw_semantics','roster_check','geo_metadata','bootstrap_primary','compatibility','data_manifest','eval_all'):
        g[name]=FunctionType(getattr(r,name).__code__,g,name=name,argdefs=getattr(r,name).__defaults__)
    g['_preprocess']=FunctionType(p.preprocess.__code__,dict(p.preprocess.__globals__,source=g['source']))
    original=FunctionType(r.preprocess.__code__,g,name='preprocess')
    g['preprocess']=lambda root,y: ka.preprocess(root,y,g['source'],original)
    return g

def primary(x,draws=2000):
    """Year-stratified crash-paired bootstrap; all endpoints use the same sampled crashes,
    with multiperson endpoints separately stratified at their fixed cohort sizes."""
    x=x.sort_values(['year','CRN']).reset_index(drop=True)
    if x.duplicated(['year','CRN']).any() or not set(x.year).issubset(YEARS) or not len(x): raise ValueError('invalid primary crash keys')
    cols=['IND_jnll','D2_jnll','IND_rps','D2_rps','IND','D2','C1','y','n']
    if not np.isfinite(x[cols].to_numpy(float)).all() or not x.y.isin([0,1]).all() or not x[['IND','D2','C1']].apply(lambda v:v.between(0,1).all()).all(): raise ValueError('invalid primary data')
    fi.primary_input(x)
    g=x[x.n>=2].reset_index(drop=True)
    if not len(g) or set(g.year)!=set(x.year): raise ValueError('empty multiperson year')
    arr=np.column_stack([g.IND_jnll-g.D2_jnll,g.IND_rps-g.D2_rps,g.IND-g.y,g.D2-g.y]); v=arr.mean(0)
    strata=[np.flatnonzero(g.year.to_numpy()==y) for y in sorted(g.year.unique())]
    rng=np.random.default_rng(61723); sims=np.empty((draws,5))
    for j in range(draws):
        ix=np.concatenate([i[rng.integers(0,len(i),len(i))] for i in strata]); b=arr[ix].mean(0); sims[j]=[*b,abs(b[2])-abs(b[3])]
    ci=np.quantile(sims,[.025,.975],axis=0,method='inverted_cdf'); red=1-abs(v[3])/abs(v[2]) if abs(v[2])>=.001 else None
    ni=f6.relative_ni(x.y,x.D2,x.C1,draws=draws,seed=61723,years=x.year); ni.pop('development_only',None)
    out={'years':sorted(map(int,x.year.unique())),'role':'primary_pooled' if set(x.year)==set(YEARS) else 'annual_secondary','n_all':len(x),'n_multi':len(g),'multi_strata':{str(y):int((g.year==y).sum()) for y in sorted(g.year.unique())},'draws':draws,'seed':61723,'joint_NLL_IND_minus_D2':float(v[0]),'joint_NLL_CI':ci[:,0].tolist(),'count_RPS_IND_minus_D2':float(v[1]),'count_RPS_CI':ci[:,1].tolist(),'joint_and_count_criteria_met':bool(ci[0,0]>0 and ci[0,1]>0),'IND_signed_bias':float(v[2]),'D2_signed_bias':float(v[3]),'IND_bias_CI':ci[:,2].tolist(),'D2_bias_CI':ci[:,3].tolist(),'absolute_bias_difference_CI':ci[:,4].tolist(),'relative_absolute_bias_reduction':None if red is None else float(red),'bias_criterion_met':bool(v[2]>=.001 and red is not None and red>=.5),'noninferiority_all':ni}
    for metric,tag in [('jnll','joint_NLL'),('rps','count_RPS')]:
        for model in ('IND','D2'): out[tag+'_'+model]=float(g[model+'_'+metric].mean())
        out[tag+'_relative_gain']=out[tag+'_IND_minus_D2']/out[tag+'_IND'] if out[tag+'_IND']>0 else None
    for pop,t in [('all',x),('multi',g)]:
        obs=float(t.y.sum()); out[pop+'_aggregation']={'n':len(t),'observed':int(obs),'models':{m:{'expected':float(t[m].sum()),'count_error':float(t[m].sum()-obs),'signed_bias_pp':100*float((t[m]-t.y).mean()),'relative_bias':float((t[m].sum()-obs)/obs) if obs else None} for m in ['IND','D1','D2','C1','C3'] if m in t}}
    out['all_statistical_criteria_met']=bool(out['joint_and_count_criteria_met'] and out['bias_criterion_met'] and ni['noninferiority_established']); return out

def verify_files(manifest):
    for k,h in manifest.items():
        if p.sha(H/k)!=h: raise RuntimeError('package fingerprint mismatch: '+k)

def annual(root,src,year,models,run,manifest,previous_ids,run_identity):
    scope=fi.identity({'run':run_identity,'year':year,'data':manifest})
    with fi.cache_scope(run,scope),fi.strict_scores():
        return _annual(root,src,year,models,run,manifest,previous_ids,scope)

def _annual(root,src,year,models,run,manifest,previous_ids,scope):
    api=annual_api(year); run.mkdir(parents=True,exist_ok=True)
    p.STAGE_LOG=run/'stage_timings.jsonl'
    done=run/'ANNUAL_COMPLETE.json'
    if done.is_file():
        saved=s.json_read(done)
        if saved['year']!=year or saved['data']!=manifest or saved.get('identity')!=scope: raise RuntimeError('completed annual identity mismatch')
        fi.verify_hashes(run,saved['report_hashes'])
        fi.technical_report(run)
        if api['data_manifest'](root)!=manifest: raise RuntimeError('annual inputs changed on resume')
        c=a.load(run/f'prep_{year}.pkl')[1]; ids=set(c.CRN)
        if ids&previous_ids: raise RuntimeError('cross-year crash key collision on resume')
        p.log(f'PennDOT {year}: verified completed stage reused'); return ids
    p.log(f'Preparing PennDOT {year}; outcome scores are not printed.')
    f,c,stats,freq,diag=p.cache(run/f'prep_{year}.pkl',lambda:api['preprocess'](root,year)); v=api['roster_check'](f,c)
    ids=set(c.CRN)
    if ids & previous_ids: raise RuntimeError('cross-year crash key collision')
    # The published 2024 motor code set and injury codes remain the frozen ones.
    # Unknown new unit/person codes are crash-only, not recoded; new injury codes stop.
    raw=api['raw_semantics'](root,ids); p.save_json(run/'raw_semantics.json',raw)
    if p.feature_cols(f,'M2',True,True)!=s.COLS: raise RuntimeError('frozen expanded feature schema mismatch')
    p.save_json(run/'structural_key_exclusion.json',stats.get('structural_key_exclusion',{'excluded_crashes':0,'rule':'original_strict_validation'}))
    stats.update(verified_after_special_exclusion=len(c),complete_KA_crashes=int((v.complete_x&v.k.gt(0)).sum()),complete_KA_people=int(v.loc[v.complete_x,'k'].sum()),complete_people=int(v.loc[v.complete_x,'n'].sum()))
    p.save_json(run/'cohort_counts.json',stats); freq.to_csv(run/f'code_frequencies_{year}.csv',index=False); diag.to_csv(run/f'classification_counts_{year}.csv',index=False)
    api['compatibility'](src,f,c,stats,freq,diag,run); geo,info=api['geo_metadata'](root,ids); p.save_json(run/'geographic_metadata_diagnostics.json',info)
    # All inherited score/PMF checks run even on resume. Only cached predictions are reused.
    api['eval_all'](f,c,geo,models,run)
    (run/'secondary_endpoint_results.json').unlink(missing_ok=True)
    d=s.json_read(run/'selection_diagnostics.json'); p.save_json(run/'selection_diagnostics.json',{k.replace('2023',str(year)):v for k,v in d.items()})
    if api['data_manifest'](root)!=manifest: raise RuntimeError('annual inputs changed')
    expected=v[v.complete_x].reset_index()[['CRN','n','k']]
    for name in a.SPECS:
        x=a.load(run/f'{name}_aligned.pkl').assign(year=year); fi.validate_aligned(x,expected,year); p.atomic_pickle(run/f'{name}_aligned.pkl',x)
    tech=fi.technical_report(run); p.save_json(run/'technical_criteria.json',tech)
    p.save_json(run/'STATUS.json',{'status':'ANNUAL_COMPLETE','year':year,'training':False,'primary_claim':False})
    hashes={v.name:p.sha(v) for v in run.iterdir() if v.is_file() and v.suffix in {'.csv','.json','.md','.pkl'} and v.name!='ANNUAL_COMPLETE.json'}
    p.save_json(done,{'year':year,'data':manifest,'identity':scope,'report_hashes':hashes}); return ids

def pooled(run):
    scores=[]; counts={}; expected={}; reports={}
    for y in YEARS:
        d=run/str(y); saved=fi.read_json(d/'ANNUAL_COMPLETE.json'); fi.verify_hashes(d,saved['report_hashes']); reports[y]=fi.technical_report(d)
        f,c,*_=a.load(d/f'prep_{y}.pkl'); v=annual_api(y)['roster_check'](f,c); expected[y]=v[v.complete_x].reset_index()[['CRN','n','k']]; del f,c,v
        counts[y]={'all':len(expected[y]),'multi':int(expected[y].n.ge(2).sum())}
        scores.append(pd.read_csv(d/'joint_scores.csv').assign(year=y))
    rows=pd.concat(scores,ignore_index=True); fi.validate_score_table(rows,counts)
    rows.to_csv(run/'annual_joint_scores.csv',index=False)
    keys=['model','population','metric']; pool=rows.assign(weighted=rows.value*rows.n).groupby(keys,as_index=False).agg(weighted=('weighted','sum'),n=('n','sum')); pool['value']=pool.weighted/pool.n; pool=pool.drop(columns='weighted'); pool.to_csv(run/'pooled_joint_scores.csv',index=False)
    for name,label in a.SPECS.items():
        parts=[]
        for y in YEARS:
            x=a.load(run/str(y)/f'{name}_aligned.pkl'); fi.validate_aligned(x,expected[y],y); fi.check_primary_table(rows[rows.year==y],x,name); parts.append(x)
        x=pd.concat(parts,ignore_index=True); fi.primary_input(x,YEARS); fi.check_primary_table(pool,x,name)
        if name=='M2':
            out=fi.add_technical(primary(x),list(reports.values())); p.save_json(run/'primary_confirmatory_results.json',out)
            p.save_json(run/'annual_endpoint_results.json',[fi.add_technical(primary(x[x.year==y]),[reports[y]]) for y in YEARS])
        else:
            sec=primary(x)|{'role':'expanded_sensitivity_not_primary'}; p.save_json(run/'expanded_pooled_secondary.json',fi.add_technical(sec,list(reports.values())))
        ni=[]
        for pop,g in [('all',x),('multi',x[x.n>=2])]:
            v=f6.relative_ni(g.y,g.D2,g.C1,years=g.year); v.pop('development_only',None); ni.append({'population':pop,**v})
        p.save_json(run/f'{name}_pooled_noninferiority.json',ni)
    render(run,s.json_read(run/'annual_endpoint_results.json')+[out])
    return out

def export(run,include_montana=False,filename='REVIEW_RESULTS.zip',current_montana=None):
    # Atomic export. Failed attempts expose status/error only, never stale scientific reports.
    dest=run/filename; tmp=dest.with_suffix('.tmp'); paths=[run]+[run/str(y) for y in YEARS]
    extra=[]
    if include_montana:
        mrun=run/'Montana'; status=mrun/'STATUS.json'; ms=fi.read_json(status)
        if current_montana is None or ms!=current_montana: raise RuntimeError('Montana status is not from current attempt')
        extra.append(status)
        if ms.get('attempt_directory'):
            ad=mrun/ms['attempt_directory']
            if ad.parent!=mrun or not ad.is_dir() or not ad.name.startswith('attempt_'): raise RuntimeError('invalid attempt directory')
            if ms['status']=='MDT_COMPLETE': paths.append(ad)
            else: extra.extend(ad/k for k in ('STATUS.json','ERROR.txt') if (ad/k).is_file())
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for d in paths:
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix in {'.csv','.json','.jsonl','.md','.txt','.svg'} and not f.name.endswith('.integrity.json'): z.write(f,f.relative_to(run))
        for f in extra: z.write(f,f.relative_to(run))
    os.replace(tmp,dest)

def run_montana(root,run,pa,threads):
    mrun=run/'Montana'; ad=None
    try:
        mrun.mkdir(exist_ok=True)
        # Fresh report directory per invocation; content-addressed fitted checkpoints live separately.
        # Never hash the 2022 payload before local model freeze just to name an attempt.
        ad=mrun/('attempt_'+uuid.uuid4().hex); ad.mkdir(); p.STAGE_LOG=ad/'stage_timings.jsonl'
        result=mt.execute(root,ad,pa,threads,storage=mrun/'checkpoints')
    except (Exception,KeyboardInterrupt) as exc:
        result={'status':'MDT_INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'MDT_FAILED','reason':str(exc) or type(exc).__name__}
        if ad is not None:
            try: (ad/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(ad/'STATUS.json',result)
            except OSError: pass
    if ad is not None: result['attempt_directory']=ad.name
    try: p.save_json(mrun/'STATUS.json',result)
    except OSError: pass
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--output',type=Path,default=p.OUTPUT); ap.add_argument('--penndot-root',type=Path,default=audit.ROOT); ap.add_argument('--mdt-eligible-root',type=Path,default=audit.ROOT.parent/'MDT_Eligible_2016_2022'); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--source-run',type=Path); ap.add_argument('--step5-run',type=Path); ap.add_argument('--step6-run',type=Path); ap.add_argument('--final-run',type=Path); args=ap.parse_args()
    if args.threads<1: ap.error('positive threads required')
    p.STAGE_LOG=None
    manifest=r.j('FINAL_6FG_FINGERPRINT.json')['files']; verify_files(manifest); verify_files(r.j('EXECUTABLE_FINGERPRINT.json')['files']); torch.set_num_threads(args.threads); p.gh=r.stable_gh
    src=args.source_run or args.output/'Phase_1_4_Dependence_Pilot'/'44bca156a94191b0'; st5=args.step5_run or args.output/'Phase_5_Relational_Feasibility'/'3d31487c5e4b82a8'; old=args.step6_run or args.output/'Phase_6ABC_Development'/'083407c69c6f009e'
    base=args.output/'Phase_6_Final_Evaluation'; candidates=[d for d in base.iterdir() if d.is_dir() and (d/'run_metadata.json').is_file() and pathnorm.same(s.json_read(d/'run_metadata.json'),r.j('expected_final_metadata.json'))] if args.final_run is None else [args.final_run]
    if len(candidates)!=1: raise RuntimeError('cannot uniquely identify final development run; use --final-run')
    models,meta=r.model_preflight(src,st5,old,candidates[0])
    with fi.strict_scores(): repro=r.reproduce_2022(src,st5,old,models)
    # Additional checkpoint hashes are anchored by the successful 2023 production run.
    ref=r.j('EXPECTED_2023_METADATA.json'); expected={Path(k.replace('\\','/')).name:v for k,v in ref['additional_local_checkpoint_hashes'].items()}; got={Path(k.replace('\\','/')).name:v for k,v in meta['additional_local_checkpoint_hashes'].items()}
    if got!=expected: raise RuntimeError('frozen objects differ from successful 2023 run')
    # Verify the cached completed 2023 run and add its verified crash IDs to overlap checks.
    b23=args.output/'Phase_6E_PennDOT_2023'; c23=[d for d in b23.iterdir() if d.is_dir() and (d/'run_metadata.json').is_file() and pathnorm.same(s.json_read(d/'run_metadata.json'),ref) and s.json_read(d/'STATUS.json').get('status')=='SECONDARY_EVALUATION_COMPLETE']
    if len(c23)!=1: raise RuntimeError('cannot identify successful 2023 run')
    ids=set(a.load(c23[0]/'prep_2023.pkl')[1].CRN)
    for y in range(2016,2023):
        c=a.get_year(src,y,True)[1]; new=set(c.CRN)
        if ids&new: raise RuntimeError('development/2023 overlap')
        ids.update(new); del c; gc.collect()
    p.log('Frozen checkpoint replay passed. Opening Pennsylvania 2024/2025 only.')
    data={str(y):annual_api(y)['data_manifest'](args.penndot_root) for y in YEARS}
    meta.update(version='6FG-1.2',years=list(YEARS),training=False,threads=args.threads,code=manifest,data=data,secondary_2023_metadata_sha256=p.sha(c23[0]/'run_metadata.json'))
    run=args.output/'Phase_6FG_Final'/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]; run.mkdir(parents=True,exist_ok=True)
    with s.run_lock(run/'RUNNING.lock'):
        p.save_json(run/'run_metadata.json',meta); pd.DataFrame(repro).to_csv(run/'baseline_reproduction.csv',index=False)
        for n in ['CONFIRMATORY_PROTOCOL.md','FINAL_6FG_PROTOCOL.md','MDT_INPUT_CONTRACT.md','PA_SEMANTICS.md','IMPLEMENTATION_AMENDMENT_V11.md','KEY_AMENDMENT_2024.md','KEY_AUDIT_2024_REFERENCE.json']: (run/n).write_bytes((H/n).read_bytes())
        try:
            # No results archive is produced until BOTH PA years and pooled evaluation succeed.
            p.save_json(run/'STATUS.json',{'status':'PA_RUNNING','years':list(YEARS),'training_PA':False})
            for y in YEARS: ids.update(annual(args.penndot_root,src,y,models,run/str(y),data[str(y)],ids,fi.identity(meta))); gc.collect()
            result=pooled(run); p.save_json(run/'STATUS.json',{'status':'PA_COMPLETE','training_PA':False,'Montana_status':'pending','statistical_criteria_met':result['all_statistical_criteria_met'],'primary_confirmatory_success':result['primary_confirmatory_success']})
        except (Exception,KeyboardInterrupt):
            (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(run/'STATUS.json',{'status':'PA_FAILED_OR_INTERRUPTED','training_PA':False}); raise
        (run/'ERROR.txt').unlink(missing_ok=True)
        # Independent PA archive committed before ANY MDT filesystem operations.
        (run/'COMBINED_EXPORT_ERROR.json').unlink(missing_ok=True)
        export(run,filename='PA_REVIEW_RESULTS.zip')
        export(run)
        mstatus=run_montana(args.mdt_eligible_root,run,models['M2'][2],args.threads)
        p.save_json(run/'STATUS.json',{'status':'PA_COMPLETE_'+mstatus['status'],'training_PA':False,'Montana':mstatus,'statistical_criteria_met':result['all_statistical_criteria_met'],'primary_confirmatory_success':result['primary_confirmatory_success']})
        try: export(run,include_montana=True,current_montana=mstatus)
        except (Exception,KeyboardInterrupt) as exc:
            # PA-only REVIEW_RESULTS.zip remains valid even if combined export fails.
            p.save_json(run/'COMBINED_EXPORT_ERROR.json',{'reason':str(exc),'PA_archive':'PA_REVIEW_RESULTS.zip','Montana':mstatus})
        p.log('DONE '+str(run/'REVIEW_RESULTS.zip'))
if __name__=='__main__': main()
