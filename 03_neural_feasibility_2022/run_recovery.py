"""Recovery 1.1.1: evaluation only, original v1.1 checkpoint weights unchanged."""
import pathnorm
from run_pilot import *
import run_pilot as original
import shutil
from scipy.special import roots_hermitenorm

RECOVERY_VERSION='1.1.1-recovery'
LADDER=(128,192,256,320,384)
SPECS=[('M1','M1',False,False,False),('M2','M2',False,False,False),('C1','C1',False,False,False),('M2_restraint','M2',True,False,False),('M2_no2020','M2',False,True,False),('M2_expanded','M2',True,False,True)]
HERE=Path(__file__).resolve().parent
EXPECTED=json.loads((HERE/'expected_source_metadata.json').read_text(encoding='utf8'))
EXPECTED_ID=hashlib.sha256(json.dumps(EXPECTED,sort_keys=True).encode()).hexdigest()[:16]

def stable_gh(q,device):
 # Stable standard-normal quadrature for orders beyond numpy.hermgauss's safe range.
 nodes,weights=roots_hermitenorm(q); weights=weights/np.sqrt(2*np.pi); keep=weights>0
 if not np.isfinite(nodes).all() or not np.isfinite(weights).all() or abs(weights.sum()-1)>1e-12: raise RuntimeError('invalid quadrature rule')
 return torch.tensor(nodes[keep],dtype=torch.float64,device=device),torch.tensor(np.log(weights[keep]),dtype=torch.float64,device=device)

def recover_quadrature(batches,kind,fit,device,model):
 checks=[]; low=None
 for q,ref in zip(LADDER[:-1],LADDER[1:]):
  if low is None: low=evaluate(batches,kind,fit,device,q=q)
  high=evaluate(batches,kind,fit,device,q=ref); check=quadrature_compare(low,high)
  check.update(q_low=q,q_reference=ref,passed=qpass(check)); checks.append(check)
  log(f'{model} recovery {q}/{ref}: {json.dumps(check)}')
  if check['passed']: return high,checks
  low=high; gc.collect()
 return None,checks

def load_only(path):
 if not path.is_file(): raise FileNotFoundError(f'Required original checkpoint missing: {path}. Recovery will NOT train a replacement.')
 with path.open('rb') as f: return pickle.load(f)

def review_zip(run):
 original.review_zip(run)
 import zipfile
 with zipfile.ZipFile(run/'REVIEW_RESULTS.zip','a',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ['RECOVERY_AMENDMENT.md','recovery_metadata.json','original_GO_NO_GO.json','original_quadrature_checks.json','original_ERROR.txt']:
   if (run/n).exists(): z.write(run/n,n)

def recover(source_run,run,device,expected_complete=96230):
 specs=SPECS; fitted={}; cal={}; fits={}; qchecks=[]
 parameters=json.loads((source_run/'dependence_parameters.json').read_text(encoding='utf8'))
 original_cal=json.loads((source_run/'calibration.json').read_text(encoding='utf8'))
 manifest=json.loads((source_run/'feature_manifest.json').read_text(encoding='utf8'))
 trigger=json.loads((source_run/'D3_trigger.json').read_text(encoding='utf8'))
 for name,*_ in specs:
  fitted[name]=load_only(source_run/f'{name}_model.pkl')
  if fitted[name][1]!=manifest[name]: raise RuntimeError(f'{name} feature manifest mismatch')
  pred21,b=load_only(source_run/f'{name}_calibration.pkl'); del pred21
  if not np.array_equal(np.asarray(b),np.asarray(original_cal[name])): raise RuntimeError(f'{name} calibration mismatch')
  cal[name]=b
 for name in ['M2','M2_restraint','M2_no2020','M2_expanded']:
  fits[name]={}
  for kind in ['D1','D2']+(['D3'] if name=='M2' and trigger['ran'] else []):
   model=name+'_'+kind; fit=load_only(source_run/f'{model}.pkl'); expected=parameters[model]
   if any(fit[k]!=expected[k] for k in ['theta','kind','q_fit','q_eval','quadrature_history']): raise RuntimeError(f'{model} fitted checkpoint mismatch')
   if not fit['quadrature_history'][-1]['passed']: raise RuntimeError(f'{model} original fit invalid')
   fits[name][kind]=fit; qchecks.append({'model':model,'2021_checks':fit['quadrature_history']})
 save_json(run/'quadrature_checks.json',qchecks)
 people,crash,st,fr,cl=load_only(source_run/'prep_2022.pkl'); del fr,cl
 if not people.year.eq(2022).all() or not crash.year.eq(2022).all(): raise RuntimeError('unexpected year in cached evaluation data')
 if st['complete']!=expected_complete or int(crash.complete.sum())!=expected_complete: raise RuntimeError('unexpected 2022 cohort size')
 gc.collect()
 all_eval={}; results=[]; residual_summary=[]; marginal=[]; marginal_bins=[]
 for name,kind,_,_,_ in specs:
  df=crash if kind=='C1' else people; test=df[df.year.eq(2022)].copy(); test['p']=cal_apply(pred(fitted[name],test),cal[name]); complete=test[test.complete].copy()
  if kind=='C1':
   complete[['CRN','target','p']].to_csv(run/'C1_test.csv',index=False); c1=complete[['CRN','target','p']].copy()
   bins=pd.cut(c1.p,[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True); bins_df=c1.assign(bin=bins).groupby('bin',observed=True).agg(n=('p','size'),predicted=('p','mean'),observed=('target','mean')).reset_index(); bins_df.to_csv(run/'C1_calibration.csv',index=False); continue
  for pop,mask in [('all_known',test.target.notna()),('complete',test.target.notna()&test.complete),('incomplete',test.target.notna()&~test.complete)]:
   y=test.loc[mask,'target'].to_numpy(); prob=test.loc[mask,'p'].to_numpy()
   if len(y):
    marginal.append((name,pop,len(y),float(-np.mean(y*np.log(prob)+(1-y)*np.log1p(-prob))),float(np.mean((y-prob)**2)),float(prob.mean()),float(y.mean())))
    bins=pd.cut(prob,[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True)
    for cat,g in pd.DataFrame({'p':prob,'y':y,'bin':bins}).groupby('bin',observed=True): marginal_bins.append((name,pop,str(cat),len(g),float(g.p.mean()),float(g.y.mean())))
  res=residual(complete); res.to_csv(run/f'{name}_residual_by_crash.csv',index=False)
  for label,g in res.groupby('pair_type'):
   for w in ['pair','crash']:
    denom=g.pairs.sum() if w=='pair' else len(g); scale=1 if w=='pair' else g.pairs; prod=(g.product_sum/scale).sum()/denom; mu=(g.mean_sum/scale).sum()/denom; sq=(g.square_sum/scale).sum()/denom; corr=(prod-mu**2)/max(sq-mu**2,1e-15); ci=residual_ci(g,w); residual_summary.append((name,label,w,len(g),int(g.pairs.sum()),float(prod),float(corr),float(ci[0]),float(ci[1])))
  batches=build_patterns(complete)
  for k,fit in [('IND',{})]+list(fits.get(name,{}).items()):
   model=name+'_'+k
   if k=='IND': ev=cache(run/f'{model}_2022.pkl',lambda:evaluate(batches,k,fit,device))
   else:
    ev,checks=cache(run/f'{model}_2022_recovery.pkl',lambda:recover_quadrature(batches,k,fit,device,model))
    qchecks.append({'model':model,'2022_recovery_no_refit':checks}); save_json(run/'quadrature_checks.json',qchecks)
    if not checks[-1]['passed'] or ev is None: raise RuntimeError(f'{model} recovery numerical check failed; no valid decision')
   all_eval[model]=ev
   if ev.marginal_mean_error.max()>QTOL['max_mean_error'] or ev.marginal_person_error.max()>QTOL['max_person_error']: raise RuntimeError(f'{model} marginal integration error; no decision')
   ev.drop(columns='distribution').to_csv(run/f'{model}_2022.csv',index=False)
   # Full distribution retained in local pickle; export long CSV for reproducibility.
   pd.DataFrame([(r.CRN,i,p) for r in ev.itertuples() for i,p in enumerate(r.distribution)],columns=['CRN','count','probability']).to_csv(run/f'{model}_count_probabilities.csv',index=False)
   for pop,metric,value,n in metrics(ev): results.append((model,pop,metric,value,n))
 pd.DataFrame(marginal,columns=['model','population','n_known','logloss','brier','mean_prediction','observed_rate']).to_csv(run/'marginal_metrics.csv',index=False)
 pd.DataFrame(marginal_bins,columns=['model','population','bin','n','predicted','observed']).to_csv(run/'marginal_calibration_2022.csv',index=False)
 pd.DataFrame(residual_summary,columns=['model','pair_type','weighting','crashes','pairs','standardized_product','correlation','CI_low','CI_high']).to_csv(run/'residual_summary.csv',index=False)
 comps=[]; c1_rows=[]
 for model,ev in all_eval.items():
  base=model.split('_D')[0]+'_IND' if '_D' in model else None
  if base and base in all_eval: comps.append(comparison(all_eval[base],ev,base+' vs '+model))
  joined=ev.merge(c1,on='CRN',validate='one_to_one'); assert len(joined)==len(ev)==len(c1); assert np.array_equal(joined.target.to_numpy(),joined.k.ge(1).to_numpy())
  for label,g in [('all',joined),('multi',joined[joined.n.ge(2)])]:
   a=(g.p_any-g.target)**2; b=(g.p-g.target)**2; c1_rows.append({'model':model,'population':label,'n':len(g),'C1_Brier':float(b.mean()),'joint_Brier':float(a.mean()),'joint_minus_C1':float((a-b).mean()),'CI':bootstrap(a-b),'relative_difference':float((a.mean()-b.mean())/max(b.mean(),1e-15))})
   results.append(('C1',label,'any_Brier',float(b.mean()),len(g)))
  # calibration bins for both any and multiple.
  calrows=[]
  for col,target in [('p_any',ev.k.ge(1)),('p_multiple',ev.k.ge(2))]:
   bins=pd.cut(ev[col],[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True)
   for cat,g in ev.assign(observed=target,bins=bins).groupby('bins',observed=True): calrows.append((col,str(cat),len(g),float(g[col].mean()),float(g.observed.mean())))
  pd.DataFrame(calrows,columns=['endpoint','bin','n','predicted','observed']).to_csv(run/f'{model}_calibration.csv',index=False)
 comps.append(comparison(all_eval['M2_D1'],all_eval['M2_D2'],'M2_D1 vs M2_D2'))
 if 'M2_D3' in all_eval: comps.append(comparison(all_eval['M2_D2'],all_eval['M2_D3'],'M2_D2 vs M2_D3'))
 save_json(run/'paired_comparisons.json',comps); save_json(run/'C1_comparisons.json',c1_rows); pd.DataFrame(results,columns=['model','population','metric','value','n']).drop_duplicates().to_csv(run/'joint_metrics.csv',index=False)
 primary=next(x for x in comps if x['comparison']=='M2_IND vs M2_D2'); d3=next((x for x in comps if x['comparison']=='M2_D2 vs M2_D3'),None)
 c1_primary=next(x for x in c1_rows if x['model']=='M2_D2' and x['population']=='multi')
 dep_gate=gate(primary); c1_ok=c1_primary['relative_difference']<=.02
 sensitivity={name:gate(next(x for x in comps if x['comparison']==name+'_IND vs '+name+'_D2')) for name in ['M2_restraint','M2_no2020','M2_expanded']}
 resall=next((r for r in residual_summary if r[0]=='M2' and r[1]=='all' and r[2]=='crash'),None); residual_ok=bool(resall is not None and resall[-2]>0)
 d3ok=gate(d3) if d3 else None
 if not dep_gate: category='STOP_OR_REFRAME'
 elif not residual_ok: category='REVIEW_RESIDUAL_EVIDENCE'
 elif not all(sensitivity.values()): category='RECONSIDER_SENSITIVITY'
 elif not c1_ok: category='REVIEW_ENGINEERING_UTILITY'
 elif d3 is not None and not fits['M2']['D3']['multistart_stable']: category='REVIEW_D3_OPTIMIZER_STABILITY'
 elif d3ok: category='STATISTICAL_HETEROGENEITY_REVIEW'
 else: category='STATISTICAL_BASELINE_REVIEW_BEFORE_NEURAL'
 decision={'dependence_gate':dep_gate,'residual_positive_crash_weighted_CI':residual_ok,'C1_point_noninferiority_screen':c1_ok,'D3_improvement_gate':d3ok,'D3_multistart_stable':fits['M2'].get('D3',{}).get('multistart_stable'),'sensitivity_dependence_gates':sensitivity,'decision':category,'neural_authorized':False,'notes':'No automatic deep-learning authorization. C1 screen is descriptive, not a formal noninferiority test. Sensitivity failures are review flags, not proof of absent dependence. D3 success suggests statistical heterogeneity; it does not prove neural benefit. Review residuals, sensitivity, calibration and numerical checks.'}
 decision['numerical_protocol_amendment']='recovery_1.1.1; original 2022 attempt invalid; fitted models unchanged'; save_json(run/'GO_NO_GO.json',decision); (run/'PILOT_SUMMARY.md').write_text('# Dependence pilot\n\n'+json.dumps(decision,indent=2)+'\n\nPrimary paired comparison:\n\n'+json.dumps(primary,indent=2)+'\n\nC1 comparison:\n\n'+json.dumps(c1_primary,indent=2)+'\n',encoding='utf8'); (run/'ERROR.txt').unlink(missing_ok=True); review_zip(run); log('DONE '+str(run))


def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source-run',type=Path,default=None); ap.add_argument('--output',type=Path,default=OUTPUT); args=ap.parse_args()
 base=args.output/'Phase_1_4_Dependence_Pilot'; source_run=(args.source_run or base/EXPECTED_ID).resolve()
 if not source_run.is_dir(): raise FileNotFoundError(f'Original run not found: {source_run}. Supply --source-run "full original run folder".')
 meta=json.loads((source_run/'run_metadata.json').read_text(encoding='utf8'))
 if not pathnorm.same(meta,EXPECTED): raise RuntimeError('Original run metadata differs from the uploaded failed run. No recovery attempted.')
 for name,digest in meta['code'].items():
  actual=sha(HERE/name)
  if actual!=digest and not (name=='FREEZE.md' and pathnorm.document_hash_equal(actual,digest)): raise RuntimeError(f'Original source hash mismatch: {name}')
 if platform.python_version()!=meta['python'] or any(version(k)!=v for k,v in meta['packages'].items()): raise RuntimeError('Use the same Python environment as the original run; do not upgrade dependencies.')
 if meta['years']!=list(range(2016,2023)): raise RuntimeError('Unexpected data scope')
 # Lock original run to prevent concurrent original execution. Outputs go into a separate sibling.
 lock=source_run/'RUNNING.lock'
 with lock.open('x') as f: f.write(str(os.getpid()))
 try:
  run=source_run.parent/(source_run.name+'_recovery_1_1_1'); run.mkdir(exist_ok=True)
  trigger=json.loads((source_run/'D3_trigger.json').read_text(encoding='utf8'))
  names=[f'{n}_{suffix}.pkl' for n,*_ in SPECS for suffix in ['model','calibration']]+['prep_2022.pkl']+[f'{n}_{k}.pkl' for n in ['M2','M2_restraint','M2_no2020','M2_expanded'] for k in ['D1','D2']]+(['M2_D3.pkl'] if trigger['ran'] else [])
  expected_reports=['run_metadata.json','preprocessing_counts.json','normalized_drift.csv','normalized_code_frequencies.csv','classification_crosstab.csv','calibration.json','feature_manifest.json','D3_trigger.json','dependence_parameters.json','marginal_calibration_2021.csv','quadrature_checks.json','GO_NO_GO.json','ERROR.txt']
  # Compare available original reports to the uploaded evidence before any evaluation.
  report_hashes=json.loads((HERE/'expected_report_hashes.json').read_text(encoding='utf8'))
  for name in expected_reports:
   if sha(source_run/name)!=report_hashes[name]: raise RuntimeError(f'Original report differs from uploaded failed run: {name}')
  fingerprints={n:sha(source_run/n) for n in names}
  recovery_meta={'version':RECOVERY_VERSION,'source_run':str(source_run),'original_metadata':meta,'original_report_sha256':report_hashes,'checkpoint_sha256':fingerprints,'code_sha256':{n:sha(HERE/n) for n in ['run_recovery.py','RECOVERY_AMENDMENT.md','expected_source_metadata.json','expected_report_hashes.json']},'quadrature_ladder':list(LADDER),'tolerances':QTOL,'training':False,'raw_data_access':False,'years_evaluated':[2022]}
  rp=run/'recovery_metadata.json'
  if rp.exists() and json.loads(rp.read_text(encoding='utf8'))!=recovery_meta: raise RuntimeError('Recovery fingerprints differ; refusing to reuse cached results')
  save_json(rp,recovery_meta)
  for n in expected_reports:
   dest='original_'+n if n in ['quadrature_checks.json','GO_NO_GO.json','ERROR.txt'] else n
   shutil.copy2(source_run/n,run/dest)
  shutil.copy2(HERE/'RECOVERY_AMENDMENT.md',run/'RECOVERY_AMENDMENT.md')
  original.STAGE_LOG=run/'stage_timings.jsonl'; original.BATCH_ELEMENTS=meta['batch_elements']; torch.set_num_threads(meta['threads']); device=meta['device']
  if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Original CUDA environment not available')
  original.gh=stable_gh
  # Explicitly disable all learning paths; even accidental calls fail closed.
  def blocked(*a,**kw): raise RuntimeError('Training/refitting is disabled in recovery')
  original.fit_cat=original.fit_dep=original.fit_dep_at_q=original.calibrate=original.preprocess=blocked
  try: recover(source_run,run,device)
  except Exception as exc:
   (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); save_json(run/'GO_NO_GO.json',{'decision':'INVALID_OR_INCOMPLETE','neural_authorized':False,'error':str(exc),'numerical_protocol_amendment':RECOVERY_VERSION}); review_zip(run); raise
 finally:
  original.STAGE_LOG=None; lock.unlink(missing_ok=True)

if __name__=='__main__': main()
