from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_pilot as p
import run_step6 as a
import run_step5 as s
import classical as cl
import run_recovery as r
from test_pilot import fixture

def main():
 torch.set_num_threads(1); p.gh=r.stable_gh; p.BOOT=12; p.QLEVELS=(12,20,32,48,64); cl.FIT_LADDER=(12,20,32,48,64,96); r.LADDER=(32,48,64,96,128)
 z=pd.DataFrame({'CRN':['A','A','B'],'p':[.2,.3,.4],'target':[0,np.nan,1]}); b=a.group_bounds(z).set_index('CRN'); assert np.isclose(b.loc['A','ind'],.44) and b.loc['A','lower']==.3 and b.loc['A','upper']==.5 and b.loc['A','obs_lower']==0 and b.loc['A','obs_upper']==1
 f=pd.DataFrame({'CRN':['a','a','b','b'],'UNIT_NUM':['1','1','1','2'],'motor':[True,True,True,False],'target':[1.,0.,0.,1.]}); x=np.array([[1.,0.],[1.,1.],[1.,2.],[1.,3.]]); fun=cl.nested_objective(cl.pack(f,x),24); th=np.array([-.3,.1,-.4,-.8]); val,g=fun(th); delta=1e-5; fd=np.array([(fun(th+delta*v)[0]-fun(th-delta*v)[0])/(2*delta) for v in np.eye(len(th))]); assert np.allclose(fd,g,atol=2e-7), (fd,g)
 from scipy.stats import multivariate_normal
 rng=np.random.default_rng(5)
 for rho in [0.,.2,.55,.85]:
  zz=rng.normal(size=(6,2))*1.5; got=a.bvn_both(zz[:,0],zz[:,1],np.full(6,rho)); ref=[multivariate_normal(mean=[0,0],cov=[[1,rho],[rho,1]]).cdf(v) for v in zz]; assert np.allclose(got,ref,atol=2e-6),(rho,got,ref)
 g=pd.DataFrame({'a':[.1,.6,.3,.2],'b':[.2,.5,.3,.1]}); pc=a.pair_compare(g,pd.Series([0,1,0,0]),'a','b','t','all'); assert np.isclose(pc['NI_absolute_margin'],.01*np.mean((g.b-[0,1,0,0])**2)) and isinstance(pc['NI_upper_CI_below_margin'],bool)
 from scipy.special import log_ndtr
 v,_=fun(np.r_[th[:2],-30.,-30.]); assert np.isclose(v,-log_ndtr((2*f.target.to_numpy()-1)*(x@th[:2])).mean()+cl.RIDGE*.1**2/2,atol=1e-10)
 with TemporaryDirectory() as td:
  root=Path(td)/'raw'; root.mkdir(); fixture(root);
  for yr in a.YEARS:
   path=root/f'Statewide_{yr}'/f'PERSON_{yr}.csv'; df=pd.read_csv(path,dtype=str); mask=df.CRN.isin([str(yr*1000+i) for i in range(1,12)])&df.UNIT_NUM.eq('1')&df.PERSON_NUM.eq('1'); df.loc[mask,'INJ_SEVERITY']='9'; df.to_csv(path,index=False)
  source=Path(td)/'source'; source.mkdir(); st5=Path(td)/'step5'; st5.mkdir(); run=Path(td)/'run'; run.mkdir(); parts=[]
  for y in a.YEARS:
   f,c,st,fr,di=p.preprocess(root,y); p.atomic_pickle(source/f'prep_{y}.pkl',(f,c,st,fr,di)); parts.append((f,c))
  f=pd.concat([i[0] for i in parts[:6]],ignore_index=True); c=pd.concat([i[1] for i in parts[:6]],ignore_index=True); c21=parts[5][1]; ids=p.split_cal(c21); pd.DataFrame({'CRN':c21.CRN,'subset':np.where(c21.CRN.isin(ids),'calibration','dependence')}).to_csv(source/'split_2021.csv',index=False)
  Cat=p.CatBoostClassifier
  def small(**kw): kw.update(iterations=8,verbose=False,depth=3); return Cat(**kw)
  p.CatBoostClassifier=small
  for name,rest,expanded in [('M2',False,False),('M2_expanded',True,True),('C1',False,False)]:
   frame=c if name=='C1' else f; m=p.fit_cat(frame,'C1' if name=='C1' else 'M2',1,rest,False,expanded); pr,cal=p.get_predictions(m,frame,ids,'C1' if name=='C1' else 'M2'); p.atomic_pickle(source/f'{name}_model.pkl',m); p.atomic_pickle(source/f'{name}_calibration.pkl',(pr,cal))
   if name!='C1':
    b=p.build_patterns(pr[pr.complete&~pr.CRN.isin(ids)]); d1=p.fit_dep(b,'D1','cpu'); d2=p.fit_dep(b,'D2','cpu',d1['theta']); p.atomic_pickle(source/f'{name}_D1.pkl',d1); p.atomic_pickle(source/f'{name}_D2.pkl',d2)
  # Mock existing direct cache with a valid synthetic distribution.
  f22,c22=parts[-1]; z=a.frame(f22,p.cal_apply(p.pred(s.load(source/'M2_expanded_model.pkl'),f22),s.load(source/'M2_expanded_calibration.pkl')[1])); direct=p.evaluate(p.build_patterns(z[z.complete]),'IND',{},'cpu'); direct['p_c1']=direct.p_any; p.atomic_pickle(st5/'direct_eval.pkl',direct)
  a.MIN_CELL=5; p.STAGE_LOG=run/'stage_timings.jsonl'
  result=a.run_all(source,st5,run,1,strict=False,per_year=45); assert result['status']=='DEVELOPMENT_ANALYSES_COMPLETE'; assert (run/'observed_person_likelihood.json').exists(); assert (run/'IPW_sensitivity.json').exists(); assert (run/'coherence_checks.csv').exists(); assert (run/'classical_parameters.json').exists(); first=(run/'joint_scores.csv').read_bytes(); result2=a.run_all(source,st5,run,1,strict=False,per_year=45); assert result2==result and first==(run/'joint_scores.csv').read_bytes(); a.review_zip(run)
  # v1.1 outputs
  for name in ['crash_type_cells.csv','crash_type_rank_summary.csv','joint_pair_outputs.csv','noninferiority_vs_direct.json','fit_timings.csv']: assert (run/name).exists(), name
  ni=s.json_read(run/'noninferiority_vs_direct.json'); assert ni and all('NI_upper_CI_below_margin' in r and r['second'] in ('direct_crash','direct_count') for r in ni)
  coh=pd.read_csv(run/'coherence_checks.csv'); imp=coh[coh.model.str.startswith('impossible pair: D2 internal')]; assert len(imp) and (imp.impossible_count==0).all()
  jp=pd.read_csv(run/'joint_pair_outputs.csv'); assert set(jp.model)=={'IND','D1','D2'}; ind=jp[jp.model=='IND']; assert np.allclose(ind.predicted_conditional,ind.predicted_conditional)
  assert len(pd.read_csv(run/'crash_type_cells.csv'))>0
  # Reuse: a new run seeded from the first must recompute nothing and reproduce the scores exactly.
  meta={'years':list(a.YEARS),'source_hashes':{'x':'1'},'direct_eval_sha256':'d','sample_per_year':45,'packages':{},'version':'6ABC-1.0','code':{k:'h' for k in a.REUSE_SAME_CODE}}
  p.save_json(run/'run_metadata.json',meta); run2=Path(td)/'run2'; run2.mkdir(); a.reuse_previous(run,run2,dict(meta,version='6ABC-1.1')); man=s.json_read(run2/'reuse_manifest.json'); assert any(c['file']=='P2.pkl' for c in man['copied'])
  p.STAGE_LOG=run2/'stage_timings.jsonl'; result3=a.run_all(source,st5,run2,1,strict=False,per_year=45); assert result3==result and first==(run2/'joint_scores.csv').read_bytes()
  log=[s.json.loads(l) for l in (run2/'stage_timings.jsonl').read_text().splitlines()]; assert not [r for r in log if r['stage'] in ('P1.pkl','P2.pkl','matched_CB.pkl','matched_D1.pkl','matched_D2.pkl') and r['status']=='DONE'], 'reused fit was recomputed'
  try: a.reuse_previous(run,Path(td)/'run3',dict(meta,sample_per_year=46)); raise AssertionError('mismatched reuse accepted')
  except RuntimeError: pass
  p.STAGE_LOG=None
  try: a.get_year(source,2023,False); raise AssertionError('protected year accepted')
  except ValueError: pass
 print('STEP6_SYNTHETIC_PASS')
if __name__=='__main__': main()
