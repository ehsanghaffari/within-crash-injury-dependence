"""Synthetic end-to-end tests: no real data, reduced fitting/epochs/bootstraps."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import json
import run_pilot as p
import run_step5 as s
from test_pilot import fixture

def main():
 torch.set_num_threads(1); p.gh=s.stable_gh; p.BOOT=25; p.QLEVELS=(12,20,32,48,64); s.BATCH=32
 with TemporaryDirectory() as tmp:
  root=Path(tmp)/'raw'; root.mkdir(); fixture(root); source=Path(tmp)/'source'; source.mkdir(); run=Path(tmp)/'out'; run.mkdir()
  parts=[]
  for y in s.YEARS:
   f,c,st,fr,cl=p.preprocess(root,y); p.atomic_pickle(source/f'prep_{y}.pkl',(f,c,st,fr,cl)); parts.append((f,c))
  f=pd.concat([a[0] for a in parts[:6]],ignore_index=True); c=pd.concat([a[1] for a in parts[:6]],ignore_index=True)
  c21=parts[5][1]; ids=p.split_cal(c21); split=pd.DataFrame({'CRN':c21.CRN,'subset':np.where(c21.CRN.isin(ids),'calibration','dependence')}); split.to_csv(source/'split_2021.csv',index=False); s.verify_split(source/'split_2021.csv',c21,ids)
  # Both halves, duplicate IDs and missing rows must be rejected.
  for bad in [split.iloc[:-1],pd.concat([split,split.iloc[:1]]),split.assign(subset='calibration')]:
   bad.to_csv(source/'bad_split.csv',index=False)
   try: s.verify_split(source/'bad_split.csv',c21,ids); raise AssertionError('invalid split accepted')
   except RuntimeError: pass
  # Persistent file does not mean a held OS lock. A concurrent lock must fail.
  lock=run/'test.lock'; lock.write_text('stale')
  with s.run_lock(lock):
   try:
    with s.run_lock(lock): raise AssertionError('concurrent lock accepted')
   except RuntimeError: pass
  with s.run_lock(lock): pass
  assert p.feature_cols(f,'M2',True,True)==s.COLS
  cb=p.CatBoostClassifier
  def small(**kw): kw.update(iterations=8,verbose=False,depth=3); return cb(**kw)
  p.CatBoostClassifier=small; m=p.fit_cat(f,'M2',1,True,False,True); cal_ids=p.split_cal(c); pr,b=p.get_predictions(m,f,cal_ids,'M2');
  p.atomic_pickle(source/'M2_expanded_model.pkl',m); p.atomic_pickle(source/'M2_expanded_calibration.pkl',(pr,b));
  z=pr[pr.complete&~pr.CRN.isin(cal_ids)]; batch=p.build_patterns(z); d1=p.fit_dep(batch,'D1','cpu'); d2=p.fit_dep(batch,'D2','cpu',d1['theta']); p.atomic_pickle(source/'M2_expanded_D1.pkl',d1); p.atomic_pickle(source/'M2_expanded_D2.pkl',d2)
  enc=s.fit_encoder(source,False); data=s.Roster(*parts[0],enc); model=s.Net(enc,'hier').eval(); inputs= data.batch(np.array([0,1,2]),'cpu'); a=model(*inputs[:5]); assert len(a)==len(inputs[-1]);
  # Within-crash permutation invariance: remap row order, preserve group IDs.
  num,cat,ui,uc,ci=inputs[:5]; perm=torch.arange(len(num)-1,-1,-1); b0=model(num,cat,ui,uc,ci); b1=model(num[perm],cat[perm],ui[perm],uc,ci[perm]); assert torch.allclose(b0[perm],b1,atol=2e-6)
  # Identical weights: flat is independent of grouping, hierarchical is not.
  flat=s.Net(enc,'flat').eval(); flat.load_state_dict(model.state_dict()); assert sum(x.numel() for x in flat.parameters())==sum(x.numel() for x in model.parameters()); assert torch.allclose(flat(num,cat,ui,uc,ci),flat(num,cat,torch.arange(len(num)),ci,ci)); assert not torch.allclose(model(num,cat,ui,uc,ci),model(num,cat,torch.arange(len(num)),ci,ci),atol=1e-6)
  # Missing-value direct summary ignores missing rather than treating it as a mean observation.
  ff,cc=parts[0]; ff=ff.copy(); first=ff.CRN.iloc[0]; m=ff.CRN.eq(first); rr=ff.index[m]; ff.loc[rr,'p_age']=np.nan; ff.loc[rr[0],'p_age']=40.; rd=s.Roster(ff,cc,enc); xx,_=rd.direct(enc); k=enc['nums'].index('p_age'); ii=np.where(rd.crns==first)[0][0]; expected=(40-enc['mean'][k])/enc['std'][k]; assert np.isclose(xx.iloc[ii][f'num{k}_mean'],expected,atol=1e-5); assert np.isclose(xx.iloc[ii][f'num{k}_missing_fraction'],1-1/len(rr)); assert np.isclose(xx.iloc[ii][f'num{k}_min'],expected,atol=1e-5)
  # Calibration must have both classes.
  try: s.checked_calibrate([.1,.2],[0,0]); raise AssertionError('single-class calibration accepted')
  except RuntimeError: pass
  # Hazard rows: count support and no outcome columns in predictors.
  x=pd.DataFrame({'feature':[10.,20.]}); a,b=s.hazard_rows(x,np.array([3,2]),np.array([1,2])); assert b.tolist()==[1,0,1,1]; assert a.threshold.tolist()==[1,2,1,2]
  result=s.run_all(source,run,'cpu',1,strict=False,epochs=1,seeds=(61723,61724,61725),iterations=8); assert (run/'metrics.csv').exists(); assert result['final_validation_started']==False
  # Verify real mid-training epoch continuation against uninterrupted CPU training.
  full=run/'full_epochs'; resumed=run/'resumed_epochs'; full.mkdir(); resumed.mkdir()
  mfull,_,_=s.train_neural([data],enc,'hier',61723,full,'cpu',epochs=2,batch_size=32); s.train_neural([data],enc,'hier',61723,resumed,'cpu',epochs=1,batch_size=32); mresume,_,_=s.train_neural([data],enc,'hier',61723,resumed,'cpu',epochs=2,batch_size=32)
  assert all(torch.equal(a,b) for a,b in zip(mfull.state_dict().values(),mresume.state_dict().values()))
  # Verify epoch checkpoint restart and deterministic decision from same data.
  result2=s.run_all(source,run,'cpu',1,strict=False,epochs=1,seeds=(61723,61724,61725),iterations=8); assert result==result2
  s.review_zip(run); assert (run/'REVIEW_RESULTS.zip').is_file(); assert len(json.loads((run/'seed_comparisons.json').read_text()))==3; assert (run/'dependence_scale_summary.json').is_file(); assert (run/'count_calibration.csv').is_file(); assert (run/'direct_C1.pkl').is_file() and (run/'direct_hazard.pkl').is_file(); assert (run/'marginal_comparisons.json').is_file()
  try: s.get_year(source,2023,False); raise AssertionError('protected year accepted')
  except ValueError: pass
 print('STEP5_SYNTHETIC_PASS')
if __name__=='__main__': main()
