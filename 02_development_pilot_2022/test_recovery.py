"""Synthetic recovery test; no access to real source data."""
import tempfile
from pathlib import Path
import numpy as np
import torch
import run_recovery as r
import test_pilot as tp

def test():
 p=r.original; torch.set_num_threads(2); p.gh=r.stable_gh; p.BOOT=15
 n=93; b=((n,),np.array(['stress']),np.full((1,n),.03),np.array([[1]+[0]*(n-1)]),np.zeros((1,9)),np.zeros((1,1,4)))
 for k,fit in [('D1',{'theta':[.899691365278625]}),('D2',{'theta':[1.4774956569459552,.6280348646708116]})]:
  ev,checks=r.recover_quadrature([b],k,fit,'cpu',k); assert ev is not None and checks[-1]['passed']
  assert abs(sum(ev.iloc[0].distribution)-1)<1e-8
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp)/'input'; root.mkdir(); tp.fixture(root); source=Path(tmp)/'source'; source.mkdir(); out=Path(tmp)/'recovery'; out.mkdir()
  f,c,st,fr,cl=p.preprocess(root,2022); p.atomic_pickle(source/'prep_2022.pkl',(f,c,st,fr,cl)); ft,ct,*_=p.preprocess(root,2016)
  cb=p.CatBoostClassifier
  def small(**kw): kw.update(iterations=8,verbose=False,depth=3); return cb(**kw)
  p.CatBoostClassifier=small
  manifest={}; cal={}; params={}
  for name,kind,rest,no20,expanded in r.SPECS:
   m=p.fit_cat(ct if kind=='C1' else ft,kind,2,rest,no20,expanded); manifest[name]=m[1]; cal[name]=[0.,1.]
   p.atomic_pickle(source/f'{name}_model.pkl',m); p.atomic_pickle(source/f'{name}_calibration.pkl',(None,cal[name]))
  for name in ['M2','M2_restraint','M2_no2020','M2_expanded']:
   for k in ['D1','D2']+(['D3'] if name=='M2' else []):
    fit={'theta':[-1.]*({'D1':1,'D2':2,'D3':13}[k]),'kind':k,'q_fit':40,'q_eval':64,'quadrature_history':[{'passed':True}],'multistart_stable':True}
    params[name+'_'+k]=fit; p.atomic_pickle(source/f'{name}_{k}.pkl',fit)
  for n,obj in [('dependence_parameters',params),('calibration',cal),('feature_manifest',manifest),('D3_trigger',{'ran':True})]: p.save_json(source/f'{n}.json',obj)
  def blocked(*a,**kw): raise AssertionError('training invoked in recovery')
  p.fit_cat=p.fit_dep=p.fit_dep_at_q=p.calibrate=p.preprocess=blocked
  original_hashes={x.name:p.sha(x) for x in source.iterdir()}
  r.recover(source,out,'cpu',expected_complete=79); first=(out/'GO_NO_GO.json').read_bytes()
  assert (out/'REVIEW_RESULTS.zip').exists() and (out/'M2_D3_2022_recovery.pkl').exists()
  r.recover(source,out,'cpu',expected_complete=79); assert first==(out/'GO_NO_GO.json').read_bytes()
  assert original_hashes=={x.name:p.sha(x) for x in source.iterdir()}
 print('Synthetic recovery tests passed.')
if __name__=='__main__': test()
