"""Synthetic only; smoke reduces iterations and bootstrap draws."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import run_pilot as p

def fixture(root):
 rng=np.random.default_rng(111)
 for y in p.YEARS:
  d={t:[] for t in p.CORE}
  for i in range(80):
   crn=str(y*1000+i); n=2+(i%3==0); non=i%7==0; units=2 if non or i%3==0 else 1
   shared=rng.normal(); c={k:'1' for k in p.REQ['CRASH']}; c.update(CRN=crn,CRASH_YEAR=str(y),PERSON_COUNT=str(n),TOTAL_UNITS=str(units),COLLISION_TYPE=str(i%4+1),URBAN_RURAL=str(i%2+1)); d['CRASH'].append(c)
   for j in range(1,units+1):
    count=n-1 if units==2 and j==1 else (1 if units==2 else n)
    v={k:'1' for k in p.REQ['VEHICLE']}; v.update(CRN=crn,UNIT_NUM=str(j),PEOPLE_IN_UNIT=str(count),UNIT_TYPE='30' if non and j==2 else '1',NON_MOTORIST='0',MODEL_YR='2010'); d['VEHICLE'].append(v)
    for k in range(count):
     z={a:'1' for a in p.REQ['PERSON']}; z.update(CRN=crn,UNIT_NUM=str(j),PERSON_NUM=str(k+1),AGE=str(18+i%55),PERSON_TYPE='7' if non and j==2 else ('1' if k==0 else '2'),NON_MOTORIST='1' if non and j==2 else '0',SEAT_POSITION='01' if y<2021 else '1.0',INJ_SEVERITY='2' if shared+rng.normal()>.6 else '0',RESTRAINT_HELMET='04' if y<2018 else '21');
     if i==0 and k==0 and j==1: z['INJ_SEVERITY']='9'
     d['PERSON'].append(z)
   for j,speed in [(10,35),(20,45)]:
    z={a:'1' for a in p.REQ['ROADWAY']}; z.update(CRN=crn,RDWY_SEQ_NUM=str(j),SPEED_LIMIT=str(speed)); d['ROADWAY'].append(z)
  folder=root/f'Statewide_{y}'; folder.mkdir()
  for t,data in d.items(): pd.DataFrame(data).to_csv(folder/f'{t}_{y}.csv',index=False)

def main():
 torch.set_num_threads(1)
 x=pd.DataFrame({'CRN':['1']*3+['2']*2,'UNIT_NUM':['1','1','2','1','2'],'target':[1,0,1,0,0],'p':[.1,.2,.3,.2,.4],'motor':[True,True,False,True,True],'c_COLLISION_TYPE':['1']*5,'c_URBAN_RURAL':['1']*5,'c_units':[2]*5,'v_VEH_TYPE':['1']*5})
 b=p.build_patterns(x); e=p.evaluate(b,'IND',{},'cpu'); assert np.allclose(e.iloc[0].distribution,[.504,.398,.092,.006]); assert np.isclose(e.iloc[0].jnll,-np.log(.1*.8*.3)); assert np.allclose(e.marginal_mean_error,0,atol=1e-8)
 for kind,fit in [('D1',{'theta':[-.2]}),('D2',{'theta':[0.,0.]}),('D3',{'theta':[0.]*13})]:
  e=p.evaluate(b,kind,fit,'cpu'); assert e.marginal_person_error.max()<1e-6; assert e.marginal_mean_error.max()<1e-6; assert all(abs(sum(z)-1)<1e-8 for z in e.distribution)
 z=p.evaluate(p.build_patterns(x.iloc[[0]]),'D2',{'theta':[0.,1.]},'cpu'); assert np.allclose(z.iloc[0].distribution,[.9,.1],atol=1e-7)
 # High-scale 20-person rare event: confirm coarse resolution is detected,
 # and high resolution agrees on all distribution metrics (production tolerances).
 n=20; stress=( (n,), np.array(['stress']), np.full((1,n),.03), np.array([[1]+[0]*(n-1)]), np.zeros((1,9)), np.zeros((1,1,4)))
 fstress={'theta':[7.,7.]}; low=p.evaluate([stress],'D2',fstress,'cpu',q=20); hi=p.evaluate([stress],'D2',fstress,'cpu',q=192); mid=p.evaluate([stress],'D2',fstress,'cpu',q=160)
 assert not p.qpass(p.quadrature_compare(low,hi)), p.quadrature_compare(low,hi)
 assert p.qpass(p.quadrature_compare(mid,hi)), p.quadrature_compare(mid,hi)
 tc,tv=p.scales(torch.full((13,),100.,dtype=torch.float64),torch.full((3,9),100.,dtype=torch.float64),torch.full((3,2,4),100.,dtype=torch.float64),'D3'); assert float(tc.max())<=p.SCALE_MAX and float(tv.max())<=p.SCALE_MAX
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp)/'input'; root.mkdir(); fixture(root); out=Path(tmp)/'out'; out.mkdir()
  f,c,st,freq,cl=p.preprocess(root,2022); assert st['complete']==79; assert st['multi_complete']==79; assert st['road_sequence_counts']=={'10':80,'20':80}; assert f.loc[f.p_class.eq('nonmotor'),'motor'].sum()==0; assert f.p_SEAT_POSITION.eq('1').all(); assert f.road_range.eq(10).all(); assert f.target.isna().sum()==1; assert 'ctx_vehicle_age_mean' in f; assert 'x_grade' not in p.feature_cols(f,'M2'); assert 'x_grade' in p.feature_cols(f,'M2',True,True); assert 'p_restraint' not in p.feature_cols(f,'M2'); assert 'p_restraint' in p.feature_cols(f,'M2',True,True)
  try: p.source(root,2023,'CRASH'); raise AssertionError('protected year accepted')
  except ValueError: pass
  cb=p.CatBoostClassifier
  def small(**kw): kw.update(iterations=8,verbose=False,depth=3); return cb(**kw)
  p.CatBoostClassifier=small; p.BOOT=30; p.QLEVELS=(12,20,32,48,64); p.QFIT=12
  args=SimpleNamespace(root=root,threads=1)
  p.execute(out,args,'cpu'); assert (out/'REVIEW_RESULTS.zip').exists(); assert (out/'M2_expanded_D2.pkl').exists(); assert (out/'quadrature_checks.json').exists(); assert (out/'M2_calibration.pkl').exists(); assert (out/'GO_NO_GO.json').exists(); first=(out/'GO_NO_GO.json').read_bytes()
  p.execute(out,args,'cpu'); assert first==(out/'GO_NO_GO.json').read_bytes()
 print('All synthetic tests passed.')
if __name__=='__main__': main()
