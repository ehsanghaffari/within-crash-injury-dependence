"""PennDOT dependence pilot 1.1. 2016-2022 only. See FREEZE.md."""
from __future__ import annotations
import argparse, hashlib, json, os, pickle, sys, time, platform, gc, traceback
import psutil
from pathlib import Path
from collections import defaultdict
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri, logsumexp
from scipy.optimize import minimize
from catboost import CatBoostClassifier
import torch
from audit_source import source, read, schema, clean, integer, key, KEYS, CORE, YEARS, ROOT, OUTPUT

VERSION='1.1.0'; SEED=61723; EPS=1e-7; QFIT=40; QEVAL=64; BOOT=2000
QLEVELS=(40,64,96,128,160,192); SCALE_MAX=2.0; BATCH_ELEMENTS=500000
# Fixed, deliberately small relative to the 1% scientific gate.
QTOL={'mean_abs_nll':0.0002,'relative_abs_nll':0.001,'max_abs_nll':0.02,'mean_abs_rps':0.0001,'relative_abs_rps':0.001,'max_abs_rps':0.005,'max_any':0.001,'max_multiple':0.001,'max_tv':0.002,'max_mean_error':0.002,'max_person_error':0.0005,'max_abs_objective_diff':0.0002,'max_projected_gradient':0.00002}
STAGE_LOG=None; PROC=psutil.Process()
CATS_C='CRASH_MONTH DAY_OF_WEEK HOUR_OF_DAY ILLUMINATION WEATHER1 COLLISION_TYPE URBAN_RURAL LOCATION_TYPE RELATION_TO_ROAD TCD_TYPE TCD_FUNC_CD WORK_ZONE_IND'.split()
CATS_P='SEX PERSON_TYPE SEAT_POSITION'.split()
CATS_V='UNIT_TYPE VEH_TYPE BODY_TYPE COMM_VEH_IND SPECIAL_USAGE'.split()
EXP_V='GRADE RDWY_ALIGNMENT VEH_MOVEMENT TRAVEL_SPD IMPACT_POINT'.split()
REQ={'CRASH':['CRN','CRASH_YEAR','PERSON_COUNT','TOTAL_UNITS']+CATS_C,'PERSON':['CRN','UNIT_NUM','PERSON_NUM','INJ_SEVERITY','AGE','NON_MOTORIST','RESTRAINT_HELMET']+CATS_P,'VEHICLE':['CRN','UNIT_NUM','PEOPLE_IN_UNIT','MODEL_YR','NON_MOTORIST']+CATS_V+EXP_V,'ROADWAY':['CRN','RDWY_SEQ_NUM','SPEED_LIMIT','LANE_COUNT','ACCESS_CTRL','ROAD_OWNER']}
MOTOR={1,2,3,5,6}; NONMOTOR={11,30,31,32,33}; KNOWN={0,1,2,3,4}

def log(s): print(s,flush=True)
def rss_mb(): return round(PROC.memory_info().rss/2**20,1)
def stage_record(name,start,status):
 row={'stage':name,'status':status,'elapsed_seconds':round(time.perf_counter()-start,3),'rss_mib':rss_mb()}
 log(f"{name}: {status}, {row['elapsed_seconds']} s, RSS {row['rss_mib']} MiB")
 if STAGE_LOG is not None:
  with STAGE_LOG.open('a',encoding='utf8') as f: f.write(json.dumps(row)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()
def atomic_pickle(path,obj):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f: pickle.dump(obj,f,protocol=5); f.flush(); os.fsync(f.fileno())
 os.replace(tmp,path)
def save_json(path,obj):
 tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8'); os.replace(tmp,path)
def cache(path,fn):
 start=time.perf_counter()
 try:
  if path.exists():
   with path.open('rb') as f: obj=pickle.load(f)
   stage_record(path.name,start,'RESUME'); return obj
  log('RUN '+path.name); obj=fn(); atomic_pickle(path,obj); stage_record(path.name,start,'DONE'); return obj
 except Exception:
  stage_record(path.name,start,'FAILED'); raise

def norm(s):
 s=clean(s); numeric=s.str.fullmatch(r'[0-9]+(?:\.0+)?',na=False)
 return s.mask(numeric,key(s)).fillna('<MISSING>').astype(str)
def num(s,lo,hi):
 x=pd.to_numeric(clean(s),errors='coerce').astype(float); return x.where(x.between(lo,hi))
def restr(s):
 x=norm(s); return x.replace({str(k):'child_restraint' for k in [4,21,22,23,24]})
def expanded_unit(v):
 # 2023 dictionary: alignment 2 expired in 2020; collapse all curves.
 # Movement 5/7 expired; pool 5/7/18/19 as a deliberately coarse transition group.
 # Estimated speed/initial impact are retrospective, sensitivity ONLY; not dispatch inputs.
 out=pd.DataFrame(index=v.index)
 out['x_grade']=norm(v.GRADE).where(norm(v.GRADE).isin(['1','2','3','4','5']),'<UNKNOWN>')
 out['x_alignment']=norm(v.RDWY_ALIGNMENT).map({'1':'straight','2':'curve','3':'curve','4':'curve'}).fillna('<UNKNOWN>')
 mov=norm(v.VEH_MOVEMENT); valid=[str(i) for i in range(1,20)]+['98']; out['x_movement']=mov.where(mov.isin(valid),'<UNKNOWN>').replace({str(i):'transition' for i in [5,7,18,19]})
 imp=norm(v.IMPACT_POINT); out['x_initial_impact']=imp.where(imp.isin([str(i) for i in range(16)]),'<UNKNOWN>')
 out['x_travel_speed']=num(v.TRAVEL_SPD,0,150) # provisional plausibility screen, mph; not an official range
 return out

def preprocess(root,y):
 d={}; freq=[]; diag=[]
 for t in CORE:
  src=source(root,y,t)
  if src is None: raise FileNotFoundError(f'{y} {t}')
  cols=schema(src); missing=set(REQ[t])-set(cols)
  if missing: raise ValueError(f'{y} {t} missing {missing}')
  x,_=read(src,usecols=lambda c:c.strip().upper() in REQ[t]); x.columns=x.columns.str.strip().str.upper()
  if t=='CRASH' and not integer(x.CRASH_YEAR).eq(y).fillna(False).all(): raise ValueError('wrong year')
  for c in set(REQ[t])-set(KEYS[t]):
   for k,n in norm(x[c]).value_counts().items(): freq.append((y,t,c,k,int(n)))
  for k in KEYS[t]: x[k]=key(x[k])
  bad=x[KEYS[t]].isna().any(axis=1)|x[KEYS[t]].eq('0').fillna(False).any(axis=1)
  dup=x.duplicated(KEYS[t],keep=False)&~bad
  # Actual Phase 0 had no key/link defects. Fail closed if inputs changed.
  if (bad|dup).any(): raise ValueError(f'{y} {t} invalid or duplicate keys; rerun audit')
  d[t]=x
 c,p,v,r=[d[t] for t in CORE]
 for t,x in [('PERSON',p),('VEHICLE',v),('ROADWAY',r)]:
  if not x.CRN.isin(c.CRN).all(): raise ValueError(f'{y} orphan {t}')
 v['expected']=integer(v.PEOPLE_IN_UNIT); counts=p.groupby(['CRN','UNIT_NUM']).size().rename('observed')
 v=v.join(counts,on=['CRN','UNIT_NUM']); v['observed']=v.observed.fillna(0).astype(int)
 v['unit_ok']=v.expected.notna()&v.expected.eq(v.observed).fillna(False)
 p=p.merge(v[['CRN','UNIT_NUM']+CATS_V+EXP_V+['MODEL_YR','NON_MOTORIST','observed']].rename(columns={'NON_MOTORIST':'unit_flag'}),on=['CRN','UNIT_NUM'],how='left',validate='many_to_one',indicator=True)
 if not p._merge.eq('both').all(): raise ValueError(f'{y} unmatched person')
 p=p.drop(columns='_merge'); inj=integer(p.INJ_SEVERITY); p['target']=np.where(inj.isin(KNOWN),inj.isin([1,2]).astype(float),np.nan); p['prior']=inj.eq(5).fillna(False)
 role=integer(p.PERSON_TYPE); unit=integer(p.UNIT_TYPE); pf=integer(p.NON_MOTORIST)
 # Vehicle NON_MOTORIST has inconsistent dictionary semantics; audit only.
 p['motor']=unit.isin(MOTOR)&role.isin([1,2])&pf.eq(0).fillna(False)
 p['nonmotor']=unit.isin(NONMOTOR)&role.isin([4,5,7])&pf.eq(1).fillna(False)
 p['class_status']=np.select([p.motor.to_numpy(bool),p.nonmotor.to_numpy(bool)],['motor','nonmotor'],default='unresolved')
 for row,n in p.assign(role=norm(p.PERSON_TYPE),unit=norm(p.UNIT_TYPE),pf=norm(p.NON_MOTORIST),vf=norm(p.unit_flag)).groupby(['role','unit','pf','vf','class_status']).size().items(): diag.append((y,*row,int(n)))
 pg=p.groupby('CRN').agg(n_people=('PERSON_NUM','size'),n_known=('target','count'),n_ka=('target','sum'),prior=('prior','any'))
 vg=v.groupby('CRN').agg(n_units=('UNIT_NUM','size'),unit_ok=('unit_ok','all'))
 a=c.set_index('CRN').join(pg).join(vg); a['verified']=a.n_people.gt(0)&a.n_units.gt(0)&integer(a.PERSON_COUNT).eq(a.n_people).fillna(False)&integer(a.TOTAL_UNITS).eq(a.n_units).fillna(False)&a.unit_ok.fillna(False).astype(bool)
 a['complete']=a.verified&a.n_known.eq(a.n_people)&~a.prior.fillna(True).astype(bool)
 stats={'year':y,'raw_crashes':len(a),'verified':int(a.verified.sum()),'complete':int(a.complete.sum()),'multi_complete':int((a.complete&a.n_people.ge(2)).sum()),'multi_KA_complete':int((a.complete&a.n_ka.ge(2)).sum()),'unresolved_persons':int(p.class_status.eq('unresolved').sum())}
 a=a[a.verified&~a.prior.fillna(True).astype(bool)].copy(); p=p[p.CRN.isin(a.index)].copy(); v=v[v.CRN.isin(a.index)].copy(); r=r[r.CRN.isin(a.index)].copy()
 # Fixed whitelist; no year, location IDs, agency, outcomes, post-event response.
 cf=pd.DataFrame(index=a.index)
 for col in CATS_C: cf['c_'+col]=norm(a[col])
 cf['c_people']=a.n_people.astype(float); cf['c_units']=a.n_units.astype(float)
 # Aggregate all valid road rows, not sequence 1. No vehicle-to-road assignment.
 r['speed']=num(r.SPEED_LIMIT,5,85); rg=r.groupby('CRN').speed.agg(['min','max','count','size']); rg['range']=rg['max']-rg['min']; rg['missing']=rg['size']-rg['count']; rg=rg.rename(columns=lambda x:'road_'+x)
 cf=cf.join(rg); cf['road_size']=cf.road_size.fillna(0); cf['road_count']=cf.road_count.fillna(0); cf['road_missing']=cf.road_missing.fillna(0)
 stats['road_sequence_counts']={str(k):int(n) for k,n in norm(r.RDWY_SEQ_NUM).value_counts().items()}
 # Person features, including all people in context, regardless of label.
 f=pd.DataFrame({'CRN':p.CRN,'UNIT_NUM':p.UNIT_NUM,'PERSON_NUM':p.PERSON_NUM,'target':p.target,'motor':p.motor.astype(bool),'class_status':p.class_status,'complete':p.CRN.map(a.complete).astype(bool),'year':y})
 for col in CATS_P: f['p_'+col]=norm(p[col])
 for col in CATS_V: f['v_'+col]=norm(p[col])
 f['p_age']=num(p.AGE,0,110); f['v_age']=y-num(p.MODEL_YR,1900,y+1); f['v_occupancy']=p.observed.astype(float); f['p_restraint']=restr(p.RESTRAINT_HELMET)
 f['p_class']=p.class_status.astype(str)
 f=f.join(expanded_unit(p))
 # Crash context aggregate from all roster people and all units, not just labeled rows.
 ctx=pd.DataFrame(index=a.index)
 for name,series,group in [('age',f.p_age,f.CRN),('person_weighted_vehicle_age',f.v_age,f.CRN),('vehicle_age',y-num(v.MODEL_YR,1900,y+1),v.CRN)]:
  g=series.groupby(group).agg(['min','max','mean','count']); g.columns=['ctx_'+name+'_'+k for k in g.columns]; ctx=ctx.join(g)
 # Expanded sensitivity: summaries from all unit rows, not replicated per occupant.
 vx=expanded_unit(v)
 for col,levels in [('x_grade',['1','2','3','4','5']),('x_alignment',['straight','curve']),('x_movement',['1','2','3','4','6','8','9','10','11','12','13','14','15','16','17','98','transition']),('x_initial_impact',[str(i) for i in range(16)])]:
  for lev in levels+['<UNKNOWN>']: ctx['xctx_'+col+'_'+lev]=vx[col].eq(lev).groupby(v.CRN).sum()
 g=vx.x_travel_speed.groupby(v.CRN).agg(['min','max','mean','count']); g.columns=['xctx_speed_'+k for k in g.columns]; ctx=ctx.join(g)
 # Roadway lane count as a coarse aggregate, not vehicle assignment; state-road access code audit only.
 lanes=num(r.LANE_COUNT,1,30); g=lanes.groupby(r.CRN).agg(['min','max','mean','count']); g.columns=['xctx_lanes_'+k for k in g.columns]; ctx=ctx.join(g)
 for name,values,levels in [('role',f.p_PERSON_TYPE,['1','2','4','5','7','8','9']),('class',f.p_class,['motor','nonmotor','unresolved']),('sex',f.p_SEX,['1','2','M','F']),('seat',f.p_SEAT_POSITION,['1','2','3','4','5','6','7','8','9'])]:
  for lev in levels: ctx['ctx_'+name+'_'+lev]=values.eq(lev).groupby(f.CRN).sum()
 for col,levels in [('UNIT_TYPE',['1','2','3','5','6','11','21','30','31','32','33','51']),('VEH_TYPE',[str(i) for i in range(1,26)]),('BODY_TYPE',[]),('COMM_VEH_IND',['Y','N','U']),('SPECIAL_USAGE',[])]:
  vv=norm(v[col]);
  for lev in levels: ctx['ctx_unit_'+col+'_'+lev]=vv.eq(lev).groupby(v.CRN).sum()
  ctx['ctx_unit_'+col+'_distinct']=vv.groupby(v.CRN).nunique()
 vg2=v.groupby('CRN')['observed'].agg(['max','mean']); vg2.columns=['ctx_unit_occupancy_'+i for i in vg2.columns]; ctx=ctx.join(vg2)
 # Additional unit-level context, only for M2; exclude restraint aggregates in primary.
 unitctx=f.groupby(['CRN','UNIT_NUM']).p_age.agg(['min','max','mean','count']); unitctx.columns=['uctx_age_'+k for k in unitctx.columns]
 f=f.join(unitctx,on=['CRN','UNIT_NUM']).join(cf,on='CRN').join(ctx,on='CRN')
 # Direct crash model receives full crash context + all-person/vehicle aggregates.
 crash=cf.join(ctx); crash['target']=(a.n_ka>0).astype(int); crash['complete']=a.complete; crash['year']=y; crash=crash.reset_index()
 for k in f.select_dtypes(include=['string','object']).columns: f[k]=f[k].astype(str)
 for k in crash.select_dtypes(include=['string','object']).columns: crash[k]=crash[k].astype(str)
 # Compact numeric feature storage only; outcome and key columns unchanged.
 for frame in (f,crash):
  numeric=[k for k in frame if k.startswith(('p_','v_','c_','road_','ctx_','uctx_','x_','xctx_')) and pd.api.types.is_numeric_dtype(frame[k])]
  for k in numeric: frame[k]=frame[k].astype(np.float32)
 return f,crash,stats,pd.DataFrame(freq,columns=['year','table','field','code','n']),pd.DataFrame(diag,columns=['year','role','unit','person_flag','vehicle_flag','classification','n'])

def feature_cols(df,kind,restraint=False,expanded=False):
 if kind=='C1': return [c for c in df if c.startswith(('c_','road_','ctx_'))]
 prefixes=('p_','v_','c_','road_') if kind=='M1' else ('p_','v_','c_','road_','ctx_','uctx_')
 if expanded: prefixes+=('x_','xctx_')
 return [c for c in df if c.startswith(prefixes) and (restraint or c!='p_restraint')]
def fit_cat(df,kind,threads,restraint=False,no2020=False,expanded=False):
 cols=feature_cols(df,kind,restraint,expanded); train=df.year.le(2020)&df.target.notna()
 if kind=='C1': train &= df.complete
 if no2020: train &= df.year.ne(2020)
 x=df.loc[train,cols]; y=df.loc[train,'target'].astype(int); cats=[c for c in cols if pd.api.types.is_object_dtype(x[c]) or pd.api.types.is_string_dtype(x[c])]
 if y.nunique()!=2: raise ValueError('training target single class')
 m=CatBoostClassifier(iterations=600,depth=7,learning_rate=.08,l2_leaf_reg=5,loss_function='Logloss',random_seed=SEED,thread_count=threads,allow_writing_files=False,verbose=100,task_type='CPU')
 m.fit(x,y,cat_features=cats); return m,cols

def calibrate(raw,y):
 z=logit(np.clip(raw,EPS,1-EPS)); y=np.asarray(y,float)
 def objective(b):
  q=b[0]+b[1]*z; return np.logaddexp(0,q).sum()-np.dot(y,q),np.array([(expit(q)-y).sum(),np.dot(expit(q)-y,z)])
 result=minimize(objective,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(-10,10),(.01,10)])
 if not result.success: raise RuntimeError('calibration failed: '+result.message)
 return result.x

def pred(model,df):
 m,cols=model; return m.predict_proba(df[cols])[:,1]
def cal_apply(p,b): return np.clip(expit(b[0]+b[1]*logit(np.clip(p,EPS,1-EPS))),EPS,1-EPS)

def split_cal(crash):
 ids=sorted(crash.loc[crash.year.eq(2021),'CRN'].astype(str).unique()); rng=np.random.default_rng(SEED); rng.shuffle(ids); return set(ids[:len(ids)//2])

def get_predictions(model,df,cal_ids,kind):
 eligible=df.year.eq(2021)&df.CRN.isin(cal_ids)&df.target.notna()&df.complete
 if not eligible.any(): raise ValueError('empty calibration')
 b=calibrate(pred(model,df.loc[eligible]),df.loc[eligible,'target']); e=df.year.ge(2021)
 x=df.loc[e]; keep=['CRN','year','target','complete'] if kind=='C1' else ['CRN','UNIT_NUM','PERSON_NUM','year','target','complete','motor','c_COLLISION_TYPE','c_URBAN_RURAL','c_units','v_VEH_TYPE']; out=x[keep].copy(); out['p']=cal_apply(pred(model,x),b); return out,b.tolist()

# Group patterns, variable rosters without truncation. Positive group sizes = confirmed motor occupants sharing a unit; negative singleton = crash-only.
def build_patterns(df):
 patterns=defaultdict(list)
 # Sort once, then use contiguous arrays. Nonmotor/unresolved persons get separate crash-only groups.
 df=df.sort_values(['CRN','UNIT_NUM','PERSON_NUM'] if 'PERSON_NUM' in df else ['CRN','UNIT_NUM']).reset_index(drop=True)
 ids=df.CRN.to_numpy(str); units=df.UNIT_NUM.to_numpy(str); ps=df.p.to_numpy(float); ys=df.target.to_numpy(float); motors=df.motor.to_numpy(bool)
 coll=df.c_COLLISION_TYPE.to_numpy(str); rural=df.c_URBAN_RURAL.to_numpy(str); nu=df.c_units.to_numpy(float); vt=df.v_VEH_TYPE.to_numpy(str)
 if not np.isfinite(ys).all(): raise ValueError('incomplete outcome in joint evaluation')
 cuts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
 for lo,hi in zip(cuts[:-1],cuts[1:]):
  groups=defaultdict(list); other=[]
  for i in range(lo,hi):
   if motors[i]: groups[units[i]].append(i)
   else: other.append((-1,[i]))
  gs=sorted(other+[(len(g),g) for g in groups.values()],key=lambda x:x[0]); shape=tuple(k for k,_ in gs); order=[i for _,g in gs for i in g]
  xc=[1.,np.log1p(hi-lo)/3.,np.log1p(nu[lo])/3.,float(rural[lo]=='1'),float(rural[lo] not in ['1','2'])]+[float(coll[lo]==str(i)) for i in range(1,5)]
  xv=np.array([[1.,np.log1p(abs(k))/3.,float(vt[g[0]]=='2'),float(vt[g[0]] in ['3','5'])] for k,g in gs])
  patterns[shape].append((ids[lo],ps[order],ys[order],np.array(xc),xv))
 result=[]
 for shape,rows in patterns.items():
  # bound per-batch quadrature memory by largest vehicle occupancy
  batch_size=max(1,min(256,1000000//(60*60*max(abs(k) for k in shape))))
  for start in range(0,len(rows),batch_size):
   part=rows[start:start+batch_size]; ids,ps,ys,xc,xv=zip(*part); result.append((shape,np.asarray(ids),np.stack(ps),np.stack(ys),np.stack(xc),np.stack(xv)))
 return result

def gh(q,device):
 nodes,weights=np.polynomial.hermite.hermgauss(q); return torch.tensor(nodes*np.sqrt(2),dtype=torch.float64,device=device),torch.tensor(np.log(weights/np.sqrt(np.pi)),dtype=torch.float64,device=device)
def tensor(x,device): return torch.as_tensor(x,dtype=torch.float64,device=device)

def scales(theta,xc,xv,kind):
 b=len(xc); g=xv.shape[1]
 if kind=='IND': return torch.zeros(b,dtype=xc.dtype,device=xc.device),torch.zeros((b,g),dtype=xc.dtype,device=xc.device)
 if kind=='D3': return SCALE_MAX*torch.sigmoid(xc@theta[:9]),SCALE_MAX*torch.sigmoid(xv@theta[9:])
 tc=(SCALE_MAX*torch.sigmoid(theta[0])).expand(b)
 tv=(SCALE_MAX*torch.sigmoid(theta[1])).expand(b,g) if kind=='D2' else torch.zeros((b,g),dtype=xc.dtype,device=xc.device)
 return tc,tv

def conditional(theta,batch,kind,quadrature,device,counts=False):
 shape,ids,ps,ys,xc,xv=batch; nodes,lw=quadrature; q=len(nodes); b=len(ps)
 tc,tv=scales(theta,tensor(xc,device),tensor(xv,device),kind); z=tensor(ndtri(np.clip(ps,EPS,1-EPS)),device); y=tensor(ys,device)
 base=tc[:,None]*nodes[None,:]; logj=torch.zeros_like(base); poly=torch.ones((b,q,1),dtype=torch.float64,device=device) if counts else None; off=0; marginal=[]
 for j,k in enumerate(shape):
  n=abs(k); v=tv[:,j] if k>0 else torch.zeros_like(tc); a=z[:,off:off+n]*torch.sqrt(1+tc.square()+v.square())[:,None]; yy=y[:,off:off+n]
  if n==1 or kind in ('IND','D1'):
   # analytic integration of a singleton's vehicle effect; D1 has v=0.
   zz=(a[:,None,:]+base[:,:,None])/torch.sqrt(1+v.square())[:,None,None]
   lp=torch.special.log_ndtr(zz); ln=torch.special.log_ndtr(-zz); logj=logj+torch.where(yy[:,None,:]>0,lp,ln).sum(-1)
   if counts:
    pr=torch.special.ndtr(zz); marginal.append((pr*lw.exp()[None,:,None]).sum(1)); gp=torch.ones((b,q,1),dtype=torch.float64,device=device)
    for i in range(n):
     t=pr[:,:,i,None]; gp=torch.nn.functional.pad(gp*(1-t),(0,1))+torch.nn.functional.pad(gp*t,(1,0))
  else:
   zz=a[:,None,None,:]+base[:,:,None,None]+v[:,None,None,None]*nodes[None,None,:,None]
   lp=torch.special.log_ndtr(zz); ln=torch.special.log_ndtr(-zz); group=torch.where(yy[:,None,None,:]>0,lp,ln).sum(-1)
   logj=logj+torch.logsumexp(group+lw[None,None,:],dim=2)
   if counts:
    pr=torch.special.ndtr(zz); marginal.append((pr*lw.exp()[None,None,:,None]*lw.exp()[None,:,None,None]).sum((1,2))); gp0=torch.ones((b,q,q,1),dtype=torch.float64,device=device)
    for i in range(n):
     t=pr[:,:,:,i,None]; gp0=torch.nn.functional.pad(gp0*(1-t),(0,1))+torch.nn.functional.pad(gp0*t,(1,0))
    gp=(gp0*lw.exp()[None,None,:,None]).sum(2)
  if counts:
   new=torch.zeros((b,q,poly.shape[-1]+n),dtype=torch.float64,device=device)
   for i in range(n+1): new[:,:,i:i+poly.shape[-1]]+=poly*gp[:,:,i,None]
   poly=new
  off+=n
 ll=torch.logsumexp(logj+lw[None,:],dim=1)
 if counts: return ll,(poly*lw.exp()[None,:,None]).sum(1),torch.cat(marginal,dim=1)
 return ll

def rebatch(batches,q,kind):
 for batch in batches:
  shape,*arrays=batch; largest=max(abs(k) for k in shape)
  # q^2 * occupancy bounds the nested polynomial/likelihood working arrays.
  factor=q*q if kind in ('D2','D3') and largest>1 else q
  step=max(1,min(256,BATCH_ELEMENTS//max(1,factor*largest)))
  for i in range(0,len(arrays[0]),step): yield (shape,*(x[i:i+step] for x in arrays))

def fit_bounds(kind):
 dims={'D1':1,'D2':2,'D3':13}[kind]
 return [(-9.,7.)]*dims if kind!='D3' else [(-9.,7.)]+[(-1.5,1.5)]*8+[(-9.,7.)]+[(-1.5,1.5)]*3

def objective(batches,kind,device,q):
 n=sum(len(b[1]) for b in batches); quad=gh(q,device); penalty=1e-4 if kind=='D3' else 0.
 def fun(x):
  theta=tensor(x,device).requires_grad_(True); val=0.
  for batch in rebatch(batches,q,kind):
   loss=-conditional(theta,batch,kind,quad,device).sum()/n; loss.backward(); val+=float(loss.detach().cpu())
  if penalty:
   reg=penalty*(theta[1:9].square().sum()+theta[10:].square().sum()); reg.backward(); val+=float(reg.detach().cpu())
  grad=theta.grad.detach().cpu().numpy().copy()
  if not np.isfinite(val) or not np.isfinite(grad).all(): raise RuntimeError('nonfinite likelihood/gradient')
  return val,grad
 return fun

def projected_grad(x,grad,bounds):
 return float(np.max(np.abs(np.asarray(x)-np.clip(np.asarray(x)-grad,*np.asarray(bounds).T))))

def fit_dep_at_q(batches,kind,device,q,initial,previous=None):
 dims={'D1':1,'D2':2,'D3':13}[kind]; bounds=fit_bounds(kind)
 if previous is not None: x0=np.asarray(previous,float)
 elif kind=='D3': x0=np.r_[initial[0],np.zeros(8),initial[1],np.zeros(3)]
 else:
  x0=np.full(dims,-1.5)
  if kind=='D2' and initial is not None: x0[0]=initial[0]
 starts=[x0]
 if kind=='D3':
  perturb=np.r_[.75,np.resize([.2,-.2],8),-.75,[.2,-.2,.2]]; starts += [np.clip(x0+perturb,*np.asarray(bounds).T),np.clip(x0-perturb,*np.asarray(bounds).T)]
 else: starts += [np.full(dims,-.25)] if previous is None else []
 fun=objective(batches,kind,device,q); runs=[]; best=None
 for i,start in enumerate(starts):
  calls=0
  def logged(x):
   nonlocal calls
   val,grad=fun(x); calls+=1; log(f'{kind} q={q} start={i+1} eval={calls} objective={val:.9f} RSS={rss_mb()} MiB'); return val,grad
  res=minimize(logged,start,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':180,'ftol':1e-11,'gtol':1e-7,'maxls':30})
  pg=projected_grad(res.x,res.jac,bounds); good=bool(res.success and pg<=QTOL['max_projected_gradient'])
  runs.append({'start':i+1,'objective':float(res.fun),'converged':good,'projected_gradient':pg,'iterations':int(res.nit),'message':str(res.message),'theta':res.x.tolist()})
  if good and (best is None or res.fun<best.fun): best=res
 if best is None: raise RuntimeError(f'{kind} all starts failed at q={q}: {runs}')
 good_runs=[r for r in runs if r['converged']]; spread=max(r['objective'] for r in good_runs)-min(r['objective'] for r in good_runs)
 return {'kind':kind,'theta':best.x.tolist(),'objective':float(best.fun),'iterations':int(best.nit),'n':sum(len(b[1]) for b in batches),'converged':True,'starts':runs,'successful_starts':len(good_runs),'objective_spread_successful_starts':float(spread),'multistart_stable':bool(len(good_runs)>=2 and spread<=0.0001) if kind=='D3' else None,'bound_indices':[i for i,(v,(lo,hi)) in enumerate(zip(best.x,bounds)) if min(v-lo,hi-v)<1e-4]}

def evaluate(batches,kind,fit,device,q=None):
 q=1 if kind=='IND' else int(q if q is not None else fit.get('q_eval',QEVAL)); quad=gh(q,device); theta=tensor(fit.get('theta',[]),device); rows=[]
 with torch.no_grad():
  for batch in rebatch(batches,q,kind):
   shape,ids,ps,ys,xc,xv=batch; ll,dist,marg=conditional(theta,batch,kind,quad,device,counts=True); ll=ll.cpu().numpy(); dist=dist.cpu().numpy(); marg=marg.cpu().numpy(); n=ps.shape[1]; k=ys.sum(1).astype(int)
   if not np.isfinite(ll).all() or not np.isfinite(dist).all() or not np.isfinite(marg).all() or np.min(dist)<-1e-10 or np.max(np.abs(dist.sum(1)-1))>1e-8: raise RuntimeError('invalid joint/count probabilities')
   mean=dist@np.arange(n+1); err=abs(mean-ps.sum(1)); pe=np.abs(marg-ps).max(1); cdf=np.cumsum(dist,axis=1)[:,:-1]; rps=((cdf-(np.arange(n)[None,:]>=k[:,None]))**2).sum(1)
   for i in range(len(ids)):
    rows.append((ids[i],n,k[i],-ll[i],rps[i],1-dist[i,0],1-dist[i,:2].sum(),mean[i],err[i],pe[i],dist[i].tolist()))
 return pd.DataFrame(rows,columns=['CRN','n','k','jnll','rps','p_any','p_multiple','expected_count','marginal_mean_error','marginal_person_error','distribution']).sort_values('CRN').reset_index(drop=True)

def quadrature_compare(low,high):
 assert low.CRN.equals(high.CRN) and low.n.equals(high.n) and low.k.equals(high.k)
 nll=np.abs(low.jnll-high.jnll); rps=np.abs(low.rps-high.rps)
 check={'mean_abs_nll':float(nll.mean()),'relative_abs_nll':float(nll.mean()/max(high.jnll.mean(),1e-15)),'max_abs_nll':float(nll.max()),'mean_abs_rps':float(rps.mean()),'relative_abs_rps':float(rps.mean()/max(high.rps.mean(),1e-15)),'max_abs_rps':float(rps.max()),'max_any':float(abs(low.p_any-high.p_any).max()),'max_multiple':float(abs(low.p_multiple-high.p_multiple).max()),'max_tv':float(max(np.abs(np.array(a)-np.array(b)).sum()/2 for a,b in zip(low.distribution,high.distribution))),'max_mean_error':float(max(low.marginal_mean_error.max(),high.marginal_mean_error.max())),'max_person_error':float(max(low.marginal_person_error.max(),high.marginal_person_error.max())),'n_crashes':len(low),'largest_roster':int(low.n.max())}
 return check

def qpass(check):
 required=set(QTOL)-{'max_abs_objective_diff','max_projected_gradient'}
 if not required.issubset(check): return False
 return all(np.isfinite(check[k]) and check[k]<=v for k,v in QTOL.items() if k in check)

def fit_dep(batches,kind,device,initial=None):
 # Full 2021 dependence subset at every attempted fitting resolution; full distribution
 # comparison at fitted parameters against next resolution, not a convenience sample.
 batches=[b for b in batches if b[2].shape[1]>=2]
 if not batches: raise ValueError('no multiperson dependence training')
 history=[]; previous=None
 for q,ref in zip(QLEVELS[:-1],QLEVELS[1:]):
  fit=fit_dep_at_q(batches,kind,device,q,initial,previous); previous=fit['theta']
  v,g=objective(batches,kind,device,ref)(previous)
  lo=evaluate(batches,kind,fit,device,q=q); hi=evaluate(batches,kind,fit,device,q=ref); chk=quadrature_compare(lo,hi)
  chk.update(q_fit=q,q_reference=ref,max_abs_objective_diff=abs(v-fit['objective']),max_projected_gradient=projected_grad(previous,g,fit_bounds(kind)))
  chk['passed']=qpass(chk); history.append(chk); log(f'{kind} quadrature {q}/{ref}: {json.dumps(chk)}')
  if chk['passed']:
   fit.update(q_fit=q,q_eval=ref,quadrature_history=history); return fit
  del lo,hi; gc.collect()
 raise RuntimeError(f'{kind} quadrature failed before 2022: {json.dumps(history)}')

def summarize_parameters(batches,kind,fit,device):
 def summary(a):
  if not a: return {'n':0}
  x=np.concatenate(a); return {'n':int(len(x)),'min':float(x.min()),'median':float(np.median(x)),'p95':float(np.quantile(x,.95)),'max':float(x.max())}
 tc_all=[]; tv_all=[]; same=[]; cross=[]
 with torch.no_grad():
  theta=tensor(fit['theta'],device)
  for shape,ids,ps,ys,xc,xv in batches:
   tc,tv=scales(theta,tensor(xc,device),tensor(xv,device),kind); tc=tc.cpu().numpy(); tv=tv.cpu().numpy(); tc_all.append(tc)
   for i,k in enumerate(shape):
    if k<=0: continue
    t=tv[:,i]; tv_all.append(t)
    if k>=2: same.append((tc**2+t**2)/(1+tc**2+t**2))
    for j in range(i+1,len(shape)):
     if shape[j]>0: cross.append(tc**2/np.sqrt((1+tc**2+t**2)*(1+tc**2+tv[:,j]**2)))
 return {'crash_sd':summary(tc_all),'vehicle_sd_confirmed_groups':summary(tv_all),'crash_variance':summary([x*x for x in tc_all]),'vehicle_variance':summary([x*x for x in tv_all]),'same_motor_group_latent_rho':summary(same),'different_motor_group_latent_rho':summary(cross),'weighting':'one per crash or confirmed motor group / distinct motor-group pair; not occupant-pair weighted','scale_cap':SCALE_MAX}

def residual(df):
 rows=[]
 for crn,x in df.groupby('CRN'):
  if len(x)<2: continue
  z=(x.target.to_numpy()-x.p.to_numpy())/np.sqrt(x.p.to_numpy()*(1-x.p.to_numpy())); mot=x.motor.to_numpy(bool); units=x.UNIT_NUM.to_numpy(); i,j=np.triu_indices(len(x),1); same=mot[i]&mot[j]&(units[i]==units[j]); across=mot[i]&mot[j]&(units[i]!=units[j]); allp=np.ones(len(i),bool)
  for label,mask in [('all',allp),('same_motor_vehicle',same),('different_motor_vehicles',across)]:
   aa=z[i[mask]]; bb=z[j[mask]]; n=len(aa)
   if n: rows.append((str(crn),label,n,float((aa*bb).sum()),float((aa+bb).sum()/2),float((aa*aa+bb*bb).sum()/2)))
 return pd.DataFrame(rows,columns=['CRN','pair_type','pairs','product_sum','mean_sum','square_sum'])

def residual_ci(g,weight):
 scale=np.ones(len(g)) if weight=='pair' else g.pairs.to_numpy(float)
 a=np.column_stack([g.product_sum/scale,g.mean_sum/scale,g.square_sum/scale,g.pairs if weight=='pair' else np.ones(len(g))]).astype(float)
 rng=np.random.default_rng(SEED); vals=[]; n=len(a)
 for _ in range(BOOT):
  x=a[rng.integers(0,n,n)].sum(0); prod,mu,sq=x[:3]/x[3]; vals.append((prod-mu**2)/max(sq-mu**2,1e-15))
 return np.quantile(vals,[.025,.975]).tolist()

def bootstrap(diff,seed=SEED):
 x=np.asarray(diff,float); rng=np.random.default_rng(seed); n=len(x); vals=[]
 for _ in range(BOOT): vals.append(float(x[rng.integers(0,n,n)].mean()))
 return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]
def relative(base,new): return float((np.mean(base)-np.mean(new))/max(np.mean(base),1e-15))
def comparison(base,new,label):
 x=base.merge(new,on='CRN',validate='one_to_one',suffixes=('_b','_m')); assert len(x)==len(base)==len(new) and x.n_b.equals(x.n_m) and x.k_b.equals(x.k_m); x=x[x.n_b.ge(2)]; out={'comparison':label,'n':len(x)}
 for metric in ['jnll','rps','any_Brier','multiple_Brier']:
  if metric=='any_Brier': b=(x.p_any_b-x.k_b.ge(1))**2; m=(x.p_any_m-x.k_m.ge(1))**2
  elif metric=='multiple_Brier': b=(x.p_multiple_b-x.k_b.ge(2))**2; m=(x.p_multiple_m-x.k_m.ge(2))**2
  else: b=x[metric+'_b']; m=x[metric+'_m']
  out[metric+'_relative_gain']=relative(b,m); out[metric+'_gain']=float((b-m).mean()); out[metric+'_CI']=bootstrap(b-m)
 return out

def metrics(df):
 out=[]
 for label,x in [('all',df),('multi',df[df.n.ge(2)])]:
  for m,z in [('joint_nll',x.jnll),('count_RPS',x.rps),('any_Brier',(x.p_any-x.k.ge(1))**2),('multiple_Brier',(x.p_multiple-x.k.ge(2))**2),('expected_count_MAE',abs(x.expected_count-x.k))]: out.append((label,m,float(z.mean()),len(x)))
  out.append((label,'mean_p_any',float(x.p_any.mean()),len(x))); out.append((label,'observed_any',float(x.k.ge(1).mean()),len(x)))
 return out

def gate(comp): return comp['jnll_relative_gain']>=.01 and comp['rps_relative_gain']>=.01 and comp['jnll_CI'][0]>0

def main():
 global BATCH_ELEMENTS, STAGE_LOG
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--output',type=Path,default=OUTPUT); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); ap.add_argument('--new-run',action='store_true'); ap.add_argument('--batch-elements',type=int,default=BATCH_ELEMENTS,help='Maximum approximate quadrature array elements per batch; affects memory/runtime, not model'); args=ap.parse_args()
 if args.threads<1 or args.batch_elements<10000: raise ValueError('threads must be positive and batch-elements >=10000')
 BATCH_ELEMENTS=args.batch_elements
 if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available; use cpu')
 torch.set_num_threads(args.threads); device=args.device
 out=args.output/'Phase_1_4_Dependence_Pilot'; out.mkdir(parents=True,exist_ok=True); meta={'version':VERSION,'years':list(YEARS),'seed':SEED,'threads':args.threads,'device':device,'batch_elements':BATCH_ELEMENTS,'python':platform.python_version(),'packages':{p:version(p) for p in ['numpy','pandas','scipy','torch','catboost','psutil']},'code':{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('audit_source.py'),Path(__file__).with_name('FREEZE.md')]},'inputs':{}}
 for y in YEARS:
  for t in CORE:
   s=source(args.root,y,t)
   if s is None: raise FileNotFoundError(f'{y} {t}')
   path,member=s; k=str(path.resolve()); meta['inputs'][k]=meta['inputs'].get(k) or sha(path)
 run_id=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]
 if args.new_run: run_id+='_'+time.strftime('%Y%m%d_%H%M%S')
 run=out/run_id; run.mkdir(exist_ok=True); lock=run/'RUNNING.lock'
 if lock.exists(): raise RuntimeError(f'Run lock exists: {lock}. Remove only if no process is running (see README).')
 with lock.open('x') as f: f.write(str(os.getpid()))
 STAGE_LOG=run/'stage_timings.jsonl'
 try:
  save_json(run/'run_metadata.json',meta); execute(run,args,device)
 except Exception as exc:
  (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); save_json(run/'GO_NO_GO.json',{'decision':'INVALID_OR_INCOMPLETE','neural_authorized':False,'error':str(exc)}); review_zip(run); raise
 finally: lock.unlink(missing_ok=True); STAGE_LOG=None

def write_prep_reports(run,stats,freq,diag):
 save_json(run/'preprocessing_counts.json',stats); freq.to_csv(run/'normalized_code_frequencies.csv',index=False); diag.to_csv(run/'classification_crosstab.csv',index=False)
 drift=[]
 for (t,c),g in freq.groupby(['table','field']):
  tab=g.pivot_table(index='code',columns='year',values='n',aggfunc='sum',fill_value=0); tab=tab/tab.sum()
  for y in YEARS[1:]:
   if y in tab and y-1 in tab: drift.append((t,c,y-1,y,float(abs(tab[y]-tab[y-1]).sum()/2),float(tab[y].get('<MISSING>',0)-tab[y-1].get('<MISSING>',0))))
 pd.DataFrame(drift,columns=['table','field','from','to','TVD','missing_fraction_change']).to_csv(run/'normalized_drift.csv',index=False)

def execute(run,args,device):
 parts=[cache(run/f'prep_{y}.pkl',lambda y=y:preprocess(args.root,y)) for y in YEARS[:-1]]
 people=pd.concat([p[0] for p in parts],ignore_index=True); crash=pd.concat([p[1] for p in parts],ignore_index=True)
 if crash.CRN.duplicated().any(): raise RuntimeError('cross-year CRN collision')
 prep_stats=[p[2] for p in parts]; freq=pd.concat([p[3] for p in parts]); classdiag=pd.concat([p[4] for p in parts]); del parts; gc.collect()
 dev_crns=set(crash.CRN); log(f'Development data loaded: RSS={rss_mb()} MiB')
 write_prep_reports(run,prep_stats,freq,classdiag)
 cal_ids=split_cal(crash); pd.DataFrame({'CRN':crash.loc[crash.year.eq(2021),'CRN'],'subset':np.where(crash.loc[crash.year.eq(2021),'CRN'].isin(cal_ids),'calibration','dependence')}).to_csv(run/'split_2021.csv',index=False)
 # Freeze and fit every model, including D3 selection, on 2016-2021 BEFORE scoring 2022.
 specs=[('M1','M1',False,False,False),('M2','M2',False,False,False),('C1','C1',False,False,False),('M2_restraint','M2',True,False,False),('M2_no2020','M2',False,True,False),('M2_expanded','M2',True,False,True)]
 fitted={}; preds={}; cal={}
 for name,kind,rest,no20,expanded in specs:
  df=crash if kind=='C1' else people; model=cache(run/f'{name}_model.pkl',lambda df=df,kind=kind,rest=rest,no20=no20,expanded=expanded:fit_cat(df,kind,args.threads,rest,no20,expanded)); fitted[name]=model
  # Predict 2021 only here, to avoid opening model results on 2022 prior to fit decisions.
  pred21,b=cache(run/f'{name}_calibration.pkl',lambda model=model,df=df,kind=kind:get_predictions(model,df[df.year.le(2021)],cal_ids,kind)); preds[name]=pred21; cal[name]=b
 save_json(run/'feature_manifest.json',{k:v[1] for k,v in fitted.items()}); save_json(run/'calibration.json',cal)
 # Calibration-only diagnostics for complete/incomplete rosters; the complete subset fits the calibrator.
 calrows=[]
 for name,z in preds.items():
  z=z[z.CRN.isin(cal_ids)&z.target.notna()]
  for pop,g in [('complete',z[z.complete]),('incomplete',z[~z.complete] if name!='C1' else z.iloc[:0])]:
   if len(g): calrows.append((name,pop,len(g),float(g.p.mean()),float(g.target.mean()),float(np.mean((g.p-g.target)**2)),float(-np.mean(g.target*np.log(g.p)+(1-g.target)*np.log1p(-g.p)))))
 pd.DataFrame(calrows,columns=['model','population','n','mean_prediction','observed_rate','brier','logloss']).to_csv(run/'marginal_calibration_2021.csv',index=False)
 fits={}; qchecks=[]; params={}
 for name in ['M2','M2_restraint','M2_no2020','M2_expanded']:
  x=preds[name]; x=x[x.complete&~x.CRN.isin(cal_ids)]; batches=build_patterns(x)
  d1=cache(run/f'{name}_D1.pkl',lambda:fit_dep(batches,'D1',device)); d2=cache(run/f'{name}_D2.pkl',lambda:fit_dep(batches,'D2',device,d1['theta'])); fits[name]={'D1':d1,'D2':d2}
  if name=='M2':
   e0=evaluate(batches,'IND',{},device); e2=evaluate(batches,'D2',d2,device); x0=e0[e0.n.ge(2)]; x2=e2[e2.n.ge(2)]; gain=relative(x0.jnll,x2.jnll)
   if gain>=.005: fits[name]['D3']=cache(run/'M2_D3.pkl',lambda:fit_dep(batches,'D3',device,d2['theta']))
   save_json(run/'D3_trigger.json',{'2021_fit_relative_gain':gain,'threshold':.005,'ran':'D3' in fits[name]})
  for kind,fit in fits[name].items():
   qchecks.append({'model':name+'_'+kind,'2021_checks':fit['quadrature_history']}); params[name+'_'+kind]={**fit,'interpretable_2021':summarize_parameters(batches,kind,fit,device)}
  save_json(run/'quadrature_checks.json',qchecks); save_json(run/'dependence_parameters.json',params)
 del preds,batches,people,crash,df,x,model; gc.collect()
 # 2022 data read/preparation after all model fitting and numerical choices.
 people,crash,st,fr,cl=cache(run/'prep_2022.pkl',lambda:preprocess(args.root,2022))
 if set(crash.CRN)&dev_crns: raise RuntimeError('cross-year CRN collision')
 write_prep_reports(run,prep_stats+[st],pd.concat([freq,fr]),pd.concat([classdiag,cl])); del dev_crns,freq,classdiag,fr,cl; gc.collect()
 # Only now evaluate frozen models on 2022. Do not tune based on results.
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
   model=name+'_'+k; ev=cache(run/f'{model}_2022.pkl',lambda:evaluate(batches,k,fit,device)); all_eval[model]=ev
   if k!='IND':
    check=cache(run/f'{model}_2022_quadrature.pkl',lambda:quadrature_compare(evaluate(batches,k,fit,device,q=fit['q_fit']),ev)); check['passed']=qpass(check); qchecks.append({'model':model,'2022_check_no_refit':check}); save_json(run/'quadrature_checks.json',qchecks)
    if not check['passed']: raise RuntimeError(f'{model} held-out numerical check failed; no tuning or valid decision')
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
 save_json(run/'GO_NO_GO.json',decision); (run/'PILOT_SUMMARY.md').write_text('# Dependence pilot\n\n'+json.dumps(decision,indent=2)+'\n\nPrimary paired comparison:\n\n'+json.dumps(primary,indent=2)+'\n\nC1 comparison:\n\n'+json.dumps(c1_primary,indent=2)+'\n',encoding='utf8'); (run/'ERROR.txt').unlink(missing_ok=True); review_zip(run); log('DONE '+str(run))

def review_zip(run):
 import zipfile
 names=['run_metadata.json','preprocessing_counts.json','normalized_drift.csv','normalized_code_frequencies.csv','classification_crosstab.csv','calibration.json','feature_manifest.json','D3_trigger.json','quadrature_checks.json','dependence_parameters.json','marginal_metrics.csv','marginal_calibration_2021.csv','marginal_calibration_2022.csv','residual_summary.csv','paired_comparisons.json','C1_comparisons.json','joint_metrics.csv','GO_NO_GO.json','PILOT_SUMMARY.md','stage_timings.jsonl','ERROR.txt']
 names += [p.name for p in run.glob('*_calibration.csv')]
 with zipfile.ZipFile(run/'REVIEW_RESULTS.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  for n in names:
   if (run/n).exists(): z.write(run/n,n)
  z.write(Path(__file__).with_name('FREEZE.md'),'FREEZE.md')

if __name__=='__main__': main()
