"""Step 5: matched-information neural feasibility. Read only trusted local pilot caches (2016-22)."""
from __future__ import annotations
import pathnorm
import argparse, gc, hashlib, json, os, pickle, platform, sys, time, traceback, zipfile
from contextlib import contextmanager
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from catboost import CatBoostClassifier
import run_pilot as p
from run_recovery import stable_gh, recover_quadrature

HERE=Path(__file__).resolve().parent
VERSION='step5-1.1'; SEEDS=(61723,61724,61725); EPOCHS=20; WIDTH=96; BATCH=256
YEARS=tuple(range(2016,2023)); KEEP=['CRN','UNIT_NUM','PERSON_NUM','year','target','complete','motor','c_COLLISION_TYPE','c_URBAN_RURAL','c_units','v_VEH_TYPE']
REF=json.loads((HERE/'step5_reference.json').read_text())
COLS=REF['features']; DIRECT_LEVEL_CAP=32; DIRECT_CHUNK=2048

def load(path):
 with path.open('rb') as f: return pickle.load(f)
def json_read(path): return json.loads(path.read_text(encoding='utf8'))
def torch_load(path): return torch.load(path,map_location='cpu',weights_only=False)
def atomic_torch(path,x):
 tmp=path.with_suffix('.tmp'); torch.save(x,tmp); os.replace(tmp,path)

@contextmanager
def run_lock(path):
 # OS-held lock automatically releases on a crash or forced termination.
 # Keep the file in place so simultaneous processes always lock the same inode.
 with path.open('a+b') as f:
  f.seek(0,os.SEEK_END)
  if f.tell()==0: f.write(b'0'); f.flush()
  f.seek(0)
  try:
   if os.name=='nt':
    import msvcrt
    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   else:
    import fcntl
    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except OSError as exc: raise RuntimeError('Another process is using this run directory.') from exc
  try: yield
  finally:
   f.seek(0)
   if os.name=='nt': msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
   else: fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def verify_split(path,c,cal_ids,required=True):
 if not path.exists():
  if required: raise FileNotFoundError(path)
  return
 old=pd.read_csv(path,dtype=str)
 if set(old.columns)!={'CRN','subset'} or old.CRN.isna().any() or old.CRN.duplicated().any(): raise RuntimeError('invalid original 2021 split file')
 if not old.subset.isin(['calibration','dependence']).all(): raise RuntimeError('invalid 2021 subset')
 ids=set(c.CRN.astype(str))
 if set(old.CRN)!=ids or set(old.loc[old.subset.eq('calibration'),'CRN'])!=cal_ids or set(old.loc[old.subset.eq('dependence'),'CRN'])!=ids-cal_ids: raise RuntimeError('original 2021 partition mismatch')
 if not cal_ids or not ids-cal_ids: raise RuntimeError('empty 2021 partition')

def checked_calibrate(raw,y):
 raw=np.asarray(raw,float); y=np.asarray(y,float)
 if raw.shape!=y.shape or not len(y) or not np.isfinite(raw).all() or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2 or not ((raw>=0)&(raw<=1)).all(): raise RuntimeError('invalid or single-class calibration sample')
 return p.calibrate(raw,y)

def get_year(source,y,strict=True):
 if y not in YEARS: raise ValueError('protected year')
 f,c,st,_,_=load(source/f'prep_{y}.pkl')
 if not f.year.eq(y).all() or not c.year.eq(y).all(): raise RuntimeError('unexpected year in cache')
 if set(COLS)-set(f): raise RuntimeError('feature manifest mismatch')
 if p.feature_cols(f,'M2',True,True)!=COLS: raise RuntimeError('expanded features differ from original')
 if c.CRN.duplicated().any() or f.duplicated(['CRN','UNIT_NUM','PERSON_NUM']).any(): raise RuntimeError('duplicate keys')
 if strict:
  expected=next(a for a in REF['counts'] if a['year']==y)
  for k in ['verified','complete','multi_complete','multi_KA_complete']:
   if st[k]!=expected[k]: raise RuntimeError(f'{y} cohort changed: {k}')
  if len(c)!=expected['verified'] or int(c.complete.sum())!=expected['complete']: raise RuntimeError('cached cohort changed')
  if int((c.complete&c.c_people.ge(2)).sum())!=expected['multi_complete']: raise RuntimeError('actual multiperson count changed')
  ka=f.loc[f.complete].groupby('CRN').target.sum()
  if int(ka.ge(2).sum())!=expected['multi_KA_complete']: raise RuntimeError('actual multiple-KA count changed')
 return f,c

def fit_encoder(source,strict=True):
 cats=None; nums=None; vocab={}; sums={}; sums2={}; counts={}
 for y in YEARS[:5]:
  f,c=get_year(source,y,strict)
  cc=[k for k in COLS if not pd.api.types.is_numeric_dtype(f[k])]; nn=[k for k in COLS if k not in cc]
  if cats is None: cats,nums=cc,nn
  if cc!=cats or nn!=nums: raise RuntimeError('feature types changed')
  for k in cats:
   v=vocab.setdefault(k,{})
   for code,n in f[k].astype(str).value_counts().items(): v[code]=v.get(code,0)+int(n)
  for k in nums:
   a=f[k].to_numpy(dtype=np.float64,na_value=np.nan); a=a[np.isfinite(a)]
   sums[k]=sums.get(k,0.)+float(a.sum()); sums2[k]=sums2.get(k,0.)+float(a@a); counts[k]=counts.get(k,0)+len(a)
  del f,c; gc.collect()
 levels={k:sorted(vocab[k],key=lambda a:(-vocab[k][a],a)) for k in cats}
 mean=np.array([sums[k]/max(counts[k],1) for k in nums]); std=np.sqrt(np.maximum([sums2[k]/max(counts[k],1) for k in nums]-mean**2,1e-6))
 return {'cats':cats,'nums':nums,'levels':levels,'mean':mean.tolist(),'std':std.tolist()}

class Roster:
 def __init__(self,f,c,enc,keep_info=True):
  f=f.sort_values(['CRN','UNIT_NUM','PERSON_NUM']).reset_index(drop=True)
  self.info=f[KEEP].copy() if keep_info else None; self.y=f.target.to_numpy(np.float32); ids=f.CRN.to_numpy(str)
  if not len(f): raise RuntimeError('empty roster table')
  self.starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]; self.ends=np.r_[self.starts[1:],len(f)]; self.n=self.ends-self.starts
  self.crns=ids[self.starts]; self.complete=f.complete.to_numpy(bool)[self.starts]; del ids
  self.units=pd.factorize(pd.MultiIndex.from_frame(f[['CRN','UNIT_NUM']]),sort=False)[0].astype(np.int64)
  if len(self.crns)!=len(c) or set(self.crns)!=set(c.CRN): raise RuntimeError('crash roster mismatch')
  c0=c.set_index('CRN').loc[self.crns]
  if not np.array_equal(self.n,c0.c_people.to_numpy()) or not np.array_equal(self.complete,c0.complete.to_numpy(bool)): raise RuntimeError('cached roster disagrees with crash table')
  if not np.isfinite(self.y[np.repeat(self.complete,self.n)]).all(): raise RuntimeError('complete roster has missing target')
  if np.isinf(self.y).any() or not np.isin(self.y[np.isfinite(self.y)],[0.,1.]).all(): raise RuntimeError('unexpected target')
  known=np.add.reduceat(np.isfinite(self.y).astype(int),self.starts); ka=np.add.reduceat(np.nan_to_num(self.y,nan=0.),self.starts)
  if not np.array_equal(known==self.n,self.complete): raise RuntimeError('complete flag disagrees with actual labels')
  if not np.array_equal((ka[self.complete]>0).astype(int),c0.target.to_numpy()[self.complete]): raise RuntimeError('complete-roster crash target mismatch')
  if not np.array_equal(np.repeat(self.complete,self.n),f.complete.to_numpy(bool)): raise RuntimeError('inconsistent complete flag')
  self.cat=np.stack([pd.Categorical(f[k].astype(str),categories=enc['levels'][k]).codes.astype(np.int32)+1 for k in enc['cats']],axis=1)
  a=f[enc['nums']].to_numpy(dtype=np.float32,na_value=np.nan); valid=np.isfinite(a)
  a=(a-np.asarray(enc['mean'],np.float32))/np.asarray(enc['std'],np.float32); a=np.where(valid,a,0)
  self.num=np.concatenate([a,~valid],axis=1).astype(np.float32)
  # Roster indices are identities for grouping only, never inputs to any model.
 def batch(self,idx,device):
  ns=self.n[idx]; starts=self.starts[idx]; cum=np.r_[0,np.cumsum(ns)]; rows=np.repeat(starts,ns)+np.arange(cum[-1])-np.repeat(cum[:-1],ns)
  ci=np.repeat(np.arange(len(idx)),ns); _,u,ui=np.unique(self.units[rows],return_index=True,return_inverse=True); uc=ci[u]
  t=lambda a: torch.as_tensor(a,device=device)
  a=self.num[rows]; a[:,:a.shape[1]//2]=np.clip(a[:,:a.shape[1]//2],-20,20)
  return t(a),t(self.cat[rows]),t(ui),t(uc),t(ci),t(self.y[rows]),rows
 def direct(self,enc):
  # Preallocate float32 instead of retaining one array per column plus a frame copy.
  # No clipping of numeric predictors for tree baselines. NaN means no valid observations.
  n=self.n; st=self.starts; names=direct_columns(enc); matrix=np.empty((len(n),len(names)),np.float32); j=0
  def put(a):
   nonlocal j
   matrix[:,j]=a; j+=1
  m=len(enc['nums'])
  for i,field in enumerate(enc['nums']):
   a=self.num[:,i]; miss=self.num[:,i+m].astype(bool); constant=field.startswith(('c_','road_','ctx_','xctx_'))
   if constant:
    if not np.array_equal(np.repeat(a[st],n),a) or not np.array_equal(np.repeat(miss[st],n),miss): raise RuntimeError(f'crash-level feature varies within roster: {field}')
    put(np.where(miss[st],np.nan,a[st])); put(miss[st])
   else:
    count=np.add.reduceat(~miss,st,dtype=np.int64); valid=count>0
    put(np.divide(np.add.reduceat(a,st,dtype=np.float64),count,out=np.full(len(n),np.nan),where=valid))
    put(np.where(valid,np.minimum.reduceat(np.where(miss,np.inf,a),st),np.nan)); put(np.where(valid,np.maximum.reduceat(np.where(miss,-np.inf,a),st),np.nan)); put(1-count/n)
  for i,k in enumerate(enc['cats']):
   a=self.cat[:,i]; lim=min(DIRECT_LEVEL_CAP,len(enc['levels'][k]))
   if k.startswith('c_') and not np.array_equal(np.repeat(a[st],n),a): raise RuntimeError(f'crash category varies within roster: {k}')
   for v in range(lim+1): put(np.add.reduceat(a==v,st,dtype=np.int32)/n)
   put(np.add.reduceat(a>lim,st,dtype=np.int32)/n)
  put(n)
  if j!=len(names): raise RuntimeError('direct schema length mismatch')
  k=np.add.reduceat(np.nan_to_num(self.y,nan=0),st).astype(int)
  return pd.DataFrame(matrix,columns=names,copy=False),k

def direct_columns(enc):
 names=[]
 for i,field in enumerate(enc['nums']):
  names.extend([f'num{i}_crash',f'num{i}_missing'] if field.startswith(('c_','road_','ctx_','xctx_')) else [f'num{i}_{stat}' for stat in ('mean','min','max','missing_fraction')])
 for i,k in enumerate(enc['cats']):
  names.extend([f'cat{i}_{v}' for v in range(min(DIRECT_LEVEL_CAP,len(enc['levels'][k]))+1)]+[f'cat{i}_other'])
 return names+['roster_n']

def mlp(inp,out=WIDTH): return nn.Sequential(nn.Linear(inp,out),nn.LayerNorm(out),nn.GELU(),nn.Dropout(.1),nn.Linear(out,out),nn.LayerNorm(out),nn.GELU())
def mean_pool(x,idx,n):
 out=x.new_zeros((n,x.shape[-1])); out.index_add_(0,idx,x); count=x.new_zeros(n); count.index_add_(0,idx,x.new_ones(len(x))); return out/count.clamp_min(1)[:,None]

class Net(nn.Module):
 def __init__(self,enc,kind):
  super().__init__(); self.kind=kind
  dims=[min(16,max(4,int(np.ceil(np.sqrt(len(enc['levels'][k])+1))*2))) for k in enc['cats']]
  self.emb=nn.ModuleList([nn.Embedding(len(enc['levels'][k])+1,d,padding_idx=0) for k,d in zip(enc['cats'],dims)])
  self.person=mlp(2*len(enc['nums'])+sum(dims)); self.unit=mlp(WIDTH); self.crash=mlp(WIDTH); self.head=mlp(3*WIDTH); self.out=nn.Linear(WIDTH,1)
 def forward(self,num,cat,ui,uc,ci):
  h=self.person(torch.cat([num]+[e(cat[:,i]) for i,e in enumerate(self.emb)],dim=1))
  if self.kind=='hier':
   u=self.unit(mean_pool(h,ui,len(uc))); c=self.crash(mean_pool(u,uc,int(ci.max())+1)); z=torch.cat([h,u[ui],c[ci]],dim=1)
  else:
   # Same depth as hierarchical path, per-person transforms only.
   u=self.unit(h); c=self.crash(u); z=torch.cat([h,u,c],dim=1)
  return self.out(self.head(z)).squeeze(-1)

def train_neural(train,enc,kind,seed,run,device,epochs=EPOCHS,batch_size=BATCH):
 path=run/f'{kind}_{seed}.pt'; torch.manual_seed(seed); model=Net(enc,kind).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001); first=0; hist=[]
 if path.exists():
  state=torch_load(path); model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); first=state['epoch']; hist=state['history']
  if first>epochs: raise RuntimeError('checkpoint epoch exceeds plan')
 for epoch in range(first,epochs):
  t=time.perf_counter(); rng=np.random.default_rng(seed+epoch*1009); torch.manual_seed(seed+epoch*1009); model.train(); total=0.; count=0
  # Shuffled across all training years at crash-batch level, no split rosters.
  batches=[]
  for i,d in enumerate(train):
   idx=rng.permutation(len(d.crns)); batches.extend((i,idx[j:j+batch_size]) for j in range(0,len(idx),batch_size))
  for bi in rng.permutation(len(batches)):
   i,idx=batches[bi]; d=train[i]; *inputs,y,_=d.batch(idx,device); mask=torch.isfinite(y)
   if not mask.any(): continue
   opt.zero_grad(set_to_none=True); logits=model(*inputs); loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask]);
   if not torch.isfinite(loss): raise RuntimeError('nonfinite neural loss')
   loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); m=int(mask.sum()); total+=float(loss.detach())*m; count+=m
  if count==0: raise RuntimeError('no supervised people')
  hist.append({'epoch':epoch+1,'known_person_logloss':total/count,'n_known':count,'seconds':time.perf_counter()-t}); atomic_torch(path,{'model':model.state_dict(),'opt':opt.state_dict(),'epoch':epoch+1,'history':hist}); p.log(f'{kind} seed={seed} epoch={epoch+1}/{epochs} loss={total/count:.6f} RSS={p.rss_mb()} MiB')
 return model, hist, sum(a.numel() for a in model.parameters())

def predict_neural(model,d,device):
 model.eval(); probs=np.empty(len(d.y),dtype=np.float64)
 with torch.no_grad():
  for j in range(0,len(d.crns),BATCH):
   *inputs,y,rows=d.batch(np.arange(j,min(j+BATCH,len(d.crns))),device); probs[rows]=model(*inputs).sigmoid().cpu().numpy()
 if not np.isfinite(probs).all(): raise RuntimeError('nonfinite neural prediction')
 return np.clip(probs,p.EPS,1-p.EPS)

def hazard_rows(x,n,k=None):
 # Training: only at-risk thresholds, including the first failure if k<n.
 lengths=n if k is None else np.minimum(n,k+1); idx=np.repeat(np.arange(len(n)),lengths); start=np.repeat(np.r_[0,np.cumsum(lengths)[:-1]],lengths); threshold=np.arange(len(idx))-start+1
 z=x.iloc[idx].reset_index(drop=True); z['threshold']=threshold.astype(np.float32)
 return z, None if k is None else (k[idx]>=threshold).astype(int)

def fit_direct(train,enc,threads,iterations=600,run=None):
 # Separate checkpoints: an interrupted hazard fit does not repeat C1.
 cpath=run/'direct_C1.pkl' if run else None; hpath=run/'direct_hazard.pkl' if run else None
 if run and cpath.exists() and hpath.exists(): return load(cpath),load(hpath)
 total=sum(int(d.complete.sum()) for d in train); cols=direct_columns(enc); values=np.empty((total,len(cols)),np.float32); k=np.empty(total,np.int32); n=np.empty(total,np.int32); off=0
 for d in train:
  x,kk=d.direct(enc); mask=d.complete; end=off+int(mask.sum()); values[off:end]=x.to_numpy(copy=False)[mask]; k[off:end]=kk[mask]; n[off:end]=d.n[mask]; off=end; del x,kk
 x=pd.DataFrame(values,columns=cols,copy=False); del values; gc.collect()
 def fit(a,b):
  if len(np.unique(b))!=2: raise RuntimeError('direct training target single class')
  model=CatBoostClassifier(iterations=iterations,depth=7,learning_rate=.08,l2_leaf_reg=5,loss_function='Logloss',random_seed=p.SEED,thread_count=threads,allow_writing_files=False,verbose=100); model.fit(a,b); return model
 c1=p.cache(cpath,lambda:fit(x,k>0)) if run else fit(x,k>0)
 def fit_hazard():
  xx,yy=hazard_rows(x,n,k); return fit(xx,yy)
 h=p.cache(hpath,fit_hazard) if run else fit_hazard(); del x; gc.collect(); return c1,h

def calibrate_direct(models,d,enc,cal_ids):
 x,k=d.direct(enc); mask=d.complete&np.isin(d.crns,list(cal_ids)); x=x.loc[mask]; k=k[mask]; n=d.n[mask]
 c,h=models; b1=checked_calibrate(c.predict_proba(x)[:,1],k>0); z,y=hazard_rows(x,n,k); bh=checked_calibrate(h.predict_proba(z)[:,1],y); return b1.tolist(),bh.tolist()

def direct_eval(models,cal,d,enc):
 x,k=d.direct(enc); m=d.complete; x=x.loc[m].reset_index(drop=True); k=k[m]; n=d.n[m]; c,h=models; b1,bh=cal; anyp=p.cal_apply(c.predict_proba(x)[:,1],b1); rows=[]; crns=d.crns[m]
 for start in range(0,len(n),DIRECT_CHUNK):
  end=min(start+DIRECT_CHUNK,len(n)); z,_=hazard_rows(x.iloc[start:end].reset_index(drop=True),n[start:end]); hp=p.cal_apply(h.predict_proba(z)[:,1],bh); off=0
  for i in range(start,end):
   nn,kk=n[i],k[i]; survival=np.r_[1.,np.cumprod(hp[off:off+nn]),0.]; off+=nn; dist=survival[:-1]-survival[1:]
   if len(dist)!=nn+1 or not np.isfinite(dist).all() or np.any(dist<0) or abs(dist.sum()-1)>1e-9: raise RuntimeError('invalid direct count probabilities')
   rows.append((crns[i],int(nn),int(kk),float(np.sum((np.cumsum(dist)[:-1]-(np.arange(nn)>=kk))**2)),float(1-dist[0]),float(dist[2:].sum()),float(dist@np.arange(nn+1)),dist.tolist(),float(anyp[i])))
 return pd.DataFrame(rows,columns=['CRN','n','k','rps','p_any','p_multiple','expected_count','distribution','p_c1']).sort_values('CRN').reset_index(drop=True)

def calibrated(info,raw,cal_ids):
 mask=info.complete.to_numpy(bool)&info.CRN.isin(cal_ids).to_numpy(); b=checked_calibrate(raw[mask],info.target.to_numpy()[mask]); return b.tolist()
def frame_pred(d,raw,b):
 x=d.info.copy(); x['p']=p.cal_apply(raw,b); return x

def evaluate_joint(df,fit,device,name,run):
 b=p.build_patterns(df[df.complete]); out,checks=recover_quadrature(b,'D2' if fit['kind']=='D2' else fit['kind'],fit,device,name); p.save_json(run/f'{name}_quadrature.json',checks)
 if out is None or not checks[-1]['passed']: raise RuntimeError(f'{name} numerical verification failed')
 return out

def count_nll(x): return -np.log(np.maximum([z[k] for z,k in zip(x.distribution,x.k)],1e-300))
def add_metrics(name,ev,rows):
 for pop,x in [('all',ev),('multi',ev[ev.n>=2])]:
  metrics={'count_NLL':count_nll(x),'count_RPS':x.rps,'any_Brier':(x.p_any-x.k.ge(1))**2,'multiple_Brier':(x.p_multiple-x.k.ge(2))**2,'expected_count_MAE':abs(x.expected_count-x.k),'mean_p_any':x.p_any,'observed_any':x.k.ge(1)}
  if 'jnll' in x: metrics['joint_NLL']=x.jnll
  for key,v in metrics.items(): rows.append((name,pop,key,float(np.mean(v)),len(x)))
def compare_counts(a,b,label):
 a=a.sort_values('CRN').reset_index(drop=True); b=b.sort_values('CRN').reset_index(drop=True)
 if not a[['CRN','n','k']].equals(b[['CRN','n','k']]): raise RuntimeError('paired count cohort mismatch')
 m=a.n.ge(2); a=a[m]; b=b[m]; out={'comparison':label,'n':len(a)}
 for key,aa,bb in [('count_NLL',count_nll(a),count_nll(b)),('RPS',a.rps,b.rps),('any_Brier',(a.p_any-a.k.ge(1))**2,(b.p_any-b.k.ge(1))**2),('multiple_Brier',(a.p_multiple-a.k.ge(2))**2,(b.p_multiple-b.k.ge(2))**2)]:
  out[key]={'relative_gain':p.relative(aa,bb),'absolute_gain':float(np.mean(np.asarray(aa)-np.asarray(bb))),'CI':p.bootstrap(np.asarray(aa)-np.asarray(bb))}
 return out

def marginal_loss(df):
 z=df[df.complete]; y=z.target.to_numpy(); pr=z.p.to_numpy(); return float(-np.mean(y*np.log(pr)+(1-y)*np.log1p(-pr)))

def crash_marginal_sums(df,d):
 if not np.array_equal(df.CRN.to_numpy(str)[d.starts],d.crns): raise RuntimeError('marginal crash ordering mismatch')
 y=df.target.to_numpy(float); pr=df.p.to_numpy(float); loss=np.where(np.isfinite(y),-y*np.log(pr)-(1-y)*np.log1p(-pr),0.)
 return np.column_stack((np.add.reduceat(loss,d.starts)[d.complete],d.n[d.complete]))

def cluster_person_ci(base,new):
 # Person-weighted log loss, resample complete crashes, not individual rows.
 if base.shape!=new.shape or not np.array_equal(base[:,1],new[:,1]) or not len(base): raise RuntimeError('marginal paired cohort mismatch')
 delta=base[:,0]-new[:,0]; counts=base[:,1]; rng=np.random.default_rng(p.SEED); vals=[]
 for _ in range(p.BOOT):
  idx=rng.integers(0,len(delta),len(delta)); vals.append(float(delta[idx].sum()/counts[idx].sum()))
 return np.quantile(vals,[.025,.975]).tolist()

def run_all(source,run,device,threads,strict=True,epochs=EPOCHS,seeds=SEEDS,iterations=600,quadrature_device="cpu"):
 qdev=quadrature_device
 enc=p.cache(run/'encoder.pkl',lambda:fit_encoder(source,strict)); p.save_json(run/'encoder.json',enc); p.save_json(run/'direct_feature_manifest.json',{'columns':direct_columns(enc),'category_cap':DIRECT_LEVEL_CAP,'category_levels':{k:enc['levels'][k][:DIRECT_LEVEL_CAP] for k in enc['cats']},'other_levels':{k:len(enc['levels'][k][DIRECT_LEVEL_CAP:]) for k in enc['cats']},'training_vocab_only':True})
 train=[]; ids=set()
 for y in YEARS[:5]:
  f,c=get_year(source,y,strict); d=Roster(f,c,enc,keep_info=False); del f,c
  if ids.intersection(d.crns): raise RuntimeError('cross-year CRN collision')
  ids.update(d.crns); train.append(d); gc.collect()
 f,c=get_year(source,2021,strict); d21=Roster(f,c,enc); cal_ids=p.split_cal(c); verify_split(source/'split_2021.csv',c,cal_ids,required=strict); del f,c
 if ids.intersection(d21.crns): raise RuntimeError('cross-year CRN collision')
 ids.update(d21.crns)
 pred21={}; calibrations={}; histories={}; sizes={}
 for kind in ['flat','hier']:
  arr=[]
  for seed in seeds:
   model,hist,nparams=train_neural(train,enc,kind,seed,run,device,epochs); key=f'{kind}_{seed}'; histories[key]=hist; sizes[key]=nparams; raw=predict_neural(model,d21,device); arr.append(raw); calibrations[key]=calibrated(d21.info,raw,cal_ids); del model; gc.collect()
  raw=np.mean(arr,axis=0); calibrations[kind]=calibrated(d21.info,raw,cal_ids); pred21[kind]=frame_pred(d21,raw,calibrations[kind]); del arr
 if len(set(sizes.values()))!=1: raise RuntimeError('neural ablation parameter count mismatch')
 p.save_json(run/'neural_calibration.json',calibrations); p.save_json(run/'training_history.json',histories); p.save_json(run/'parameter_counts.json',sizes)
 direct=p.cache(run/'direct_models.pkl',lambda:fit_direct(train,enc,threads,iterations,run)); dc=p.cache(run/'direct_calibration.pkl',lambda:calibrate_direct(direct,d21,enc,cal_ids)); p.save_json(run/'direct_calibration.json',dc)
 del train; gc.collect()
 cb=load(source/'M2_expanded_model.pkl'); cbcal=load(source/'M2_expanded_calibration.pkl')[1]; fits={'CB_D1':load(source/'M2_expanded_D1.pkl'),'CB_D2':load(source/'M2_expanded_D2.pkl')}
 if cb[1]!=COLS: raise RuntimeError('CatBoost feature set mismatch')
 # Expanded D3 is a new matched-information statistical competitor, fitted exclusively in 2021.
 f,c=get_year(source,2021,strict); cb21=f[KEEP].copy(); cb21['p']=p.cal_apply(p.pred(cb,f),cbcal); del f,c
 dep=cb21[cb21.complete&~cb21.CRN.isin(cal_ids)]; b=p.build_patterns(dep); fits['CB_D3']=p.cache(run/'CB_D3.pkl',lambda:p.fit_dep(b,'D3',qdev,fits['CB_D2']['theta'])); parameter_summary={name:p.summarize_parameters(b,fit['kind'],fit,qdev) for name,fit in fits.items()}; del b,cb21,dep
 for kind in ['flat','hier']:
  x=pred21[kind]; b=p.build_patterns(x[x.complete&~x.CRN.isin(cal_ids)]); d1=p.cache(run/f'{kind}_D1.pkl',lambda:p.fit_dep(b,'D1',qdev)); fits[kind+'_D2']=p.cache(run/f'{kind}_D2.pkl',lambda:p.fit_dep(b,'D2',qdev,d1['theta'])); parameter_summary[kind+'_D2']=p.summarize_parameters(b,'D2',fits[kind+'_D2'],qdev); del b
 p.save_json(run/'dependence_parameters.json',fits); p.save_json(run/'dependence_scale_summary.json',parameter_summary); del pred21,d21; gc.collect()
 # Do not load 2022 until all new fitting is complete. 2022 is already explored.
 f,c=get_year(source,2022,strict); d=Roster(f,c,enc)
 if ids.intersection(d.crns): raise RuntimeError('cross-year CRN collision')
 # Sort CatBoost input to align with neural roster.
 f=f.sort_values(['CRN','UNIT_NUM','PERSON_NUM']).reset_index(drop=True); cbdf=frame_pred(d,p.pred(cb,f),cbcal); del f,c; gc.collect()
 preds={'CB':cbdf}; losses={'CB':marginal_loss(cbdf)}; seed_losses={}
 ev={'CB_D2':p.cache(run/'CB_D2_eval.pkl',lambda:evaluate_joint(cbdf,fits['CB_D2'],qdev,'CB_D2',run))}
 if strict:
  ref=REF['baseline_reproduction']; check={'marginal_logloss':losses['CB'],'joint_nll':float(ev['CB_D2'].loc[ev['CB_D2'].n>=2,'jnll'].mean()),'count_RPS':float(ev['CB_D2'].loc[ev['CB_D2'].n>=2,'rps'].mean()),'n_multi':int(ev['CB_D2'].n.ge(2).sum()),'n_complete':len(ev['CB_D2'])}
  ok=all(abs(check[k]-ref[k])<=5e-7 for k in ref)
  p.save_json(run/'baseline_reproduction.json',{'expected':ref,'observed':check,'passed':ok,'absolute_differences':{k:abs(check[k]-ref[k]) for k in ref},'absolute_tolerance':5e-7})
  if not ok: raise RuntimeError('Original expanded CatBoost D2 baseline did not reproduce')
 for kind in ['flat','hier']:
  arr=[]
  for seed in seeds:
   model=Net(enc,kind).to(device); state=torch_load(run/f'{kind}_{seed}.pt'); model.load_state_dict(state['model']); raw=predict_neural(model,d,device); arr.append(raw); key=f'{kind}_{seed}'; individual=frame_pred(d,raw,calibrations[key]); losses[key]=marginal_loss(individual); seed_losses[key]=crash_marginal_sums(individual,d); del model,state,individual
  preds[kind]=frame_pred(d,np.mean(arr,axis=0),calibrations[kind]); losses[kind]=marginal_loss(preds[kind]); del arr
 p.save_json(run/'marginal_logloss.json',losses)
 seed_report=[]
 for seed in seeds:
  a,b=f'flat_{seed}',f'hier_{seed}'; seed_report.append({'seed':seed,'flat_logloss':losses[a],'hier_logloss':losses[b],'hier_vs_flat_relative_gain':(losses[a]-losses[b])/losses[a],'hier_vs_flat_absolute_CI':cluster_person_ci(seed_losses[a],seed_losses[b]),'hier_vs_CB_relative_gain':(losses['CB']-losses[b])/losses['CB']})
 p.save_json(run/'seed_comparisons.json',seed_report); p.save_json(run/'marginal_comparisons.json',{'CB_vs_hier_ensemble':cluster_person_ci(crash_marginal_sums(preds['CB'],d),crash_marginal_sums(preds['hier'],d)),'flat_vs_hier_ensemble':cluster_person_ci(crash_marginal_sums(preds['flat'],d),crash_marginal_sums(preds['hier'],d))}); del seed_losses
 marginal=[]; bins=[]
 for name,z in preds.items():
  for pop,mask in [('complete',z.complete&z.target.notna()),('incomplete',~z.complete&z.target.notna()),('all_known',z.target.notna())]:
   x=z.loc[mask]; y=x.target.to_numpy(); pr=x.p.to_numpy()
   if not len(x): continue
   marginal.append((name,pop,len(x),float(-np.mean(y*np.log(pr)+(1-y)*np.log1p(-pr))),float(np.mean((pr-y)**2)),float(pr.mean()),float(y.mean())))
   b=pd.cut(pr,[-1e-12,.005,.01,.025,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True)
   for cat,g in pd.DataFrame({'p':pr,'y':y,'bin':b}).groupby('bin',observed=True): bins.append((name,pop,str(cat),len(g),float(g.p.mean()),float(g.y.mean())))
 pd.DataFrame(marginal,columns=['model','population','n','logloss','brier','mean_pred','observed']).to_csv(run/'marginal_metrics.csv',index=False)
 pd.DataFrame(bins,columns=['model','population','bin','n','mean_pred','observed']).to_csv(run/'marginal_calibration.csv',index=False)
 rows=[]
 for kind,x in preds.items():
  ev[kind+'_IND']=p.cache(run/f'{kind}_IND_eval.pkl',lambda:p.evaluate(p.build_patterns(x[x.complete]),'IND',{},qdev))
 for name,fit in fits.items():
  if name in ev: continue
  kind=name.split('_')[0]; ev[name]=p.cache(run/f'{name}_eval.pkl',lambda:evaluate_joint(preds[kind],fit,qdev,name,run))
 direct_ev=p.cache(run/'direct_eval.pkl',lambda:direct_eval(direct,dc,d,enc)); ev['direct_count']=direct_ev
 for name,x in ev.items(): add_metrics(name,x,rows)
 # Calibration of count distribution by fixed outcome bins and population.
 count_cal=[]
 for name,x in ev.items():
  for pop,z in [('all',x),('multi',x[x.n>=2])]:
   for k,label in [(0,'0'),(1,'1'),(2,'2'),(3,'3'),(4,'4+')]:
    obs=z.k.ge(k) if k==4 else z.k.eq(k); pred=[sum(a[k:]) if k==4 else (a[k] if k<len(a) else 0.) for a in z.distribution]; count_cal.append((name,pop,label,len(z),float(np.mean(pred)),float(obs.mean())))
 pd.DataFrame(count_cal,columns=['model','population','count','n','mean_probability','observed_frequency']).to_csv(run/'count_calibration.csv',index=False)
 for pop,x in [('all',direct_ev),('multi',direct_ev[direct_ev.n>=2])]: rows.append(('direct_C1',pop,'any_Brier',float(((x.p_c1-x.k.ge(1))**2).mean()),len(x)))
 pd.DataFrame(rows,columns=['model','population','metric','value','n']).to_csv(run/'metrics.csv',index=False)
 comparisons=[]
 for a,b in [('CB_IND','CB_D2'),('CB_D2','CB_D3'),('flat_IND','flat_D2'),('hier_IND','hier_D2'),('CB_D2','hier_D2'),('CB_D3','hier_D2'),('flat_D2','hier_D2'),('CB_IND','hier_IND'),('flat_IND','hier_IND')]: comparisons.append(p.comparison(ev[a],ev[b],a+' vs '+b))
 p.save_json(run/'joint_comparisons.json',comparisons)
 countcomps=[compare_counts(ev['direct_count'],ev[b],'direct_count vs '+b) for b in ['CB_D2','CB_D3','flat_D2','hier_D2']]; p.save_json(run/'count_comparisons.json',countcomps)
 main=next(a for a in comparisons if a['comparison']=='CB_D2 vs hier_D2'); rel=next(a for a in comparisons if a['comparison']=='flat_D2 vs hier_D2'); d3=next(a for a in comparisons if a['comparison']=='CB_D3 vs hier_D2'); cnt=countcomps[-1];
 z=ev['hier_D2'].merge(direct_ev[['CRN','p_c1']],on='CRN',validate='one_to_one'); assert len(z)==len(ev['hier_D2'])==len(direct_ev); z=z[z.n>=2]; direct_b=(z.p_c1-z.k.ge(1))**2; hier_b=(z.p_any-z.k.ge(1))**2; c1={'relative_gain':p.relative(direct_b,hier_b),'CI':p.bootstrap(direct_b-hier_b)}
 marginal_gain=(losses['CB']-losses['hier'])/losses['CB']; seed_wins=sum(losses[f'hier_{s}']<losses[f'flat_{s}'] for s in seeds)
 checks={'joint_vs_CB_D2':p.gate(main),'relational_vs_flat':rel['jnll_relative_gain']>=.005 and rel['jnll_CI'][0]>0,'marginal_vs_CB':marginal_gain>=.01,'seed_consistency_vs_flat':seed_wins>=2 if len(seeds)==3 else seed_wins==len(seeds),'not_worse_than_CB_D3_point':d3['jnll_gain']>=0,'D3_multistart_stable':bool(fits['CB_D3']['multistart_stable']),'count_RPS_vs_direct_point':cnt['RPS']['relative_gain']>=-.02,'any_Brier_vs_direct_C1_point':c1['relative_gain']>=-.02}
 decision={'decision':'NEURAL_FEASIBILITY_SUPPORTED_REVIEW_FOR_FINAL_PROTOCOL' if all(checks.values()) else 'NEURAL_FEASIBILITY_NOT_ESTABLISHED_REVIEW_STATISTICAL_PAPER','checks':checks,'marginal_relative_gain':marginal_gain,'paired_seed_marginal_logloss_wins':int(seed_wins),'direct_C1':c1,'2022_status':'exploratory development evidence; not independent final test','final_validation_started':False,'notes':'Point screens are not formal noninferiority. No automatic final-test access.'}; p.save_json(run/'GO_NO_GO.json',decision)
 (run/'SUMMARY.md').write_text('# Step 5 neural feasibility\n\n'+json.dumps(decision,indent=2)+'\n\nPrimary comparison:\n\n'+json.dumps(main,indent=2)+'\n',encoding='utf8')
 # Per-crash evaluation caches retain full distributions locally; not shared in review ZIP.
 return decision

def review_zip(run):
 names=['STEP5_FREEZE.md','run_metadata.json','GO_NO_GO.json','SUMMARY.md','metrics.csv','marginal_metrics.csv','marginal_calibration.csv','marginal_logloss.json','joint_comparisons.json','count_comparisons.json','training_history.json','parameter_counts.json','baseline_reproduction.json','dependence_parameters.json','neural_calibration.json','direct_calibration.json','direct_feature_manifest.json','seed_comparisons.json','marginal_comparisons.json','count_calibration.csv','dependence_scale_summary.json','stage_timings.jsonl','ERROR.txt']
 tmp=run/'REVIEW_RESULTS.tmp'
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for name in names+[q.name for q in run.glob('*_quadrature.json')]:
   if (run/name).exists(): z.write(run/name,name)
 os.replace(tmp,run/'REVIEW_RESULTS.zip')

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source-run',type=Path,default=p.OUTPUT/'Phase_1_4_Dependence_Pilot'/REF['source_id']); ap.add_argument('--output',type=Path,default=p.OUTPUT); ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); ap.add_argument('--quadrature-device',choices=['cpu','cuda'],default='cpu'); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--batch-elements',type=int,default=p.BATCH_ELEMENTS); args=ap.parse_args();
 if args.threads<1 or args.batch_elements<1: ap.error('threads and batch-elements must be positive')
 p.BATCH_ELEMENTS=args.batch_elements; source=args.source_run.resolve()
 if not source.is_dir(): raise FileNotFoundError(f'Original pilot directory missing: {source}')
 if not pathnorm.same(json_read(source/'run_metadata.json'),REF['original_metadata']): raise RuntimeError('original metadata differs')
 # Verify original recovered source model fingerprints before unpickling. Annual prep 2016–21 were not fingerprinted by recovery: record current hashes and verify counts/keys.
 names=[f'prep_{y}.pkl' for y in YEARS]+['M2_expanded_model.pkl','M2_expanded_calibration.pkl','M2_expanded_D1.pkl','M2_expanded_D2.pkl','split_2021.csv']; hashes={name:p.sha(source/name) for name in names}
 for name,digest in REF['checkpoint_hashes'].items():
  if name in hashes and hashes[name]!=digest: raise RuntimeError(f'original checkpoint changed: {name}')
 device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
 if (device=='cuda' or args.quadrature_device=='cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
 if device=='cuda' or args.quadrature_device=='cuda':
  try:
   a=torch.ones(2,device='cuda'); _=(a*a).sum().item(); torch.cuda.synchronize(); del a
  except Exception as exc:
   raise RuntimeError('Installed PyTorch/CUDA cannot execute a GPU kernel. Use --device cpu --quadrature-device cpu or install a compatible PyTorch build before starting a new run.') from exc
 torch.set_num_threads(args.threads); p.gh=stable_gh
 metadata={'version':VERSION,'source':str(source),'source_hashes':hashes,'code':{k:p.sha(HERE/k) for k in ['run_step5.py','run_pilot.py','run_recovery.py','audit_source.py','step5_reference.json','expected_source_metadata.json','STEP5_FREEZE.md']},'years':list(YEARS),'device':device,'quadrature_device':args.quadrature_device,'threads':args.threads,'batch_elements':args.batch_elements,'seeds':list(SEEDS),'epochs':EPOCHS,'batch':BATCH,'python':platform.python_version(),'packages':{k:version(k) for k in ['numpy','pandas','scipy','torch','catboost','psutil']},'raw_data_access':False,'platform':platform.platform(),'gpu':({'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),'torch_cuda':torch.version.cuda} if device=='cuda' or args.quadrature_device=='cuda' else None)}
 # Source checkpoint pickles are trusted local outputs; never load a third-party pickle.
 run=args.output/'Phase_5_Relational_Feasibility'/hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:16]; run.mkdir(parents=True,exist_ok=True); lock=run/'RUNNING.lock'
 with run_lock(lock):
  mp=run/'run_metadata.json'
  if mp.exists() and json_read(mp)!=metadata: raise RuntimeError('resume fingerprint mismatch')
  p.save_json(mp,metadata); (run/'STEP5_FREEZE.md').write_bytes((HERE/'STEP5_FREEZE.md').read_bytes()); p.STAGE_LOG=run/'stage_timings.jsonl'; p.log(f'RUN {run} on {device}')
  try: run_all(source,run,device,args.threads,quadrature_device=args.quadrature_device); (run/'ERROR.txt').unlink(missing_ok=True)
  except (Exception,KeyboardInterrupt) as e:
   (run/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf8'); p.save_json(run/'GO_NO_GO.json',{'decision':'INVALID_OR_INCOMPLETE','error':str(e),'final_validation_started':False}); raise
  finally: review_zip(run)
  p.log(f'DONE: {run / "REVIEW_RESULTS.zip"}')
  p.STAGE_LOG=None
if __name__=='__main__': main()
