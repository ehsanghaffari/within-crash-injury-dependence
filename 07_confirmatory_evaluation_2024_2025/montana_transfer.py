"""Conditional MDT evaluation on independently verified, isolated normalized exports only.
Never open mixed 2016–2025 spreadsheets. No synthetic identifiers/counts accepted as evidence.
"""
from pathlib import Path
import hashlib,json,csv,io
import final_integrity as fi
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import run_pilot as p
import run_step5 as s
import run_step6 as a
import run_step6_final as f6
import run_2023 as r
import evaluation_checks as ec
from run_recovery import stable_gh
YEARS=tuple(range(2016,2023))
RESERVED=set('Carter Fallon Liberty Lincoln Missoula Park Pondera Richland Stillwater'.lower().split())|{'silver bow'}
COUNTIES=set('Beaverhead|Big Horn|Blaine|Broadwater|Carbon|Carter|Cascade|Chouteau|Custer|Daniels|Dawson|Deer Lodge|Fallon|Fergus|Flathead|Gallatin|Garfield|Glacier|Golden Valley|Granite|Hill|Jefferson|Judith Basin|Lake|Lewis and Clark|Liberty|Lincoln|Madison|McCone|Meagher|Mineral|Missoula|Musselshell|Park|Petroleum|Phillips|Pondera|Powder River|Powell|Prairie|Ravalli|Richland|Roosevelt|Rosebud|Sanders|Sheridan|Silver Bow|Stillwater|Sweet Grass|Teton|Toole|Treasure|Valley|Wheatland|Wibaux|Yellowstone'.lower().split('|'))-RESERVED
FIELDS={'crash':['crash_id','year','county','reported_people','reported_units','reported_K','reported_A','collision','weather','lighting','road_surface'], 'unit':['crash_id','year','county','unit_id','reported_people','vehicle_type','motor_unit'], 'person':['crash_id','year','county','unit_id','person_id','injury','role','motor_occupant']}
P_COLS=['c_COLLISION_TYPE','c_weather','c_lighting','c_road_surface','c_people','c_units','v_VEH_TYPE','v_occupancy','p_PERSON_TYPE','motor_flag']
C_COLS=['c_COLLISION_TYPE','c_weather','c_lighting','c_road_surface','c_people','c_units']
MIN_MULTI_KA=30

def paths(root,year):
    if year not in YEARS: raise ValueError('protected MDT year')
    root=Path(root); out={k:root/f'{k}_{year}.csv' for k in FIELDS}
    for k,v in out.items():
        if not v.is_file(): raise FileNotFoundError(f'missing isolated export {v.name}')
        if v.resolve()!=root.resolve()/v.name: raise RuntimeError('redirected MDT file refused')
    return out

def partition_keys(z,year):
    county=z.county.str.strip().str.lower(); yr=pd.to_numeric(z.year,errors='coerce')
    if not len(z) or not yr.eq(year).all() or not county.isin(COUNTIES).all() or z.crash_id.str.strip().eq('').any(): raise RuntimeError('ineligible or unknown MDT partition key; payload rejected')

def snapshots(root,year):
    files=paths(root,year); blobs={}; hashes={}
    # Parse partition projections from the exact immutable bytes later used for payload parsing.
    # Only pre-isolated exports are allowed; 2022 is not opened until local freeze exists.
    for k,v in files.items():
        blob=v.read_bytes(); h=hashlib.sha256(blob).hexdigest()
        with io.TextIOWrapper(io.BytesIO(blob),encoding='utf-8-sig',newline='') as fh: header=next(csv.reader(fh))
        if len(header)!=len(set(header)) or not set(FIELDS[k]).issubset(header): raise RuntimeError(f'{k} missing or duplicate required fields')
        z=pd.read_csv(io.BytesIO(blob),usecols=['crash_id','year','county'],dtype=str,keep_default_na=False); partition_keys(z,year)
        blobs[k]=blob; hashes[k]=h
    verify_input_hashes(files,hashes)
    return files,blobs,hashes

def verify_input_hashes(files,hashes):
    if {k:p.sha(v) for k,v in files.items()}!=hashes: raise RuntimeError('MDT input changed during reading')

def partition_check(root,year):
    files,_,_=snapshots(root,year); return files

def partition_hashes(root,year):
    _,_,hashes=snapshots(root,year); return hashes

def read_year(root,year,expected=None,holdout_record=None):
    files,blobs,hashes=snapshots(root,year)
    if expected is not None and hashes!=expected: raise RuntimeError('MDT input differs from recorded bytes')
    if holdout_record is not None:
        if holdout_record.exists():
            if fi.read_json(holdout_record)!=hashes: raise RuntimeError('MDT holdout differs from first frozen evaluation')
        else: p.save_json(holdout_record,hashes)
    tables={}
    for k,blob in blobs.items():
        t=pd.read_csv(io.BytesIO(blob),usecols=FIELDS[k],dtype=str,keep_default_na=False); t=t.apply(lambda col:col.str.strip()); t.county=t.county.str.lower()
        partition_keys(t,year); tables[k]=t
    verify_input_hashes(files,hashes)
    return tables,hashes

def prep(t,year,person_id_scope="crash_unit"):
    c,u,f=[t[k].copy() for k in ['crash','unit','person']]
    for z,keys in [(c,['crash_id']),(u,['crash_id','unit_id']),(f,['crash_id','unit_id','person_id'])]:
        if z[keys].eq('').any().any() or z.duplicated(keys).any(): raise RuntimeError('invalid/duplicate MDT entity keys')
        if not pd.to_numeric(z.year,errors='coerce').eq(year).all() or not z.county.isin(COUNTIES).all(): raise RuntimeError('protected or invalid key')
    if person_id_scope not in ('crash_unit','crash'): raise RuntimeError('invalid source person identifier scope')
    if person_id_scope=='crash' and f.duplicated(['crash_id','person_id']).any(): raise RuntimeError('duplicate crash-scoped person identifier')
    def ints(z,cols):
        for k in cols:
            v=pd.to_numeric(z[k],errors='coerce');
            if v.isna().any() or (v<0).any() or (v%1!=0).any(): raise RuntimeError('invalid independently reported count: '+k)
            z[k]=v.astype(int)
    ints(c,['reported_people','reported_units','reported_K','reported_A']); ints(u,['reported_people'])
    if not f.injury.isin(['K','A','B','C','O','U']).all(): raise RuntimeError('undocumented normalized injury label')
    if not f.role.isin(['driver','passenger','nonmotor','other','unknown']).all() or not f.motor_occupant.isin(['0','1']).all() or not u.motor_unit.isin(['0','1']).all(): raise RuntimeError('undocumented role/motor flag')
    for z in [u,f]:
        q=z.merge(c[['crash_id','county']],on='crash_id',how='left',suffixes=('','_c'),validate='many_to_one')
        if not q.county.eq(q.county_c).all(): raise RuntimeError('orphan or cross-county MDT record')
    f=f.merge(u[['crash_id','unit_id','reported_people','vehicle_type','motor_unit']],on=['crash_id','unit_id'],how='left',validate='many_to_one',indicator=True)
    if not f._merge.eq('both').all(): raise RuntimeError('orphan MDT person')
    if (f.motor_occupant.eq('1')&(~f.motor_unit.eq('1')|~f.role.isin(['driver','passenger']))).any(): raise RuntimeError('incompatible motor eligibility')
    up=u.join(f.groupby(['crash_id','unit_id']).size().rename('actual'),on=['crash_id','unit_id']); up['ok']=up.reported_people.eq(up.actual.fillna(0))
    f['target']=f.injury.map({'K':1.,'A':1.,'B':0.,'C':0.,'O':0.}); f['K']=f.injury.eq('K'); f['A']=f.injury.eq('A')
    pg=f.groupby('crash_id').agg(n=('target','size'),known=('target','count'),K=('K','sum'),A=('A','sum')); ug=up.groupby('crash_id').agg(units=('unit_id','size'),unit_ok=('ok','all'))
    c=c.join(pg,on='crash_id').join(ug,on='crash_id'); c['verified']=c.reported_people.eq(c.n)&c.reported_units.eq(c.units)&c.unit_ok.fillna(False)&c.n.gt(0)&c.units.gt(0)
    if (c.verified & (~c.reported_K.eq(c.K)|~c.reported_A.eq(c.A))).any(): raise RuntimeError('MDT verified injury totals disagree with independent crash totals')
    c['complete']=c.verified&c.n.eq(c.known); stats={'year':year,'raw_crashes':len(c),'verified':int(c.verified.sum()),'complete':int(c.complete.sum()),'multi_complete':int((c.complete&c.n.ge(2)).sum()),'multiple_KA_complete':int((c.complete&(c.K+c.A).ge(2)).sum())}
    c=c[c.verified].copy(); f=f[f.crash_id.isin(c.crash_id)].copy()
    f=f.merge(c[['crash_id','complete','n','units','collision','weather','lighting','road_surface']],on='crash_id',validate='many_to_one'); f=f.rename(columns={'crash_id':'CRN','unit_id':'UNIT_NUM','person_id':'PERSON_NUM','collision':'c_COLLISION_TYPE','weather':'c_weather','lighting':'c_lighting','road_surface':'c_road_surface','n':'c_people','units':'c_units','vehicle_type':'v_VEH_TYPE','reported_people':'v_occupancy'})
    f['motor']=f.motor_occupant.eq('1'); f['motor_flag']=f.motor.astype(int); f['p_PERSON_TYPE']=f.role.map({'driver':'1','passenger':'2','nonmotor':'7','other':'8','unknown':'9'}); f['p_SEAT_POSITION']='unknown'; f['c_URBAN_RURAL']='unknown'; f['year']=year
    # D1/D2 are constant-scale; urban/seat placeholder not used for fitted predictors or factors.
    c=c.rename(columns={'crash_id':'CRN','collision':'c_COLLISION_TYPE','weather':'c_weather','lighting':'c_lighting','road_surface':'c_road_surface','n':'c_people','units':'c_units'}); c['year']=year; c['k']=(c.K+c.A).astype(int); c['target']=c.k.gt(0).astype(int)
    return f,c,stats

def fit(x,y,cols,threads):
    if not len(x) or len(np.unique(y))!=2: raise RuntimeError('insufficient two-class MDT training support')
    m=CatBoostClassifier(iterations=600,depth=7,learning_rate=.08,l2_leaf_reg=5,loss_function='Logloss',random_seed=p.SEED,thread_count=threads,allow_writing_files=False,verbose=100,task_type='CPU'); m.fit(x[cols],y,cat_features=[i for i,k in enumerate(cols) if pd.api.types.is_string_dtype(x[k]) or pd.api.types.is_object_dtype(x[k])]); return m,cols

def hazard(c,training):
    return s.hazard_rows(c[C_COLS].reset_index(drop=True),c.c_people.to_numpy(int),c.k.to_numpy(int) if training else None)

def direct_eval(c,models,cal):
    c=c[c.complete].sort_values('CRN').reset_index(drop=True); x,_=hazard(c,False); hp=p.cal_apply(p.pred(models['C2'],x),cal['C2']); cp=p.cal_apply(p.pred(models['C1'],c),cal['C1']); rows=[]; off=0
    for i,row in enumerate(c.itertuples()):
        n=int(row.c_people); k=int(row.k); sv=np.r_[1.,np.cumprod(hp[off:off+n]),0.]; off+=n; d=sv[:-1]-sv[1:]; rows.append((row.CRN,n,k,float(np.sum((np.cumsum(d)[:-1]-(np.arange(n)>=k))**2)),float(1-d[0]),float(d[2:].sum()),float(d@np.arange(n+1)),d.tolist(),float(cp[i])))
    return pd.DataFrame(rows,columns=['CRN','n','k','rps','p_any','p_multiple','expected_count','distribution','p_c1'])

def execute(root,out,pa,threads,storage=None):
    with fi.strict_scores():
        return _execute(root,out,pa,threads,storage)

def _execute(root,out,pa,threads,storage):
    # Contract requires independently supplied provenance, not an approval/signature.
    root=Path(root); out=Path(out); status=out/'STATUS.json'; provenance=root/'SOURCE_PROVENANCE.json'
    if not provenance.is_file() or not all((root/f'{k}_{y}.csv').is_file() for k in FIELDS for y in YEARS):
        result={'status':'MDT_SKIPPED_INCOMPATIBLE_INPUT','reason':'Eligible-only normalized exports and independent roster totals/person identifiers unavailable. Mixed workbooks not opened.','MDT_records_accessed':False,'MDT_training':False}; p.save_json(status,result); return result
    prov_bytes=provenance.read_bytes(); prov_hash=hashlib.sha256(prov_bytes).hexdigest(); pr=json.loads(prov_bytes.decode('utf8'))
    required=['provider','source_reference','injury_code_dictionary','person_id_source','crash_person_count_source','crash_unit_count_source','unit_person_count_source','crash_K_A_count_source','motor_eligibility_source','partition_export_method']
    if any(not isinstance(pr.get(k),str) or not pr[k].strip() for k in required): raise RuntimeError('incomplete independent MDT source provenance')
    # All outputs/checkpoints tied to actual development input bytes and the PA fitted parameters.
    person_id_scope=pr.get('person_id_scope','crash_unit')
    if person_id_scope not in ('crash_unit','crash'): raise RuntimeError('invalid person_id_scope in provenance')
    storage=Path(storage) if storage is not None else out; storage.mkdir(parents=True,exist_ok=True)
    with s.run_lock(storage/'MDT_RUNNING.lock'):
        hashes={str(y):partition_hashes(root,y) for y in YEARS[:6]}
        meta={'development_input_hashes':hashes,'provenance_sha256':prov_hash,'person_id_scope':person_id_scope,'PA_D1_D2':{k:pa[k]['theta'] for k in ['D1','D2']},'protocol_sha256':p.sha(Path(__file__).with_name('MDT_INPUT_CONTRACT.md')),'code_sha256':p.sha(Path(__file__)),'integrity_code_sha256':p.sha(Path(fi.__file__)),'threads':threads,'environment':f6.software_environment()}
        ident=fi.identity(meta); cache_dir=storage/('cache_'+ident[:16]); anchor=storage/'FROZEN_MDT.json'; frozen=fi.read_json(anchor) if anchor.is_file() else None
        if frozen is not None:
            if frozen.get('identity')!=ident or frozen.get('development_metadata')!=meta: raise RuntimeError('MDT frozen development identity changed; no refit after freeze')
            fi.verify_hashes(cache_dir,frozen['checkpoint_sha256'])
        elif (storage/'MDT_HOLDOUT_HASHES.json').exists(): raise RuntimeError('MDT holdout history exists but model freeze record is missing')
        cache_dir.mkdir(exist_ok=True)
        cohorts=[]; seen=set(); training=[]; crashes=[]
        for y in YEARS[:6]:
            t,h=read_year(root,y,expected=hashes[str(y)])
            if seen&set(t['crash'].crash_id): raise RuntimeError('cross-year MDT key collision')
            seen.update(t['crash'].crash_id); f,c,st=prep(t,y,person_id_scope); cohorts.append(st)
            if y<2021 and frozen is None: training.append(f); crashes.append(c)
        def get(name,fn): return fi.verified_cache(cache_dir/name,fn,cache_dir,ident,allow_new=frozen is None)
        if frozen is None:
            train=pd.concat(training,ignore_index=True); tc=pd.concat(crashes,ignore_index=True); tc=tc[tc.complete].copy(); tr=train[train.target.notna()]
            mod=get('marginal.pkl',lambda:fit(tr,tr.target.astype(int),P_COLS,threads)); c1=get('C1.pkl',lambda:fit(tc,tc.target,C_COLS,threads)); hx,hy=hazard(tc,True); c2=get('C2.pkl',lambda:fit(hx,hy,C_COLS+['threshold'],threads))
            ids=p.split_cal(c); mask=f.complete&f.CRN.isin(ids); cm=c.complete&c.CRN.isin(ids); calx=c[cm]; hx,hy=hazard(calx,True)
            cal={'person':s.checked_calibrate(p.pred(mod,f[mask]),f.loc[mask,'target']).tolist(),'C1':s.checked_calibrate(p.pred(c1,calx),calx.target).tolist(),'C2':s.checked_calibrate(p.pred(c2,hx),hy).tolist()}
            dep=f[f.complete&~f.CRN.isin(ids)].copy(); dep['p']=p.cal_apply(p.pred(mod,dep),cal['person']); dcounts=dep.groupby('CRN').target.sum()
            if int(dcounts.ge(2).sum())<MIN_MULTI_KA: raise RuntimeError('insufficient 2021 dependence-subset multiple-KA support')
            p.gh=stable_gh; batches=p.build_patterns(dep); d1=get('D1.pkl',lambda:p.fit_dep(batches,'D1','cpu')); d2=get('D2.pkl',lambda:p.fit_dep(batches,'D2','cpu',d1['theta']))
            names=['marginal.pkl','C1.pkl','C2.pkl','D1.pkl','D2.pkl']; artifacts=[cache_dir/n for n in names]; artifacts += [fi.sidecar(v) for v in artifacts]
            frozen={'identity':ident,'calibration':cal,'local_D1':d1,'local_D2':d2,'PA_transferred_D1':pa['D1'],'PA_transferred_D2':pa['D2'],'development_metadata':meta,'checkpoint_sha256':{v.name:p.sha(v) for v in artifacts}}
            p.save_json(anchor,frozen)
        else:
            def forbidden(): raise RuntimeError('MDT training prohibited after freeze')
            mod,c1,c2,d1,d2=[get(k,forbidden) for k in ['marginal.pkl','C1.pkl','C2.pkl','D1.pkl','D2.pkl']]; cal=frozen['calibration']
            if d1!=frozen['local_D1'] or d2!=frozen['local_D2']: raise RuntimeError('MDT frozen dependence objects mismatch')
        fi.verify_hashes(cache_dir,frozen['checkpoint_sha256']); p.save_json(out/'frozen_MDT_parameters.json',frozen)
        if p.sha(provenance)!=prov_hash: raise RuntimeError('MDT provenance changed')
        # First access to the holdout occurs after local models, calibration and dependence are frozen.
        t,h=read_year(root,2022,holdout_record=storage/'MDT_HOLDOUT_HASHES.json')
        if seen&set(t['crash'].crash_id): raise RuntimeError('MDT holdout crash overlap')
        f,c,st=prep(t,2022,person_id_scope); cohorts.append(st); pd.DataFrame(cohorts).to_csv(out/'MDT_cohort_counts.csv',index=False); p.save_json(out/'MDT_holdout_hashes.json',h)
        if st['multiple_KA_complete']<MIN_MULTI_KA or st['multi_complete']==0:
            result={'status':'MDT_INSUFFICIENT_HOLDOUT_EVENTS','MDT_training':True,'MDT_records_accessed':True,'minimum_multiple_KA':MIN_MULTI_KA,'observed_multiple_KA':st['multiple_KA_complete']}; p.save_json(status,result); return result
        # Evaluation cache keyed by holdout bytes as well as frozen local models.
        eval_identity=fi.identity({'frozen':frozen,'holdout':h}); evdir=cache_dir/('test_'+eval_identity[:16]); evdir.mkdir(exist_ok=True); z=f.copy(); z['p']=p.cal_apply(p.pred(mod,z),cal['person']); b=a.group_bounds(z); direct=direct_eval(c,{'C1':c1,'C2':c2},cal); a.check_ev(direct,b)
        scores=[]; comparisons=[]; coh=[]; cond=[]; units=[]; uc=[]; pair=[]; pc=[]; geography=[]; rankings=[]; marg,mb=r.marginal_report(z,'MDT_local_marginals'); pd.DataFrame(marg).to_csv(out/'MDT_marginal_scores.csv',index=False); pd.DataFrame(mb).to_csv(out/'MDT_marginal_calibration.csv',index=False)
        s.add_metrics('MDT_direct_C2',direct,scores); direct_c1=direct[['CRN','p_c1']].rename(columns={'p_c1':'C1'}); ni=[]; local_transfer={}
        for pop,g in [('all',direct),('multi',direct[direct.n>=2])]: scores.append(('MDT_direct_C1',pop,'any_Brier',float(((g.p_c1-g.k.gt(0))**2).mean()),len(g)))
        for tag,fits in [('local',{'IND':{},'D1':d1,'D2':d2}),('PA_transferred',{'IND':{},'D1':pa['D1'],'D2':pa['D2']})]:
            with fi.cache_scope(evdir,eval_identity):
                e={k:r.joint(z,k,v,evdir,tag+'_'+k) for k,v in fits.items()}
            local_transfer[tag]=e
            for k,v in e.items(): s.add_metrics(tag+'_'+k,v,scores)
            x=r.align(b,e,direct_c1,[0.,1.],direct).drop(columns='C3'); label='MDT_'+tag
            for pop,g in [('all',x),('multi',x[x.n>=2])]:
                coh+=f6.coherence_report(g,label,pop); ni.append({'configuration':tag,'population':pop,**f6.relative_ni(g.y,g.D2,g.C1)})
                for k in ['IND','D1','D2','C1','C2']:
                    geography.append({'configuration':tag,'population':pop,'model':k,'n':len(g),'observed':int(g.y.sum()),'expected':float(g[k].sum()),'signed_bias_pp':100*float((g[k]-g.y).mean())})
            f6.enforce_coherence(coh); cond+=f6.conditional_scores(z,fits,label); ur,us,ch=f6.unit_counts(z,fits,label); units+=ur; uc+=ch
            for k,sm in us:
                diff=abs(sm.reindex(e[k].CRN.to_numpy())-e[k].set_index('CRN').expected_count)
                if diff.isna().any() or diff.max()>2*p.QTOL['max_mean_error']: raise RuntimeError('MDT unit/crash expected counts differ')
            pr,ch=ec.pair_report(z,fits,label); pair+=pr; pc+=ch; comparisons+=[p.comparison(e['IND'],e[k],label+' IND vs '+k) for k in ['D1','D2']]
            geo=c[['CRN','county']].rename(columns={'county':'COUNTY'}).assign(DISTRICT=pd.NA); gr,rr=f6.geographic(x,geo,label); rankings.extend([q for q in rr if q['grouping']=='COUNTY']); pd.DataFrame([q for q in gr if q['grouping']=='COUNTY']).to_csv(out/f'MDT_{tag}_county_counts.csv',index=False)
        comparisons.append(p.comparison(local_transfer['local']['D2'],local_transfer['PA_transferred']['D2'],'local D2 vs transferred D2'))
        pd.DataFrame(scores,columns=['model','population','metric','value','n']).to_csv(out/'MDT_joint_scores.csv',index=False); pd.DataFrame(coh).to_csv(out/'MDT_coherence.csv',index=False); pd.DataFrame(units).to_csv(out/'MDT_unit_scores.csv',index=False); pd.DataFrame(geography).to_csv(out/'MDT_aggregate_counts.csv',index=False); pd.DataFrame(rankings).to_csv(out/'MDT_county_rankings.csv',index=False); pd.DataFrame([q for q in a.residual_diagnostics(z,'MDT_local_marginals') if q['pair_type']!='same_seat_1_vs_other']).to_csv(out/'MDT_residual_dependence.csv',index=False)
        for file,obj in [('comparisons',comparisons),('noninferiority_descriptive',ni),('conditional_scores',cond),('unit_quadrature',uc),('pair_scores',pair),('pair_quadrature',pc)]: p.save_json(out/f'MDT_{file}.json',obj)
        if p.sha(provenance)!=prov_hash or {k:p.sha(v) for k,v in paths(root,2022).items()}!=h or any({k:p.sha(v) for k,v in paths(root,y).items()}!=hashes[str(y)] for y in YEARS[:6]): raise RuntimeError('MDT inputs changed during run')
        result={'status':'MDT_COMPLETE','MDT_training':True,'MDT_records_accessed':True,'scope':'eligible counties 2016–2022; external transfer of dependence only','primary_PA_claim_unchanged':True,'development_identity':ident,'evaluation_identity':eval_identity}; p.save_json(status,result); return result
