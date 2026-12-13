"""Outcome-independent, audit-bound exclusion of one invalid 2024 crash roster."""
from pathlib import Path
from types import FunctionType
import json
import audit_source as audit
import run_pilot as p

H=Path(__file__).resolve().parent

def preprocess(root,year,source,original,reference=None):
    if year!=2024:
        return original(root,year)
    ref=reference if reference is not None else json.loads((H/'KEY_AUDIT_2024_REFERENCE.json').read_text(encoding='utf8'))
    sources={t:source(root,year,t) for t in p.CORE}
    if any(v is None for v in sources.values()):
        return original(root,year)
    def identity(src): return (p.sha(src[0]),src[1])
    expected={t:(v['sha256'],v['member']) for t,v in ref.items()}
    actual={t:identity(src) for t,src in sources.items()}
    # No exception for a different extract: the original strict key checks apply.
    if actual!=expected:
        return original(root,year)
    # Re-identify the defect from key/role data only, before outcome extraction.
    data={}
    for t,src in sources.items():
        cols=audit.KEYS[t]+({'CRASH':['CRASH_YEAR','PERSON_COUNT','TOTAL_UNITS'],'PERSON':['PERSON_TYPE','NON_MOTORIST'],'VEHICLE':['PEOPLE_IN_UNIT','UNIT_TYPE'],'ROADWAY':[]}[t])
        x,_=audit.read(src,usecols=lambda c:c.strip().upper() in cols)
        x.columns=x.columns.str.strip().str.upper()
        if set(x)!=set(cols) or len(x)!=ref[t]['rows'] or identity(src)!=expected[t]: raise RuntimeError('2024 audited source changed or schema/row count mismatch')
        keys=audit.KEYS[t]
        for k in keys: x[k]=audit.key(x[k])
        bad=x[keys].isna().any(axis=1)|x[keys].eq('0').fillna(False).any(axis=1)
        if x.duplicated(keys,keep=False).any(): raise RuntimeError('unexpected duplicate key in audited 2024 data')
        if t=='PERSON':
            z=x[bad]
            if len(z)!=1 or not z.PERSON_NUM.eq('0').all() or z[['CRN','UNIT_NUM']].isna().any().any() or z[['CRN','UNIT_NUM']].eq('0').any().any() or not audit.integer(z.PERSON_TYPE).eq(2).fillna(False).all() or not audit.integer(z.NON_MOTORIST).eq(0).fillna(False).all(): raise RuntimeError('audited 2024 zero-person-key pattern not reproduced')
            crn=str(z.CRN.iloc[0]); unit=str(z.UNIT_NUM.iloc[0])
        elif bad.any(): raise RuntimeError('unexpected invalid key in audited 2024 data')
        data[t]=x
    c,persons,v,road=[data[t] for t in p.CORE]
    if not audit.integer(c.CRASH_YEAR).eq(2024).fillna(False).all(): raise RuntimeError('2024 source year mismatch')
    for t in ('PERSON','VEHICLE','ROADWAY'):
        if not data[t].CRN.isin(c.CRN).all(): raise RuntimeError('unexpected orphan in audited data')
    if not persons.merge(v[['CRN','UNIT_NUM']],on=['CRN','UNIT_NUM'],how='left',indicator=True,validate='many_to_one')._merge.eq('both').all(): raise RuntimeError('unexpected person-unit orphan')
    affected={t:x[x.CRN.eq(crn)] for t,x in data.items()}; cc,pp,vv,rr=[affected[t] for t in p.CORE]
    if len(cc)!=1 or len(vv)!=2 or not audit.integer(cc.PERSON_COUNT).eq(len(pp)).fillna(False).all() or not audit.integer(cc.TOTAL_UNITS).eq(len(vv)).fillna(False).all(): raise RuntimeError('audited crash roster mismatch')
    observed=pp.groupby('UNIT_NUM').size(); expected_occ=audit.integer(vv.PEOPLE_IN_UNIT)
    if not expected_occ.eq(vv.UNIT_NUM.map(observed).fillna(0)).fillna(False).all() or not audit.integer(vv.loc[vv.UNIT_NUM.eq(unit),'UNIT_TYPE']).eq(2).fillna(False).all(): raise RuntimeError('audited unit roster mismatch')
    removed={t:len(x) for t,x in affected.items()}
    # Do not mutate source files, IDs, labels, or the archived preprocessing implementation.
    del data,c,persons,v,road,affected,cc,pp,vv,rr
    def filtered_read(src,**kwargs):
        matches=[t for t,s in sources.items() if s==src]
        if len(matches)!=1: raise RuntimeError('unexpected source in 2024 preprocessing')
        t=matches[0]
        if identity(src)!=expected[t]: raise RuntimeError('audited 2024 bytes changed before preprocessing')
        x,enc=audit.read(src,**kwargs)
        if identity(src)!=expected[t] or len(x)!=ref[t]['rows']: raise RuntimeError('audited 2024 bytes changed during preprocessing')
        names=[k for k in x if k.strip().upper()=='CRN']
        if len(names)!=1: raise RuntimeError('missing unique CRN column')
        keep=~audit.key(x[names[0]]).eq(crn).fillna(False)
        if int((~keep).sum())!=removed[t]: raise RuntimeError('audited exclusion count changed')
        return x.loc[keep].reset_index(drop=True),enc
    frozen=FunctionType(p.preprocess.__code__,dict(p.preprocess.__globals__,source=source,read=filtered_read))
    f,c,stats,freq,diag=frozen(root,year)
    if crn in set(f.CRN) or crn in set(c.CRN): raise RuntimeError('excluded crash leaked into prepared cohort')
    if stats['raw_crashes']!=ref['CRASH']['rows']-1: raise RuntimeError('unexpected filtered crash count')
    stats['preprocessing_input_crashes']=stats['raw_crashes']; stats['raw_crashes']=ref['CRASH']['rows']
    stats['structural_key_exclusion']={'rule':'audit_bound_whole_crash_PERSON_NUM_zero','excluded_crashes':1,'removed_rows_by_table':removed,'source_sha256':{t:v['sha256'] for t,v in ref.items()},'outcome_independent':True,'raw_code_frequencies_and_classification_scope':'post_structural_exclusion'}
    return f,c,stats,freq,diag
