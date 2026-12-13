"""PennDOT-MDT project | Protocol v0.4 | audit only, 2016-2022.
No modeling, no Montana reads, no 2023-2025 reads, no source writes.
"""
from __future__ import annotations
import argparse, hashlib, json, logging, os, platform, re, sys, traceback, zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('PENNDOT_DATA_DIR', 'data'))
OUTPUT = Path(os.environ.get('PENNDOT_OUTPUT_DIR', 'output'))
YEARS = tuple(range(2016, 2023))
VERSION = '0.4.2'
CORE = ('CRASH','PERSON','VEHICLE','ROADWAY')
TABLES = CORE + ('FLAGS','COMMVEH','CYCLE','TRAILVEH')
MOTOR = {1,2,3,5,6}  # 2023 dictionary, provisional for historical extracts
NONMOTOR = {11,21,31,32,33,51} # other/non-road-motor/phantom units, no vehicle effect
KNOWN = {0,1,2,3,4}
KA = {1,2}
MISSING = {'','NA','N/A','NULL','NAN','NONE','<NA>'}
KEYS = {'CRASH':['CRN'], 'PERSON':['CRN','UNIT_NUM','PERSON_NUM'], 'VEHICLE':['CRN','UNIT_NUM'], 'ROADWAY':['CRN','RDWY_SEQ_NUM']}
REQUIRED = {'CRASH':['CRN','CRASH_YEAR','PERSON_COUNT','TOTAL_UNITS','MAX_SEVERITY_LEVEL'], 'PERSON':['CRN','UNIT_NUM','PERSON_NUM','INJ_SEVERITY','PERSON_TYPE','RESTRAINT_HELMET'], 'VEHICLE':['CRN','UNIT_NUM','UNIT_TYPE','PEOPLE_IN_UNIT'], 'ROADWAY':['CRN','RDWY_SEQ_NUM','SPEED_LIMIT']}
FEATURES = {
 'CRASH': {'candidate':'CRASH_MONTH DAY_OF_WEEK HOUR_OF_DAY ILLUMINATION WEATHER1 COLLISION_TYPE URBAN_RURAL LOCATION_TYPE RELATION_TO_ROAD TCD_TYPE TCD_FUNC_CD WORK_ZONE_IND', 'drift_exclude':'ROAD_CONDITION INTERSECT_TYPE SECONDARY_CRASH INTERSECTION_RELATED WEATHER2 RDWY_SURF_TYPE_CD EST_HRS_CLOSED ROADWAY_CLEARED', 'roster':'PERSON_COUNT TOTAL_UNITS VEHICLE_COUNT NONMOTR_COUNT', 'outcome_exclude':'MAX_SEVERITY_LEVEL FATAL_COUNT SUSP_SERIOUS_INJ_COUNT SUSP_MINOR_INJ_COUNT POSSIBLE_INJ_COUNT UNK_INJ_DEG_COUNT UNK_INJ_PER_COUNT INJURY_COUNT TOT_INJ_COUNT UNBELTED_OCC_COUNT BELTED_DEATH_COUNT BELTED_SUSP_SERIOUS_INJ_COUNT', 'domain_audit':'CRASH_YEAR COUNTY DISTRICT'},
 'PERSON': {'candidate':'AGE SEX PERSON_TYPE SEAT_POSITION', 'sensitivity_only':'RESTRAINT_HELMET', 'drift_exclude':'AIRBAG1 AIRBAG2 AIRBAG3 AIRBAG4 TRANSPORTED_BY', 'postcrash_exclude':'EJECTION_IND EXTRIC_IND TRANSPORTED', 'outcome_exclude':'INJ_SEVERITY', 'classification_audit':'NON_MOTORIST VULNERABLE_ROAD_USER'},
 'VEHICLE': {'candidate':'UNIT_TYPE VEH_TYPE BODY_TYPE MODEL_YR COMM_VEH_IND SPECIAL_USAGE', 'drift_exclude':'VEH_MOVEMENT VIN_ENG_FUEL_CD TRL_VEH_CNT RDWY_ALIGNMENT', 'investigative_review':'TRAVEL_SPD IMPACT_POINT', 'outcome_exclude':'PRIN_IMP_PT UNDER_RIDE_IND DAMAGE_IND TOW_IND', 'roster':'PEOPLE_IN_UNIT', 'classification_audit':'NON_MOTORIST'},
 'ROADWAY': {'candidate_aggregate':'SPEED_LIMIT LANE_COUNT ACCESS_CTRL ROAD_OWNER', 'identifier':'RDWY_SEQ_NUM ROUTE SEGMENT'},
 'FLAGS': {'outcome_exclude':'FATAL FATAL_OR_SUSP_SERIOUS_INJ INJURY INJURY_OR_FATAL SUSPECTED_SERIOUS_INJURY UNBELTED', 'derived_exclude':'INTERSECTION_RELATED ALCOHOL_RELATED IMPAIRED_DRIVER SPEEDING_RELATED'},
}
FILES = ['01_table_inventory.csv','02_linkage_audit.csv','03_roster_completeness.csv','04_entity_distributions.csv','05_KA_count_distribution.csv','06_pair_statistics.csv','07_unknown_injury_audit.csv','08_severity_agreement.csv','09_feature_availability.csv','10_restraint_audit.csv','11_roadway_audit.csv','12_eligibility_flow.csv','13_code_frequencies.csv','14_selection_bias.csv','15_event_support.csv','16_injury_count_reconciliation.csv','17_classification_conflicts.csv','18_cohort_comparison.csv','19_temporal_feature_drift.csv','20_stratified_event_support.csv','21_data_integrity_checks.csv']


def now(): return datetime.now(timezone.utc).isoformat()
def clean(s):
    s = s.astype('string').str.strip()
    return s.mask(s.str.upper().isin(MISSING))
def integer(s):
    s = clean(s)
    # Exact decimal identifiers, never floating point coercion of keys.
    return pd.to_numeric(s.where(s.str.fullmatch(r'[0-9]+(?:\.0+)?', na=False)), errors='coerce').astype('Int64')
def key(s):
    s=clean(s)
    return s.where(s.str.fullmatch(r'[0-9]+(?:\.0+)?',na=False)).str.replace(r'\.0+$','',regex=True).str.lstrip('0').replace('', '0')
def nsum(s): return int(s.fillna(False).sum())
def choose2(n): return n*(n-1)//2

def source(root, year, table):
    if year not in YEARS: raise ValueError('Protected year requested')
    names = [f'{table}_{year}.csv']
    if table == 'FLAGS': names.append(f'FLAG_{year}.csv')
    names = {x.lower() for x in names}
    folder = root / f'Statewide_{year}'
    candidates = []
    if folder.is_dir():
        # Search only the approved annual directory, never the dataset root recursively.
        candidates = [p for p in folder.rglob('*.csv') if p.name.lower() in names and p.is_file()]
    if not candidates:
        candidates = [p for p in (root / name for name in names) if p.is_file()]
        # Windows is case insensitive; support exact uppercase names on other platforms.
        candidates += [p for p in (root / name.upper().replace('.CSV','.csv') for name in names) if p.is_file() and p not in candidates]
    if len(candidates)>1: raise RuntimeError(f'Ambiguous sources: {year} {table}: {candidates}')
    if candidates:
        p=candidates[0]
        if p.resolve().name.lower() not in names or not p.resolve().is_relative_to(root.resolve()): raise RuntimeError(f'External link refused: {p}')
        # Also reject redirection to a different annual folder.
        for part in p.resolve().relative_to(root.resolve()).parts:
            if re.fullmatch(r'Statewide_20\d\d',part,re.I) and part.lower()!=f'statewide_{year}': raise RuntimeError('Wrong-year path')
        return (p,None)
    z=root/f'Statewide_{year}.zip'
    if z.is_file():
        if not z.resolve().is_relative_to(root.resolve()) or z.resolve().name.lower()!=z.name.lower(): raise RuntimeError('Redirected zip refused')
        with zipfile.ZipFile(z) as f:
            members=[x for x in f.namelist() if PurePosixPath(x.replace('\\','/')).name.lower() in names]
        if len(members)>1: raise RuntimeError(f'Ambiguous zip members: {z}: {members}')
        if members:
            parts=PurePosixPath(members[0].replace('\\','/')).parts
            if any(re.fullmatch(r'Statewide_20\d\d',part,re.I) and part.lower()!=f'statewide_{year}' for part in parts): raise RuntimeError('Wrong-year ZIP member path')
            return z,members[0]
    return None

def read(src, **kw):
    p,m=src
    for encoding in ('utf-8-sig','cp1252','latin1'):
        try:
            if m:
                with zipfile.ZipFile(p) as z, z.open(m) as f:
                    return pd.read_csv(f, dtype='string', keep_default_na=False, encoding=encoding, **kw),encoding
            return pd.read_csv(p,dtype='string',keep_default_na=False,encoding=encoding,**kw),encoding
        except UnicodeDecodeError: continue
    raise RuntimeError(f'Cannot decode {p}')

def schema(src):
    h,_=read(src,nrows=0)
    cols=[str(c).strip().upper() for c in h.columns]
    if len(set(cols))!=len(cols) or any(re.search(r'\.\d+$',c) for c in cols): raise RuntimeError(f'Duplicate/ambiguous headers: {src}')
    return cols

def emit(out, file, **row): out[file].append(row)

def audit(year, root):
    assert year in YEARS
    out=defaultdict(list)
    def add(i, **row): emit(out,FILES[i-1],year=year,**row)
    data={}
    for table in TABLES:
        src=source(root,year,table)
        if src is None:
            add(1,table=table,status='missing',rows=None,columns=None)
            if table in CORE: raise FileNotFoundError(f'{year} {table} not found (expected annual CSV or ZIP)')
            for role,cols in FEATURES.get(table,{}).items():
                for c in cols.split(): add(9,table=table,column=c,role=role,present=False,rows=None,blank_or_text_missing=None,missing_pct=None,distinct_nonblank=None)
            continue
        cols=schema(src)
        required=set(REQUIRED.get(table,[])); absent=required-set(cols)
        if absent: raise RuntimeError(f'{year} {table}: missing required columns {sorted(absent)}')
        roles={c:role for role,fields in FEATURES.get(table,{}).items() for c in fields.split()}
        select=required|set(roles)|{'CRN'}
        # Read only relevant columns, even for optional tables. No identifiers exported.
        df,enc=read(src,usecols=lambda c: str(c).strip().upper() in select)
        df.columns=df.columns.str.strip().str.upper()
        if not len(df): raise RuntimeError(f'Empty {year} {table}')
        st=src[0].stat()
        add(1,table=table,status='read',rows=len(df),columns=len(cols),headers='|'.join(cols),path=str(src[0]),zip_member=src[1],encoding=enc,source_bytes=st.st_size,mtime_ns=st.st_mtime_ns)
        for c,role in roles.items():
            if c not in df:
                add(9,table=table,column=c,role=role,present=False,rows=len(df),blank_or_text_missing=None,missing_pct=None,distinct_nonblank=None); continue
            s=clean(df[c]); miss=int(s.isna().sum())
            add(9,table=table,column=c,role=role,present=True,rows=len(df),blank_or_text_missing=miss,missing_pct=100*miss/len(df),distinct_nonblank=int(s.nunique()))
            if role in ('drift_exclude','sensitivity_only','classification_audit','outcome_exclude','roster','candidate','candidate_aggregate'):
                # Aggregate only; no high-cardinality IDs.
                for val,n in s.fillna('<MISSING>').value_counts().items(): add(13,table=table,column=c,code=str(val),count=int(n))
        if table in CORE:
            for col in KEYS[table]:
                raw=clean(df[col]); normalized=key(raw)
                variants=pd.DataFrame({'raw':raw,'norm':normalized}).dropna().drop_duplicates()
                colliding=variants.groupby('norm').size().gt(1)
                for lab,count in [('blank',raw.isna().sum()),('unparseable',(raw.notna()&normalized.isna()).sum()),('zero',normalized.eq('0').sum()),('normalization_variant_keys',colliding.sum()),('sequence_gt_99',nsum(integer(raw).gt(99)) if col!='CRN' else 0)]:
                    add(21,table=table,field=col,metric=lab,count=int(count),denominator=len(df))
                df[col]=normalized
            # Sequence gaps are diagnostics; zero IDs are not silently accepted as valid.
            if table!='CRASH':
                col=KEYS[table][-1]; seq=integer(df[col]); tmp=df.assign(_seq=seq).dropna(subset=KEYS[table]); gg=tmp.groupby(KEYS[table][:-1])._seq.agg(['min','max','nunique'])
                add(21,table=table,field=col,metric='groups_with_sequence_gap',count=nsum(gg['max']-gg['min']+1>gg['nunique']),denominator=len(gg))
            if table=='CRASH':
                bad=~integer(df.CRASH_YEAR).eq(year).fillna(False)
                if bad.any(): raise RuntimeError(f'Wrong/missing CRASH_YEAR in {year}: {int(bad.sum())} rows; refusing to proceed')
            data[table]=df
        del df
    # Linkage, with ALL duplicated-key records excluded rather than arbitrarily deduplicated.
    c,p,v,r=(data[t] for t in CORE)
    def metric(t, name, val): add(2,table=t,metric=name,count=int(val))
    clean_tables={}; bad_crashes=set()
    for t,df in data.items():
        keys=KEYS[t]; missing=df[keys].isna().any(axis=1)|df[keys].eq('0').fillna(False).any(axis=1); dup=df.duplicated(keys,keep=False)&~missing
        metric(t,'rows',len(df)); metric(t,'invalid_key_rows',missing.sum()); metric(t,'duplicate_key_rows',dup.sum()); metric(t,'duplicate_distinct_keys',len(df.loc[dup,keys].drop_duplicates()));
        if t!='ROADWAY': bad_crashes.update(df.loc[missing|dup,'CRN'].dropna().tolist())
        clean_tables[t]=df.loc[~missing&~dup].copy()
    c,p,v,r=(clean_tables[t] for t in CORE)
    crash_ids=set(c.CRN); raw_crash_ids=set(data['CRASH'].CRN.dropna())
    for t,df in [('PERSON',p),('VEHICLE',v),('ROADWAY',r)]:
        metric(t,'orphan_rows_no_raw_crash',(~df.CRN.isin(raw_crash_ids)).sum()); metric(t,'rows_without_unique_crash',(~df.CRN.isin(crash_ids)).sum())
    p=p[p.CRN.isin(crash_ids)].copy(); v=v[v.CRN.isin(crash_ids)].copy(); r=r[r.CRN.isin(crash_ids)].copy()
    v['unit_code']=integer(v.UNIT_TYPE)
    def flag(df):
        raw=clean(df['NON_MOTORIST']) if 'NON_MOTORIST' in df else pd.Series(pd.NA,index=df.index,dtype='string')
        code=integer(raw)
        return code.where(code.isin([0,1])),raw.notna()&~code.isin([0,1])
    v['vflag'],v['vflag_invalid']=flag(v)
    v['unit_conflict']=(v.unit_code.isin(MOTOR)&v.vflag.eq(1).fillna(False))|(v.unit_code.isin([11,31,32,33])&v.vflag.eq(0).fillna(False))
    v['unit_class_known']=v.unit_code.isin(MOTOR|NONMOTOR)&~v.unit_conflict&~v.vflag_invalid
    v['motor']=v.unit_code.isin(MOTOR)&v.unit_class_known
    for lab,cond in [('conflicting_unit_flag',v.unit_conflict),('unknown_unit_type',~v.unit_code.isin(MOTOR|NONMOTOR)),('missing_unit_flag',v.vflag.isna()&~v.vflag_invalid),('invalid_unit_flag',v.vflag_invalid)]:
        add(17,level='unit',metric=lab,records=nsum(cond),crashes=v.loc[cond,'CRN'].nunique(),denominator=len(v))
    v['expected_people']=integer(v.PEOPLE_IN_UNIT)
    p=p.merge(v[['CRN','UNIT_NUM','motor','unit_class_known','unit_code','vflag','vflag_invalid','unit_conflict']],on=['CRN','UNIT_NUM'],how='left',validate='many_to_one',indicator='unit_merge')
    unmatched=p.unit_merge.ne('both'); metric('PERSON','valid_person_keys_without_unique_unit',unmatched.sum()); bad_crashes.update(p.loc[unmatched,'CRN'])
    p['role']=integer(p.PERSON_TYPE); p['inj']=integer(p.INJ_SEVERITY)
    p['known']=p.inj.isin(KNOWN); p['ka']=p.inj.isin(KA); p['prior']=p.inj.eq(5).fillna(False); p['unknown']=~p.known&~p.prior
    p['pflag'],p['pflag_invalid']=flag(p)
    motor=p.motor.fillna(False).astype(bool); motor_role=p.role.isin([1,2]); pedestrian=p.role.eq(7).fillna(False)
    p['class_conflict']=(motor&(pedestrian|p.pflag.eq(1).fillna(False)))|(p.unit_code.isin([11,31,32,33])&p.pflag.eq(0).fillna(False))|(p.pflag.notna()&p.vflag.notna()&p.pflag.ne(p.vflag).fillna(False))|p.unit_conflict.fillna(False).astype(bool)|(p.unit_code.isin([31,32,33])&motor_role)
    # Missing flag is not a contradiction: historical flag availability varies. Roles 8/9 are unresolved.
    p['motor_occupant']=motor&motor_role&~p.class_conflict&~p.pflag_invalid
    nonmotor_role=(p.unit_code.eq(11).fillna(False)&motor_role)|(p.unit_code.isin([31,32,33])&pedestrian)|(p.unit_code.eq(21).fillna(False)&motor_role)
    p['unit_unclassified']=~p.unit_class_known.fillna(False).astype(bool)|~(p.motor_occupant|nonmotor_role)|p.class_conflict|p.pflag_invalid
    for lab,cond in [('conflicting_person_or_unit',p.class_conflict),('missing_person_flag',p.pflag.isna()&~p.pflag_invalid),('invalid_person_flag',p.pflag_invalid),('unknown_person_role',~p.role.isin([1,2,7])),('unresolved_classification',p.unit_unclassified),('confirmed_motor_occupant',p.motor_occupant)]:
        add(17,level='person',metric=lab,records=nsum(cond),crashes=p.loc[cond,'CRN'].nunique(),denominator=len(p))
    for (role,unit,pf,vf,conf,uncl),n in p.assign(_r=p.role.fillna(-1),_u=p.unit_code.fillna(-1),_p=p.pflag.fillna(-1),_v=p.vflag.fillna(-1)).groupby(['_r','_u','_p','_v','class_conflict','unit_unclassified']).size().items():
        add(17,level='person',metric='classification_crosstab',person_type=int(role),unit_type=int(unit),person_flag=int(pf),unit_flag=int(vf),conflict=bool(conf),unresolved=bool(uncl),records=int(n),denominator=len(p))
    p['severity_rank']=p.inj.map({0:0,4:1,3:2,2:3,1:4})
    metric('PERSON','unclassified_unit_or_occupant_rows',p.unit_unclassified.sum())
    # Counts include all distinct valid roster members, including unknown and prior death.
    obs=p.groupby(['CRN','UNIT_NUM']).size().rename('observed_people')
    v=v.join(obs,on=['CRN','UNIT_NUM']); v.observed_people=v.observed_people.fillna(0).astype(int)
    v['unit_count_match']=v.expected_people.notna()&v.expected_people.eq(v.observed_people).fillna(False)
    for name,mask in {'all_unique_units':pd.Series(True,index=v.index),'motor_units':v.motor,'other_known_units':v.unit_class_known&~v.motor,'unclassified_units':~v.unit_class_known}.items():
        x=v.loc[mask]; add(3,level='unit',population=name,records=len(x),expected_missing=int(x.expected_people.isna().sum()),exact_match=nsum(x.unit_count_match),observed_less=nsum(x.observed_people.lt(x.expected_people)),observed_more=nsum(x.observed_people.gt(x.expected_people)))
    unitagg=v.groupby('CRN').agg(n_units=('UNIT_NUM','size'),n_motor=('motor','sum'),all_unit_counts_match=('unit_count_match','all'),all_unit_types_known=('unit_class_known','all'))
    pagg=p.groupby('CRN').agg(n_people=('PERSON_NUM','size'),n_known=('known','sum'),n_ka=('ka','sum'),n_unknown=('unknown','sum'),n_prior=('prior','sum'),n_unclassified=('unit_unclassified','sum'),worst_rank=('severity_rank','max'))
    a=c.set_index('CRN').join(pagg).join(unitagg)
    a=a.join(r.groupby('CRN').size().rename('n_roadways'))
    nums=['n_people','n_known','n_ka','n_unknown','n_prior','n_unclassified','n_units','n_motor','n_roadways']; a[nums]=a[nums].fillna(0).astype(int)
    a['expected_people']=integer(a.PERSON_COUNT); a['expected_units']=integer(a.TOTAL_UNITS)
    a['person_match']=a.expected_people.notna()&a.expected_people.eq(a.n_people).fillna(False)
    a['unit_match']=a.expected_units.notna()&a.expected_units.eq(a.n_units).fillna(False)
    for field,expected,observed in [('person','expected_people','n_people'),('unit','expected_units','n_units')]:
        add(3,level='crash',population=field,records=len(a),expected_missing=int(a[expected].isna().sum()),exact_match=nsum(a[expected].eq(a[observed])),observed_less=nsum(a[observed].lt(a[expected])),observed_more=nsum(a[observed].gt(a[expected])))
    if 'VEHICLE_COUNT' in a:
        declared_motor=integer(a.VEHICLE_COUNT)
        add(3,level='crash',population='declared_vehicle_count_vs_confirmed_motor_units_diagnostic',records=len(a),expected_missing=int(declared_motor.isna().sum()),exact_match=nsum(declared_motor.eq(a.n_motor)),observed_less=nsum(a.n_motor.lt(declared_motor)),observed_more=nsum(a.n_motor.gt(declared_motor)))
    a['key_ok']=~a.index.isin(bad_crashes); a['unit_counts_ok']=a.all_unit_counts_match.fillna(False).astype(bool)
    a['basic_roster']=a.key_ok&a.person_match&a.n_people.gt(0)&a.n_units.gt(0)
    a['roster_ok']=a.basic_roster&a.unit_match&a.unit_counts_ok
    a['complete']=a.roster_ok&a.n_unknown.eq(0)&a.n_prior.eq(0)
    a['basic_complete']=a.basic_roster&a.n_unknown.eq(0)&a.n_prior.eq(0)
    a['nested_eligible']=a.complete&a.all_unit_types_known.fillna(False).astype(bool)&a.n_unclassified.eq(0)
    a['recorded']=integer(a.MAX_SEVERITY_LEVEL); a['derived']=a.worst_rank.map({0:0,1:4,2:3,3:2,4:1}).astype('Int64')
    for label,mask in [('unique_crashes',pd.Series(True,index=a.index)),('basic_roster',a.basic_roster),('basic_complete',a.basic_complete),('verified_roster',a.roster_ok),('complete_labels',a.complete),('nested_eligible',a.nested_eligible)]:
        x=a.loc[mask]
        for col in ('n_people','n_units','n_motor','n_roadways'):
            for val,count in x[col].value_counts().sort_index().items(): add(4,population=label,entity=col,count_per_crash=int(val),crashes=int(count))
        for k in range(5):
            hit=x.n_ka.eq(k) if k<4 else x.n_ka.ge(4)
            add(5,population=label,meaning='observed_lower_bound' if label in ('unique_crashes','basic_roster','verified_roster') else 'complete_count',ka_count=str(k) if k<4 else '4+',crashes=nsum(hit),multiperson_crashes=nsum(hit&x.n_people.ge(2)))
        add(18,population=label,crashes=len(x),share_of_unique_crashes=len(x)/len(a) if len(a) else None,people=int(x.n_people.sum()),multiperson_crashes=nsum(x.n_people.ge(2)),two_plus_KA_crashes=nsum(x.n_ka.ge(2)),unknown_label_crashes=nsum(x.n_unknown.gt(0)),code5_crashes=nsum(x.n_prior.gt(0)))
        for col in ['n_people','n_motor','COLLISION_TYPE','URBAN_RURAL']:
            if col not in x: continue
            group=x[col].clip(upper=5).astype(str).replace('5','5+') if col in ('n_people','n_motor') else clean(x[col]).fillna('<MISSING>')
            for cat,z in x.groupby(group):
                add(20,population=label,stratum=col,category=cat,pair_type='crash_event_counts',crashes=len(z),multiperson_crashes=nsum(z.n_people.ge(2)),ka_crashes=nsum(z.n_ka.ge(1)),two_plus_ka_crashes=nsum(z.n_ka.ge(2)))
        add(15,population=label,crashes=len(x),people=int(x.n_people.sum()),multiperson_crashes=nsum(x.n_people.ge(2)),ka_crashes=nsum(x.n_ka.ge(1)),two_plus_ka_crashes=nsum(x.n_ka.ge(2)),multiperson_ka_crashes=nsum(x.n_people.ge(2)&x.n_ka.ge(1)),multiperson_two_plus_ka_crashes=nsum(x.n_people.ge(2)&x.n_ka.ge(2)),ka_people=int(x.n_ka.sum()))
    # Sequential non-overlapping eligibility flow and explicit nested eligibility.
    mask=pd.Series(True,index=a.index)
    add(12,stage='raw_crash_rows',remaining=len(data['CRASH']),removed=None)
    add(12,stage='unique_valid_crash_keys',remaining=len(a),removed=len(data['CRASH'])-len(a))
    for name,condition in [('valid_entity_keys_and_links',a.key_ok),('nonempty_roster',a.n_people.gt(0)&a.n_units.gt(0)),('person_count_match',a.person_match),('total_units_match',a.unit_match),('unit_people_count_match',a.unit_counts_ok),('no_special_code5',a.n_prior.eq(0)),('all_injury_labels_known',a.n_unknown.eq(0)),('classified_units_and_roles',a.all_unit_types_known.fillna(False).astype(bool)&a.n_unclassified.eq(0)),('multiperson',a.n_people.ge(2))]:
        new=mask&condition; add(12,stage=name,remaining=nsum(new),removed=nsum(mask&~new)); mask=new
    # Unknown injury and special code counts, with roster-complete bounds only.
    for val,count in clean(data['PERSON'].INJ_SEVERITY).fillna('<MISSING>').value_counts().items(): add(7,level='raw_person',metric='injury_raw_code',category=str(val),count=int(count))
    for lab,condition in [('unknown_or_invalid',p.unknown),('code5_special_unverified',p.prior),('code8_unknown_severity',p.inj.eq(8)),('code9_unknown_injury',p.inj.eq(9)),('blank_or_text_missing',clean(p.INJ_SEVERITY).isna()),('unexpected_code',clean(p.INJ_SEVERITY).notna()&~p.inj.isin(KNOWN|{5,8,9})),('known',p.known)]: add(7,level='linked_person',metric=lab,category='all',count=nsum(condition))
    for lab,cond in [('unknown_or_invalid',a.n_unknown.gt(0)),('code5_special_unverified',a.n_prior.gt(0)),('missing_or_inconsistent_roster',~a.roster_ok)]: add(7,level='unique_crash',metric=lab,category='all',count=nsum(cond))
    bounds=a.loc[a.roster_ok&a.n_prior.eq(0)&a.n_unknown.gt(0)].assign(lower=lambda x:x.n_ka,upper=lambda x:x.n_ka+x.n_unknown)
    for (lo,hi),n in bounds.groupby(['lower','upper']).size().items(): add(7,level='verified_roster',metric='KA_count_bounds',category=f'{lo}..{hi}',count=int(n))
    # Severity comparisons only on complete crash rosters; unknown recorded values kept separately.
    x=a.loc[a.complete]
    for (rec,der),n in x[['recorded','derived']].fillna(-1).groupby(['recorded','derived']).size().items(): add(8,recorded_code=int(rec),derived_code=int(der),crashes=int(n),recorded_valid=int(rec) in KNOWN,exact_agreement=int(rec)==int(der),binary_KA_agreement=(int(rec) in KA)==(int(der) in KA) if int(rec) in KNOWN else None)
    # Reconcile count fields on roster-verified crashes, including unknown codes 8 and 9.
    count_fields={'FATAL_COUNT':1,'SUSP_SERIOUS_INJ_COUNT':2,'SUSP_MINOR_INJ_COUNT':3,'POSSIBLE_INJ_COUNT':4,'UNK_INJ_DEG_COUNT':8,'UNK_INJ_PER_COUNT':9}
    derived={col:p.inj.eq(code).fillna(False).groupby(p.CRN).sum().reindex(a.index,fill_value=0) for col,code in count_fields.items()}
    derived['KA_COMBINED']=a.n_ka
    for col,observed in derived.items():
        if col=='KA_COMBINED':
            expected=integer(a.FATAL_COUNT)+integer(a.SUSP_SERIOUS_INJ_COUNT) if {'FATAL_COUNT','SUSP_SERIOUS_INJ_COUNT'}.issubset(a.columns) else pd.Series(pd.NA,index=a.index,dtype='Int64')
        else: expected=integer(a[col]) if col in a else pd.Series(pd.NA,index=a.index,dtype='Int64')
        for cohort,eligible in [('basic_roster',a.basic_roster),('strict_roster',a.roster_ok),('strict_complete',a.complete),('nested_complete',a.nested_eligible)]:
            valid=eligible&expected.notna(); delta=(observed-expected).loc[valid]
            add(16,population=cohort,field=col,records=nsum(eligible),comparable=nsum(valid),missing_recorded=nsum(eligible&expected.isna()),exact_match=nsum(delta.eq(0)),derived_less=nsum(delta.lt(0)),derived_more=nsum(delta.gt(0)),recorded_total=int(expected.loc[valid].sum()),derived_total=int(observed.loc[valid].sum()),absolute_difference_sum=int(delta.abs().sum()))
    # Count pairs algebraically (no O(n^2) materialization). Observed known-person pairs and complete nested eligible pairs.
    for label,ids in [('observed_verified_roster',a.index[a.roster_ok]),('complete_nested',a.index[a.nested_eligible])]:
        q=p[p.CRN.isin(ids)&p.known].copy()
        allg=q.groupby('CRN').agg(n=('ka','size'),k=('ka','sum'))
        mot=q[q.motor_occupant]
        mg=mot.groupby('CRN').agg(n=('ka','size'),k=('ka','sum'))
        same=mot.groupby(['CRN','UNIT_NUM']).agg(n=('ka','size'),k=('ka','sum'))
        def stat(g):
            return pd.DataFrame({'pairs':choose2(g.n),'both_KA':choose2(g.k),'one_KA':g.k*(g.n-g.k),'neither_KA':choose2(g.n-g.k)},index=g.index)
        allstats=stat(allg); motorstats=stat(mg); samestats=stat(same).groupby(level=0).sum()
        cross=motorstats.subtract(samestats,fill_value=0); other=allstats.subtract(motorstats,fill_value=0)
        # 'other' includes nonmotorist, non-road unit and unresolved role pairs. Not a vehicle correlation stratum.
        for typ,t in [('all_known_pairs',allstats),('same_motor_vehicle',samestats),('different_motor_vehicles',cross),('other_pairs_not_two_confirmed_motor_occupants',other)]:
            if (t<0).any().any(): raise AssertionError('Negative pair count')
            sums=t.sum().astype('int64'); assert sums['pairs']==sums['both_KA']+sums['one_KA']+sums['neither_KA']
            add(6,population=label,pair_type=typ,crashes_with_pairs=nsum(t.pairs.gt(0)),crashes_with_both_KA_pairs=nsum(t.both_KA.gt(0)),**{k:int(z) for k,z in sums.items()})
        # Marginal strata (not Cartesian cross-products). All statistics remain crash-level aggregates.
        for col in ['n_people','n_motor','COLLISION_TYPE','URBAN_RURAL']:
            if col not in a: continue
            group=clean(a[col]).fillna('<MISSING>')
            if col in ('n_people','n_motor'):
                group=a[col].clip(upper=5).astype(str).replace('5','5+')
            for typ,t in [('all_known_pairs',allstats),('same_motor_vehicle',samestats),('different_motor_vehicles',cross)]:
                tt=t.join(group.rename('category')).fillna({'category':'<MISSING>'})
                for cat,z in tt.groupby('category'):
                    add(20,population=label,stratum=col,category=cat,pair_type=typ,crashes_with_pairs=nsum(z.pairs.gt(0)),crashes_with_both_KA_pairs=nsum(z.both_KA.gt(0)),pairs=int(z.pairs.sum()),both_KA=int(z.both_KA.sum()),one_KA=int(z.one_KA.sum()),neither_KA=int(z.neither_KA.sum()))
        occ=v.set_index(['CRN','UNIT_NUM']).observed_people.reindex(same.index).clip(upper=5).astype(str).replace('5','5+')
        for cat,z in stat(same).join(occ.rename('category')).groupby('category'):
            add(20,population=label,stratum='vehicle_occupancy',category=cat,pair_type='same_motor_vehicle',crashes_with_pairs=z.loc[z.pairs.gt(0)].index.get_level_values(0).nunique(),crashes_with_both_KA_pairs=z.loc[z.both_KA.gt(0)].index.get_level_values(0).nunique(),pairs=int(z.pairs.sum()),both_KA=int(z.both_KA.sum()),one_KA=int(z.one_KA.sum()),neither_KA=int(z.neither_KA.sum()))
        assert int(allstats.pairs.sum())==int(samestats.pairs.sum()+cross.pairs.sum()+other.pairs.sum())
    # Restraint codes cross-tab with type and motor classification; no performance/association estimation.
    rt=p.assign(restraint=clean(p.RESTRAINT_HELMET).fillna('<MISSING>'),person_type=clean(p.PERSON_TYPE).fillna('<MISSING>'),unit_type=p.unit_code.astype('string').fillna('<MISSING>'))
    for (code,role,unit,motor),n in rt.groupby(['restraint','person_type','unit_type','motor_occupant'],dropna=False).size().items(): add(10,restraint_code=code,person_type=role,unit_type=unit,confirmed_motor_occupant=bool(motor),people=int(n))
    # Roadway audit: speed plausibility is provisional, no sequence-1 primary assignment.
    r['speed_raw']=integer(r.SPEED_LIMIT); r['speed']=r.speed_raw.where(r.speed_raw.between(5,85));
    road=r.groupby('CRN').agg(rows=('RDWY_SEQ_NUM','size'),valid_speeds=('speed','count'),min_speed=('speed','min'),max_speed=('speed','max'))
    first=r[r.RDWY_SEQ_NUM.eq('1')].set_index('CRN').speed.rename('seq1_speed'); road=road.join(first)
    for lab,cond in [('no_valid_roadway_key',a.n_roadways.eq(0)),('one_roadway',a.n_roadways.eq(1)),('multiple_roadways',a.n_roadways.gt(1))]: add(11,metric=lab,count=nsum(cond),denominator=len(a))
    for lab,cond in [('no_plausible_speed',road.valid_speeds.eq(0)),('some_speed_missing_or_invalid',road.valid_speeds.lt(road.rows)),('multiple_valid_speeds_disagree',road.max_speed.gt(road.min_speed)),('seq1_speed_missing_or_invalid',road.seq1_speed.isna()),('seq1_differs_from_min',road.seq1_speed.ne(road.min_speed)&road.seq1_speed.notna()&road.min_speed.notna()),('seq1_differs_from_max',road.seq1_speed.ne(road.max_speed)&road.seq1_speed.notna()&road.max_speed.notna())]: add(11,metric=lab,count=nsum(cond),denominator=len(road))
    for val,n in clean(data['ROADWAY'].SPEED_LIMIT).fillna('<MISSING>').value_counts().items(): add(11,metric='raw_speed_code',category=val,count=int(n),denominator=len(data['ROADWAY']))
    for val,n in (road.max_speed-road.min_speed).dropna().value_counts().items(): add(11,metric='valid_speed_range_mph',category=str(val),count=int(n),denominator=len(road))
    raw_road_ids=set(data['ROADWAY'].CRN.dropna())
    for lab,cond in [('no_raw_roadway_record',~a.index.isin(raw_road_ids)),('raw_roadway_but_no_valid_key',a.index.isin(raw_road_ids)&a.n_roadways.eq(0))]: add(11,metric=lab,count=int(sum(cond)),denominator=len(a))
    for col in ['LANE_COUNT','ACCESS_CTRL','ROAD_OWNER']:
        if col not in r:
            add(11,metric='field_absent',category=col,count=1,denominator=1); continue
        vals=clean(r[col]); num=integer(vals); vals=num.astype('string').where(num.notna(),vals)
        gg=vals.groupby(r.CRN).agg(['count','nunique']); gg['rows']=road.rows
        for lab,cond in [('no_nonblank_values',gg['count'].eq(0)),('partly_missing',gg['count'].lt(gg.rows)),('multiple_nonblank_values_disagree',gg['nunique'].gt(1))]:
            add(11,metric=lab,category=col,count=nsum(cond),denominator=len(gg))
    # Selection audit: compare complete and excluded using recorded severity and stable context.
    for col in ['MAX_SEVERITY_LEVEL','URBAN_RURAL','COLLISION_TYPE','COUNTY','n_people','n_units']:
        if col not in a: continue
        z=pd.DataFrame({'value':clean(a[col]).fillna('<MISSING>'),'complete':a.complete,'nested':a.nested_eligible})
        for (val,complete,nested),n in z.groupby(['value','complete','nested']).size().items(): add(14,variable=col,category=str(val),complete=bool(complete),nested_eligible=bool(nested),crashes=int(n))
    assert (a.n_known+a.n_unknown+a.n_prior).equals(a.n_people)
    assert not (a.nested_eligible&~a.complete).any()
    assert mask.equals(a.nested_eligible&a.n_people.ge(2))
    add(21,table='CRASH',field='cohort',metric='nested_not_strict',count=nsum(a.nested_eligible&~a.complete),denominator=len(a))
    add(21,table='CRASH',field='cohort',metric='strict_not_basic',count=nsum(a.complete&~a.basic_complete),denominator=len(a))
    assert not (a.complete&~a.basic_complete).any()
    return out


def atomic_csv(rows,path):
    tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig'); os.replace(tmp,path)
def atomic_json(obj,path):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else None if x is pd.NA else str(x)),encoding='utf-8'); os.replace(tmp,path)

def fingerprints(root):
    result={}; cache={}
    for year in YEARS:
        for table in TABLES:
            src=source(root,year,table)
            if src is None:
                result[f'{year}/{table}']=None; continue
            path,member=src; path=path.resolve()
            if path not in cache:
                h=hashlib.sha256()
                with path.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
                cache[path]={'path':str(path),'bytes':path.stat().st_size,'sha256':h.hexdigest()}
            result[f'{year}/{table}']={**cache[path],'member':member}
    return result


def drift(rows):
    freq=pd.DataFrame(rows[FILES[12]]); availability=pd.DataFrame(rows[FILES[8]])
    if freq.empty or availability.empty: return []
    lookup={(int(y),t,c):dict(zip(z.code.astype(str),z['count'])) for (y,t,c),z in freq.groupby(['year','table','column'])}
    out=[]
    for (t,c),z in availability.groupby(['table','column']):
        by=z.set_index('year')
        for y in YEARS[:-1]:
            if y not in by.index or y+1 not in by.index: continue
            a,b=by.loc[y],by.loc[y+1]; f=lookup.get((y,t,c),{}); g=lookup.get((y+1,t,c),{})
            n,m=sum(f.values()),sum(g.values()); keys=set(f)|set(g)
            tvd=sum(abs(f.get(k,0)/n-g.get(k,0)/m) for k in keys)/2 if n and m else None
            out.append(dict(from_year=y,to_year=y+1,table=t,column=c,role=a.role,present_before=bool(a.present),present_after=bool(b.present),missing_pct_before=a.missing_pct,missing_pct_after=b.missing_pct,missing_change_pp=b.missing_pct-a.missing_pct if pd.notna(a.missing_pct) and pd.notna(b.missing_pct) else None,tvd_including_text_missing=tvd,new_codes='|'.join(sorted(set(g)-set(f)-{'<MISSING>'})) if n and m else None,dropped_codes='|'.join(sorted(set(f)-set(g)-{'<MISSING>'})) if n and m else None))
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--output',type=Path,default=OUTPUT); ap.add_argument('--new-run',action='store_true'); args=ap.parse_args()
    root=args.root.resolve(); output=args.output.resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    if output.is_relative_to(root) or root.is_relative_to(output): raise RuntimeError('Dataset and output must be separate trees')
    base=output/'Phase_0_PennDOT_Audit'; base.mkdir(parents=True,exist_ok=True)
    script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print('Fingerprinting approved annual sources (2016–2022 only)...',flush=True)
    inputs=fingerprints(root)
    # Resume only an exact matching incomplete run; changed sources or code start a new run.
    run=None; meta=None
    if not args.new_run:
        for candidate in sorted(base.iterdir(),reverse=True):
            try: old=json.loads((candidate/'run_metadata.json').read_text(encoding='utf-8'))
            except (OSError,ValueError): continue
            if old.get('status') in ('RUNNING','FAILED','INTERRUPTED') and old.get('pandas')==pd.__version__ and old.get('numpy')==np.__version__ and old.get('python')==sys.version and old.get('version')==VERSION and old.get('script_sha256')==script_hash and old.get('input_fingerprints')==inputs and old.get('root')==str(root):
                run,meta=candidate,old; break
    if run is None:
        run=base/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); run.mkdir(exist_ok=False)
        meta={'version':VERSION,'started_utc':now(),'root':str(root),'output':str(run),'years':list(YEARS),'montana_access':False,'training':False,'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,'platform':platform.platform(),'script_sha256':script_hash,'input_fingerprints':inputs,'motor_unit_codes':sorted(MOTOR),'other_unit_codes':sorted(NONMOTOR),'severity_codes':{'known':sorted(KNOWN),'KA':sorted(KA),'special_code5_unverified':5},'completed_years':[]}
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(run/'audit.log',encoding='utf-8')],force=True)
    checkpoints=run/'annual_checkpoints'; checkpoints.mkdir(exist_ok=True)
    # The OS releases the lock when Python terminates, including interruption.
    lock=(run/'run.lock').open('a+b'); lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta.update(status='RUNNING',completed_years=[]); meta.pop('error',None); meta.pop('finished_utc',None)
    atomic_json(meta,run/'run_metadata.json'); rows=defaultdict(list)
    try:
        for year in YEARS:
            checkpoint=checkpoints/f'{year}.json'
            annual=None
            if checkpoint.is_file():
                try:
                    saved=json.loads(checkpoint.read_text(encoding='utf-8'))
                    if saved['year']==year and saved['script_sha256']==script_hash and saved['inputs']=={k:v for k,v in inputs.items() if k.startswith(f'{year}/')} and set(saved['reports'])==set(FILES):
                        annual=saved['reports']; logging.info('Resuming: verified checkpoint %s',year)
                except (OSError,ValueError,KeyError,TypeError): pass
            if annual is None:
                logging.info('Auditing %s (%s/%s)',year,year-YEARS[0]+1,len(YEARS))
                annual=audit(year,root)
                annual={f:annual[f] for f in FILES}
                atomic_json({'year':year,'script_sha256':script_hash,'inputs':{k:v for k,v in inputs.items() if k.startswith(f'{year}/')},'reports':annual},checkpoint)
                # Read the exact committed representation on fresh runs too.
                annual=json.loads(checkpoint.read_text(encoding='utf-8'))['reports']
            for f in FILES:
                rows[f].extend(annual[f])
                if f!=FILES[18]: atomic_csv(rows[f],run/f)
            meta['completed_years'].append(year); atomic_json(meta,run/'run_metadata.json')
        if fingerprints(root)!=inputs: raise RuntimeError('Input files changed during audit; restart with --new-run')
        rows[FILES[18]]=drift(rows); atomic_csv(rows[FILES[18]],run/FILES[18])
        event=pd.DataFrame(rows[FILES[14]]); pair=pd.DataFrame(rows[FILES[5]])
        summary=['# PennDOT dependence pilot — Phase 0 audit', '',f'Protocol version: {VERSION}',f'Completed UTC: {now()}','', 'Scope: PennDOT 2016–2022 only; no MDT data; no model fitting.','', '## Annual event support','', '| Year | Cohort | Crashes | Multiperson | KA crashes | 2+ KA crashes |','|---|---|---:|---:|---:|---:|']
        for _,x in event.iterrows(): summary.append(f"| {x.year} | {x.population} | {x.crashes:,} | {x.multiperson_crashes:,} | {x.ka_crashes:,} | {x.two_plus_ka_crashes:,} |")
        summary+=['','## Pair support in 2022 (complete nested cohort)','', '| Pair type | Pairs | Both KA | Crashes with both KA pairs |','|---|---:|---:|---:|']
        for _,x in pair[(pair.year==2022)&(pair.population=='complete_nested')].iterrows(): summary.append(f"| {x.pair_type} | {x.pairs:,} | {x.both_KA:,} | {x.crashes_with_both_KA_pairs:,} |")
        e=event[(event.year==2022)&(event.population=='nested_eligible')].iloc[0]
        summary+=['','## 2022 gate-planning facts','',f'- Nested-eligible multiperson crashes: {e.multiperson_crashes:,}',f'- Nested-eligible multiperson crashes with 2+ KA: {e.multiperson_two_plus_ka_crashes:,}', '- The event counts are descriptive only. They are not an estimate of power or of model improvement.']
        sev=pd.DataFrame(rows[FILES[7]])
        summary+=['','## Recorded versus roster-derived severity (complete rosters)','', '| Year | Valid recorded severity | Exact match | Binary KA match |','|---|---:|---:|---:|']
        if not sev.empty:
            for y,z in sev[sev.recorded_valid==True].groupby('year'):
                n=int(z.crashes.sum()); exact=int(z.loc[z.exact_agreement==True,'crashes'].sum()); binary=int(z.loc[z.binary_KA_agreement==True,'crashes'].sum())
                summary.append(f'| {y} | {n:,} | {exact:,} ({100*exact/n:.2f}%) | {binary:,} ({100*binary/n:.2f}%) |')
        roster=pd.DataFrame(rows[FILES[2]]); u=roster[(roster.level=='crash')&(roster.population=='person')]
        summary+=['','## Crash person-count agreement','', '| Year | Unique crashes | Count matches | Count missing |','|---|---:|---:|---:|']
        for _,z in u.iterrows(): summary.append(f'| {z.year} | {z.records:,} | {z.exact_match:,} | {z.expected_missing:,} |')
        summary+=['','## Interpretation and gate','', '- Review linkage, roster agreement, historical codes, selection bias and feature availability before freezing any pilot thresholds.', '- Observed lower bounds are not complete injury counts. Unknown injury is not treated as non-KA.', '- Unit classifications use documented 2023 categories provisionally and cross-check nonmotorist indicators when available. Review historical semantics and the basic/strict/nested cohort differences.', '- Roadway records are audited, not merged to people. Sequence 1 is not assumed to be the vehicle roadway. Speed values 5–85 mph are provisionally screened; inspect raw codes.', '- Review report 16 for agency/person injury-count mismatches, report 17 for classification conflicts, report 19 for adjacent-year raw-code drift and report 20 for stratified event support. Code 5 is an unverified special exclusion.','- No dependence estimation or performance evaluation has been performed.', '- STOP: return this audit for review before model development.']
        (run/'AUDIT_SUMMARY.md').write_text('\n'.join(summary)+'\n',encoding='utf-8'); meta.update(status='COMPLETE',finished_utc=now()); atomic_json(meta,run/'run_metadata.json')
        logging.info('COMPLETE. Reports: %s',run)
        logging.info('STOP: review audit before fitting models.')
    except BaseException:
        meta.update(status='INTERRUPTED' if isinstance(sys.exc_info()[1],KeyboardInterrupt) else 'FAILED',finished_utc=now(),error=traceback.format_exc()); atomic_json(meta,run/'run_metadata.json'); logging.exception('Audit failed. Partial files are NOT a completed audit.'); raise
    finally:
        lock.close()

if __name__=='__main__': main()
