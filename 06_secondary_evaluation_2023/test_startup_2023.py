"""Synthetic full main() test using fixture-specific checkpoint manifests, no production inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib, json, shutil, sys
import numpy as np
import pandas as pd
import torch
import run_2023 as r
import run_pilot as p
import run_step6 as a
import run_step5 as s
import classical as cl
import evaluation_checks as ec
from test_pilot import fixture
from test_2023 import Fixed


def edge_tests():
    ref=pd.DataFrame({'model':['a','b'],'value':[.1,.2],'n':[3,4]})
    assert len(ec.compare_required(ref,ref,['model'],['value','n']))==4
    for actual in (ref.iloc[:1],ref.drop(columns='value'),pd.concat([ref,ref]),ref.assign(value=[.1,np.nan])):
        try: ec.compare_required(actual,ref,['model'],['value','n']); raise AssertionError('missing/invalid metric accepted')
        except RuntimeError: pass
    z=pd.DataFrame({'CRN':['1','1'],'UNIT_NUM':['1','1'],'motor':[True,True],'p':[.1,.2],'target':[0.,0.],'complete':[True,True],'p_PERSON_TYPE':['1','2'],'c_units':[1,1]})
    rows,checks=ec.pair_report(z,{'IND':{},'D1':{'theta':[0.]},'D2':{'theta':[0.,0.]}},'test')
    row=next(x for x in rows if x['pair_type']=='same_driver_passenger' and x['model']=='D2'); assert row['observed_conditional'] is None and row['both_KA_relative_bias'] is None and row['predicted_conditional']>0
    assert all(q['checks'][-1]['passed'] for q in checks)
    assert any(x['status']=='empty_population' for x in rows)
    x=pd.DataFrame({'n':[1,2],'C1':[.1,.2],'C2':[.1,.4],'C2_multiple':[0,.3]}); d=ec.direct_disagreement(x,'test'); assert d[0]['contradictions_gt_1e-6']==1 and d[1]['n']==1
    f=pd.DataFrame({'table':['PERSON','PERSON'],'field':['AGE','AGE'],'code':['20','<MISSING>'],'n':[3,1]}); g=f.copy(); g.loc[0,'code']='111'; assert ec.raw_drift(f,g,'test')[0]['new_codes']==1; assert ec.raw_range_checks(g,2023)[0]['outside_frozen_screen']==3
    print('Required-metric, empty/zero-event, adaptive pair, disagreement and drift edge checks passed.')


def startup():
    torch.set_num_threads(1); p.gh=r.stable_gh
    with TemporaryDirectory() as td:
        root=Path(td); raw=root/'raw'; raw.mkdir(); out=root/'out'; out.mkdir(); pkg=root/'synthetic_package'; pkg.mkdir()
        for path in r.H.iterdir():
            if path.is_file(): shutil.copy2(path,pkg/path.name)
        src=root/'src'; st5=root/'step5'; old=root/'step6'; final=root/'final'; replay=root/'replay'; dirs=[src,st5,old,final,replay]
        for d in dirs:d.mkdir()
        with patch.object(p,'YEARS',tuple(range(2016,2024))): fixture(raw)
        counts=[]
        for y in range(2016,2023):
            obj=p.preprocess(raw,y); p.atomic_pickle(src/f'prep_{y}.pkl',obj); counts.append(obj[2])
        f,c,*_=a.load(src/'prep_2022.pkl'); cp=raw/'Statewide_2023'/'CRASH_2023.csv'; pp=raw/'Statewide_2023'/'PERSON_2023.csv'; cr=pd.read_csv(cp,dtype=str); ps=pd.read_csv(pp,dtype=str)
        cr['COUNTY']='01'; cr['DISTRICT']='08'; cr['FATAL_COUNT']='0'; cr['SUSP_SERIOUS_INJ_COUNT']=cr.CRN.map(ps.assign(ka=ps.INJ_SEVERITY.eq('2')).groupby('CRN').ka.sum()).astype(str); cr.to_csv(cp,index=False)
        enc={'cats':['p_PERSON_TYPE'],'levels':{'p_PERSON_TYPE':['1','2','7']},'nums':['p_age'],'mean':[40.],'std':[20.]}; pe=cl.encoder(f,['p_age']); se=cl.encoder(c,['c_people']); pars={'P1':{'beta':[-.6,0.,0.]},'P2':{'beta':[-.6,0.,0.],'theta':[-.5,-.7]}}; fits={'IND':{},'D1':{'theta':[-.5]},'D2':{'theta':[-.5,-.7]}}; model=(Fixed(.25),['p_age']); cm=(Fixed(.35),['c_people']); cal={'aggregate':{'M2':[0.,1.],'M2_expanded':[0.,1.]},'P1_cal':[0.,1.],'P2_cal':[0.,1.],'matched_CB_cal':[0.,1.]}; sel={'encoder':se,'fit':{'beta':[1.,0.,0.]},'weight_cap':3.}; direct=(Fixed(.35),Fixed(.25)); directcal=[[0.,1.],[0.,1.]]; matched={'D2':fits['D2']}
        models={'M2':(model,[0.,1.],fits),'M2_expanded':(model,[0.,1.],fits),'C1':(cm,[0.,1.]),'direct':direct,'direct_enc':enc,'direct_cal':directcal,'cal':cal,'selection':sel,'probit':pars,'probit_enc':pe,'matched_CB':model,'matched_dep':matched}
        for name in a.SPECS:
            for k,obj in [('model',model),('calibration',(None,[0.,1.])),('D1',fits['D1']),('D2',fits['D2'])]: p.atomic_pickle(src/f'{name}_{k}.pkl',obj)
        p.atomic_pickle(src/'C1_model.pkl',cm); p.atomic_pickle(src/'C1_calibration.pkl',(None,[0.,1.])); (src/'split_2021.csv').write_text('synthetic fingerprint only\n')
        p.atomic_pickle(st5/'direct_models.pkl',direct); p.atomic_pickle(st5/'encoder.pkl',enc); p.atomic_pickle(st5/'direct_calibration.pkl',directcal); p.atomic_pickle(old/'matched_CB.pkl',model)
        # Build the archived reference independently of main(); no raw 2023 data used to produce these references.
        scores,marg,agg,dd,_=r.replay_scores(f,c,models,replay); scores.to_csv(pkg/'archived_joint_scores.csv',index=False); marg.to_csv(pkg/'archived_classical_marginal_scores.csv',index=False); agg.to_csv(pkg/'archived_aggregate_scores.csv',index=False); p.atomic_pickle(st5/'direct_eval.pkl',dd)
        for name in a.SPECS:
            for k in fits: shutil.copy2(replay/f'eval_{name}_{k}.pkl',old/f'eval_{name}_{k}.pkl')
        for file,archive,obj in [('new_calibrations.json','archived_calibrations.json',cal),('selection_model.json','archived_selection_model.json',sel),('classical_parameters.json','archived_classical_parameters.json',pars),('probit_encoder.json','archived_probit_encoder.json',pe),('matched_dependence_parameters.json','archived_matched_dependence.json',matched)]: p.save_json(old/file,obj); p.save_json(pkg/archive,obj)
        dm={'columns':s.direct_columns(enc),'category_levels':{k:enc['levels'][k][:s.DIRECT_LEVEL_CAP] for k in enc['cats']}}; p.save_json(st5/'direct_feature_manifest.json',dm); p.save_json(pkg/'expected_direct_manifest.json',dm); p.save_json(st5/'direct_calibration.json',directcal); p.save_json(pkg/'expected_direct_calibration.json',directcal)
        srcmeta={'synthetic':True}; st5meta={'synthetic':True}; p.save_json(src/'run_metadata.json',srcmeta); p.save_json(st5/'run_metadata.json',st5meta); p.save_json(pkg/'expected_source_metadata.json',srcmeta); p.save_json(pkg/'expected_step5_metadata.json',st5meta)
        env=r.f6.software_environment(); inherited={k:p.sha(pkg/k) for k in json.loads((r.H/'expected_step6_metadata.json').read_text())['code']}; meta={'source_hashes':{v.name:p.sha(v) for v in src.iterdir() if v.suffix in ('.pkl','.csv')},'direct_eval_sha256':p.sha(st5/'direct_eval.pkl'),'code':inherited,'python':env['python'].split()[0],'packages':env['packages']}; p.save_json(old/'run_metadata.json',meta); p.save_json(pkg/'expected_step6_metadata.json',meta); p.save_json(old/'STATUS.json',{'status':'DEVELOPMENT_ANALYSES_COMPLETE'})
        fm={'protocol_sha256':r.f6.verify_protocol(pkg),'old_evals':{v.name:p.sha(v) for v in old.glob('eval_*.pkl')}}; p.save_json(final/'run_metadata.json',fm); p.save_json(pkg/'expected_final_metadata.json',fm); p.save_json(final/'STATUS.json',{'status':'EVALUATION_COMPLETE'})
        p.save_json(pkg/'EXECUTABLE_FINGERPRINT.json',{'version':'SYNTHETIC_TEST_ONLY','year':2023,'files':{v.name:p.sha(v) for v in pkg.iterdir() if v.name!='EXECUTABLE_FINGERPRINT.json'}})
        argv=['run_2023.py','--output',str(out),'--penndot-root',str(raw),'--source-run',str(src),'--step5-run',str(st5),'--step6-run',str(old),'--final-run',str(final),'--threads','1']; opened=[]; source=r.source
        # Track the first and every raw-source lookup. Private preprocessing's original allowlist remains in place.
        def tracked(root0,year,table): opened.append((year,table)); return source(root0,year,table)
        with patch.object(r,'H',pkg),patch.object(s,'REF',dict(s.REF,counts=counts)),patch.object(sys,'argv',argv),patch.object(r,'source',tracked),patch.object(p,'BOOT',12):
            # Production preflight checks must fail before any raw lookup when a checkpoint is corrupt or missing.
            target=src/'M2_D2.pkl'; content=target.read_bytes(); target.write_bytes(content+b'corrupt')
            try: r.main(); raise AssertionError('corrupt checkpoint accepted')
            except RuntimeError as e: assert 'frozen checkpoint changed' in str(e)
            assert not opened; target.unlink()
            try: r.main(); raise AssertionError('missing checkpoint accepted')
            except FileNotFoundError: pass
            assert not opened; target.write_bytes(content)
            # Also prove a missing required score aborts before the annual source is touched.
            ref=pkg/'archived_joint_scores.csv'; orig=ref.read_bytes(); bad=pd.read_csv(ref); bad.loc[0,'metric']='nonexistent_required_metric'; bad.to_csv(ref,index=False)
            # Rehash the fixture manifest to exercise metric validation rather than the file-integrity gate.
            manifest=json.loads((pkg/'EXECUTABLE_FINGERPRINT.json').read_text()); manifest['files'][ref.name]=p.sha(ref); p.save_json(pkg/'EXECUTABLE_FINGERPRINT.json',manifest)
            try: r.main(); raise AssertionError('missing required metric accepted')
            except RuntimeError as e: assert 'required reproduction metric failed' in str(e)
            assert not opened; ref.write_bytes(orig); manifest['files'][ref.name]=p.sha(ref); p.save_json(pkg/'EXECUTABLE_FINGERPRINT.json',manifest)
            r.main(); assert opened and {y for y,_ in opened}=={2023}
            run=next((out/'Phase_6E_PennDOT_2023').iterdir()); assert json.loads((run/'STATUS.json').read_text())['status']=='SECONDARY_EVALUATION_COMPLETE'; assert (run/'predictor_drift.csv').is_file() and (run/'pair_quadrature.json').is_file(); assert pd.read_csv(run/'baseline_reproduction.csv').passed.all()
            first=(run/'joint_scores.csv').read_bytes(); gate=(run/'secondary_endpoint_results.json').read_bytes(); r.main(); assert first==(run/'joint_scores.csv').read_bytes() and gate==(run/'secondary_endpoint_results.json').read_bytes()
        p.STAGE_LOG=None
    print('Full synthetic main() startup, archived score replay, wrong/missing checkpoint and missing metric pre-access rejection, scoring and resume passed.')

if __name__=='__main__': edge_tests(); startup()
