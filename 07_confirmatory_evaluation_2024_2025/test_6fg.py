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
import run_final_6fg as fg
import montana_transfer as mt
from test_pilot import fixture
from test_2023 import Fixed


def startup_6fg():
    torch.set_num_threads(1); p.gh=r.stable_gh
    with TemporaryDirectory() as td:
        root=Path(td); raw=root/'raw'; raw.mkdir(); out=root/'out'; out.mkdir(); pkg=root/'synthetic_package'; pkg.mkdir()
        for path in r.H.iterdir():
            if path.is_file(): shutil.copy2(path,pkg/path.name)
        src=root/'src'; st5=root/'step5'; old=root/'step6'; final=root/'final'; replay=root/'replay'; dirs=[src,st5,old,final,replay]
        for d in dirs:d.mkdir()
        with patch.object(p,'YEARS',tuple(range(2016,2026))): fixture(raw)
        counts=[]
        for y in range(2016,2023):
            obj=p.preprocess(raw,y); p.atomic_pickle(src/f'prep_{y}.pkl',obj); counts.append(obj[2])
        f,c,*_=a.load(src/'prep_2022.pkl'); cp=raw/'Statewide_2023'/'CRASH_2023.csv'; pp=raw/'Statewide_2023'/'PERSON_2023.csv'; cr=pd.read_csv(cp,dtype=str); ps=pd.read_csv(pp,dtype=str)
        cr['COUNTY']='01'; cr['DISTRICT']='08'; cr['FATAL_COUNT']='0'; cr['SUSP_SERIOUS_INJ_COUNT']=cr.CRN.map(ps.assign(ka=ps.INJ_SEVERITY.eq('2')).groupby('CRN').ka.sum()).astype(str); cr.to_csv(cp,index=False)
        for y in [2024,2025]:
            cp=raw/f'Statewide_{y}'/f'CRASH_{y}.csv'; pp=raw/f'Statewide_{y}'/f'PERSON_{y}.csv'; cr=pd.read_csv(cp,dtype=str); ps=pd.read_csv(pp,dtype=str)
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
        c23=out/'Phase_6E_PennDOT_2023'/'synthetic'; c23.mkdir(parents=True)
        extra={str(v):p.sha(v) for v in [st5/'direct_models.pkl',st5/'encoder.pkl',st5/'direct_calibration.pkl',old/'matched_CB.pkl']}
        meta23={'synthetic':True,'additional_local_checkpoint_hashes':extra}; p.save_json(pkg/'EXPECTED_2023_METADATA.json',meta23); p.save_json(c23/'run_metadata.json',meta23); p.save_json(c23/'STATUS.json',{'status':'SECONDARY_EVALUATION_COMPLETE'}); p.atomic_pickle(c23/'prep_2023.pkl',r.preprocess(raw,2023))
        p.save_json(pkg/'EXECUTABLE_FINGERPRINT.json',{'version':'SYNTHETIC_TEST_ONLY','files':{v.name:p.sha(v) for v in pkg.iterdir() if v.name not in ['EXECUTABLE_FINGERPRINT.json','FINAL_6FG_FINGERPRINT.json']}})
        p.save_json(pkg/'FINAL_6FG_FINGERPRINT.json',{'version':'SYNTHETIC_TEST_ONLY','files':{v.name:p.sha(v) for v in pkg.iterdir() if v.name!='FINAL_6FG_FINGERPRINT.json'}})
        argv=['run_final_6fg.py','--output',str(out),'--penndot-root',str(raw),'--source-run',str(src),'--step5-run',str(st5),'--step6-run',str(old),'--final-run',str(final),'--mdt-eligible-root',str(root/'absent'),'--threads','1']
        opened=[]; api=fg.annual_api
        def tracked(y):
            g=api(y); opened.append(y); return g
        with patch.object(fg,'H',pkg),patch.object(r,'H',pkg),patch.object(s,'REF',dict(s.REF,counts=counts)),patch.object(sys,'argv',argv),patch.object(fg,'annual_api',tracked),patch.object(p,'BOOT',12):
            target=src/'M2_D2.pkl'; content=target.read_bytes(); target.write_bytes(content+b'corrupt')
            try: fg.main(); raise AssertionError('corrupt checkpoint accepted')
            except RuntimeError as e: assert 'frozen checkpoint changed' in str(e)
            assert not opened; target.write_bytes(content)
            fg.main(); assert set(opened)=={2024,2025}
            run=next((out/'Phase_6FG_Final').iterdir()); result=json.loads((run/'STATUS.json').read_text()); assert result['status']=='PA_COMPLETE_MDT_SKIPPED_INCOMPATIBLE_INPUT'
            assert (run/'REVIEW_RESULTS.zip').is_file() and (run/'PA_REVIEW_RESULTS.zip').is_file(); assert pd.read_csv(run/'baseline_reproduction.csv').passed.all()
            ep=json.loads((run/'primary_confirmatory_results.json').read_text()); assert ep['years']==[2024,2025] and ep['n_all']==158 and ep['n_multi']==158 and ep['multi_strata']=={'2024':79,'2025':79}
            first=(run/'primary_confirmatory_results.json').read_bytes()
            def interruption(*args,**kwargs):
                assert (run/'PA_REVIEW_RESULTS.zip').is_file(); raise KeyboardInterrupt()
            with patch.object(mt,'execute',interruption): fg.main()
            assert first==(run/'primary_confirmatory_results.json').read_bytes()
            assert json.loads((run/'STATUS.json').read_text())['status']=='PA_COMPLETE_MDT_INTERRUPTED'
            assert ep['all_technical_criteria_met'] is True and 'primary_confirmatory_success' in ep
            import zipfile
            with zipfile.ZipFile(run/'REVIEW_RESULTS.zip') as z: assert all(not k.endswith('.pkl') for k in z.namelist()) and 'Montana/STATUS.json' in z.namelist()
            # Simulate an interruption before the annual completion marker and damage a cached prediction.
            year_dir=run/'2024'; done=year_dir/'ANNUAL_COMPLETE.json'; done.unlink(); target=year_dir/'direct_eval.pkl'; target.write_bytes(target.read_bytes()+b'corrupt')
            meta=json.loads((run/'run_metadata.json').read_text())
            try: fg.annual(raw,src,2024,models,year_dir,meta['data']['2024'],set(),fg.fi.identity(meta)); raise AssertionError('corrupt intermediate accepted')
            except RuntimeError as e: assert 'checkpoint fingerprint mismatch' in str(e)
        p.STAGE_LOG=None
    print('Synthetic combined main(): frozen replay, corrupted checkpoint pre-access rejection, both PA years, pooled inference, MDT skip, interruption isolation, resume and corrupt intermediate rejection passed.')

if __name__=="__main__": startup_6fg()
