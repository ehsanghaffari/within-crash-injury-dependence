"""Synthetic normalized MDT inputs, no actual MDT workbook access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, numpy as np, pandas as pd, torch
import montana_transfer as m
import run_pilot as p
from catboost import CatBoostClassifier

def fixture(root):
    rng=np.random.default_rng(183)
    for y in m.YEARS:
        c=[]; u=[]; f=[]
        for i in range(90):
            crn=f'{y}_{i}'; county='Gallatin' if i%2 else 'Cascade'; n=2+(i%5==0); latent=rng.normal(); k=0; a=0
            for j in range(n):
                injury='A' if latent+rng.normal()>.1 else 'O'; a+=injury=='A'
                f.append([crn,y,county,'1',str(j+1),injury,'driver' if j==0 else 'passenger','1'])
            u.append([crn,y,county,'1',n,'car','1']); c.append([crn,y,county,n,1,k,a,'angle' if i%3 else 'rear','clear','day','dry'])
        for name,data in [('crash',c),('unit',u),('person',f)]: pd.DataFrame(data,columns=m.FIELDS[name]).to_csv(root/f'{name}_{y}.csv',index=False)
    p.save_json(root/'SOURCE_PROVENANCE.json',{k:'synthetic fixture, never a production source' for k in ['provider','source_reference','injury_code_dictionary','person_id_source','crash_person_count_source','crash_unit_count_source','unit_person_count_source','crash_K_A_count_source','motor_eligibility_source','partition_export_method']})

def test():
    torch.set_num_threads(1)
    with TemporaryDirectory() as t:
        root=Path(t)/'in'; root.mkdir(); out=Path(t)/'out'; out.mkdir(); pa={'IND':{},'D1':{'theta':[-.6]},'D2':{'theta':[-.6,-.4]}}
        skip=m.execute(root,out,pa,1); assert skip['status']=='MDT_SKIPPED_INCOMPATIBLE_INPUT' and not skip['MDT_records_accessed']; fixture(root)
        assert len(m.COUNTIES)==46 and not m.COUNTIES&m.RESERVED
        path=root/'person_2016.csv'; original=path.read_bytes(); z=pd.read_csv(path); z.loc[0,'county']='Missoula'; z.to_csv(path,index=False)
        try: m.read_year(root,2016); raise AssertionError('reserved county accepted')
        except RuntimeError as e: assert 'partition key' in str(e)
        path.write_bytes(original)
        try: m.paths(root,2023); raise AssertionError('protected year accepted')
        except ValueError: pass
        tables,_=m.read_year(root,2016); f,c,st=m.prep(tables,2016); assert st['complete']==90 and len(f)==198
        bad={k:v.copy() for k,v in tables.items()}; bad['person']=pd.concat([bad['person'],bad['person'].iloc[:1]])
        try: m.prep(bad,2016); raise AssertionError('duplicate person accepted')
        except RuntimeError as e: assert 'duplicate' in str(e)
        bad={k:v.copy() for k,v in tables.items()}; bad['crash'].loc[0,'reported_A']='99'
        try: m.prep(bad,2016); raise AssertionError('incorrect injury count accepted')
        except RuntimeError as e: assert 'totals disagree' in str(e)
        def small(**kw): kw.update(iterations=8,depth=3,verbose=False); return CatBoostClassifier(**kw)
        # Actual small CatBoost fits and calibration, actual local dependence optimization and adaptive scoring.
        with patch.object(m,'CatBoostClassifier',small),patch.object(m,'MIN_MULTI_KA',3),patch.object(p,'BOOT',12):
            result=m.execute(root,out,pa,1); assert result['status']=='MDT_COMPLETE'; assert pd.read_csv(out/'MDT_coherence.csv').query('internal==True').violations.sum()==0
            assert {'PA_transferred_D2','local_D2','MDT_direct_C2'}.issubset(pd.read_csv(out/'MDT_joint_scores.csv').model)
            scores=(out/'MDT_joint_scores.csv').read_bytes(); anchor=m.fi.read_json(out/'FROZEN_MDT.json'); cached=out/('cache_'+anchor['identity'][:16])/'marginal.pkl'
            with patch.object(m,'fit',side_effect=AssertionError('MDT refit after freeze')):
                assert m.execute(root,out,pa,1)['status']=='MDT_COMPLETE'; assert scores==(out/'MDT_joint_scores.csv').read_bytes()
            old=cached.read_bytes(); cached.write_bytes(old+b'corrupt'); touched=[]; read=m.read_year
            def tracked(root,year,*args,**kwargs): touched.append(year); return read(root,year,*args,**kwargs)
            with patch.object(m,'read_year',tracked),patch.object(m,'fit',side_effect=AssertionError('refit')):
                try: m.execute(root,out,pa,1); raise AssertionError('corrupted frozen checkpoint accepted')
                except RuntimeError as e: assert 'fingerprint mismatch' in str(e)
            assert 2022 not in touched; cached.write_bytes(old)
            hold=root/'person_2022.csv'; old=hold.read_bytes(); stat=hold.stat(); hold.write_bytes(old.replace(b',A,',b',O,',1)); import os; os.utime(hold,ns=(stat.st_atime_ns,stat.st_mtime_ns)); assert hold.stat().st_size==stat.st_size
            with patch.object(m,'fit',side_effect=AssertionError('refit')):
                try: m.execute(root,out,pa,1); raise AssertionError('changed holdout accepted')
                except RuntimeError as e: assert 'holdout differs' in str(e)
            hold.write_bytes(old)
    print('MDT synthetic compatible inputs: partition guard, duplicate and count rejection, local fit/calibration/dependence, transfer, scoring, frozen resume, corruption and changed holdout rejection passed.')
if __name__=='__main__': test()
