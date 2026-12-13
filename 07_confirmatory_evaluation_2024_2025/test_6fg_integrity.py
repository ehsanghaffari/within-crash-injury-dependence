"""Regression tests for the v1.1 integrity corrections; synthetic records only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest, zipfile, os
import numpy as np
import pandas as pd
import final_integrity as fi
import run_final_6fg as fg
import run_pilot as p
import montana_transfer as mt
from test_mdt_transfer import fixture

class IntegrityTests(unittest.TestCase):
    def test_losses(self):
        b=pd.DataFrame({'CRN':['1'],'n':[2],'k':[1],'complete':[True]})
        ev=pd.DataFrame({'CRN':['1'],'n':[2],'k':[1],'distribution':[[.5,.4,.1]],'p_any':[.5],'p_multiple':[.1],'expected_count':[.6],'rps':[.26],'jnll':[-np.log(.2)]})
        fi.check_ev(ev,b)
        for field,bad in [('jnll',-999),('jnll',0.01),('rps',-999),('rps',0.25),('rps',3.)]:
            z=ev.copy(); z[field]=bad
            with self.assertRaises(RuntimeError): fi.check_ev(z,b)

    def test_intermediate_checkpoint(self):
        with TemporaryDirectory() as d:
            scope=Path(d); path=scope/'eval_M2_D2.pkl'; calls=[]
            def compute(): calls.append(1); return {'ok':True}
            with fi.cache_scope(scope,'annual_identity'):
                self.assertEqual(p.cache(path,compute),{'ok':True})
                self.assertEqual(p.cache(path,compute),{'ok':True})
                self.assertEqual(len(calls),1)
                path.write_bytes(path.read_bytes()+b'x')
                with self.assertRaisesRegex(RuntimeError,'fingerprint mismatch'): p.cache(path,compute)
            with fi.cache_scope(scope,'different_identity'):
                with self.assertRaisesRegex(RuntimeError,'metadata mismatch'): p.cache(path,compute)
            self.assertEqual(len(calls),1)

    def test_uncommitted_and_frozen_checkpoint(self):
        with TemporaryDirectory() as d:
            scope=Path(d); path=scope/'model.pkl'; path.write_bytes(b'interrupted')
            with self.assertRaisesRegex(RuntimeError,'missing frozen'):
                fi.verified_cache(path,lambda:1,scope,'id',allow_new=False)
            self.assertEqual(fi.verified_cache(path,lambda:2,scope,'id'),2)
            with patch.object(p,'atomic_pickle',side_effect=AssertionError('rewrite forbidden')):
                self.assertEqual(fi.verified_cache(path,lambda:3,scope,'id',allow_new=False),2)
            fi.sidecar(path).unlink()
            with self.assertRaisesRegex(RuntimeError,'missing frozen'):
                fi.verified_cache(path,lambda:1,scope,'id',allow_new=False)

    def test_score_table_counts_and_alignment(self):
        rows=pd.DataFrame({'year':[2024,2025],'model':['M2_IND']*2,'population':['all']*2,'metric':['joint_NLL']*2,'value':[.2,.3],'n':[2,3]})
        counts={2024:{'all':2},2025:{'all':3}}
        fi.validate_score_table(rows,counts)
        for v in [0,1,-1,2.5,4]:
            x=rows.assign(n=rows.n.astype(float)); x.loc[1,'n']=v
            with self.assertRaises(RuntimeError): fi.validate_score_table(x,counts)
        with self.assertRaises(RuntimeError): fi.validate_score_table(rows.iloc[:1],counts)
        z=pd.DataFrame({'year':[2024],'CRN':['a'],'n':[2],'k':[1],'y':[1],'IND_jnll':[1.], 'D2_jnll':[.9],'IND_rps':[.2],'D2_rps':[.1]})
        fi.validate_aligned(z,z[['CRN','n','k']],2024)
        with self.assertRaises(RuntimeError): fi.primary_input(z,[2024,2025])
        with self.assertRaises(RuntimeError): fi.validate_aligned(z,z[['CRN','n','k']].assign(k=0),2024)
        with self.assertRaises(RuntimeError): fi.primary_input(z.assign(IND_jnll=-1))

    def test_primary_means_table(self):
        x=pd.DataFrame({'n':[2,2,1],'y':[0,1,0],'IND':[.2,.6,.3],'D2':[.1,.5,.3],'C1':[.1,.4,.2],'IND_jnll':[.1,1.,.3],'D2_jnll':[.1,.9,.3],'IND_rps':[.04,.16,.09],'D2_rps':[.01,.25,.09]})
        rows=[]
        for pop,g in [('all',x),('multi',x[x.n>=2])]:
            for model in ['IND','D2','C1']:
                rows.append(('conservative_C1' if model=='C1' else 'M2_'+model,pop,'any_Brier',((g[model]-g.y)**2).mean(),len(g)))
                if model!='C1': rows += [('M2_'+model,pop,'joint_NLL',g[model+'_jnll'].mean(),len(g)),('M2_'+model,pop,'count_RPS',g[model+'_rps'].mean(),len(g))]
        tab=pd.DataFrame(rows,columns=['model','population','metric','value','n']); fi.check_primary_table(tab,x,'M2')
        tab.loc[0,'value']+=.01
        with self.assertRaises(RuntimeError): fi.check_primary_table(tab,x,'M2')

    def test_technical_combination(self):
        tech={k:True for k in ['marginal_preservation_passed','coherence_passed','numerical_convergence_passed','data_compatibility_passed']}
        out={'role':'primary_pooled','joint_NLL_CI':[.1,.2],'count_RPS_CI':[.01,.02],'bias_criterion_met':True,'noninferiority_all':{'noninferiority_established':True},'all_statistical_criteria_met':True}
        self.assertTrue(fi.add_technical(out.copy(),[tech])['primary_confirmatory_success'])
        self.assertFalse(fi.add_technical(out.copy(),[tech|{'coherence_passed':False}])['primary_confirmatory_success'])
        self.assertFalse(fi.add_technical(out|{'all_statistical_criteria_met':False},[tech])['primary_confirmatory_success'])

    def test_montana_interruption_stale_and_setup(self):
        with TemporaryDirectory() as d:
            root=Path(d); run=root/'run'; run.mkdir(); [ (run/str(y)).mkdir() for y in fg.YEARS ]; p.save_json(run/'STATUS.json',{'status':'PA_COMPLETE'})
            fg.export(run,filename='PA_REVIEW_RESULTS.zip'); fg.export(run); before=(run/'PA_REVIEW_RESULTS.zip').read_bytes()
            def success(r,out,*args,**kwargs):
                p.save_json(out/'STATUS.json',{'status':'MDT_COMPLETE'}); (out/'MDT_joint_scores.csv').write_text('test,score\nold,1\n'); return {'status':'MDT_COMPLETE'}
            with patch.object(mt,'execute',success): ms=fg.run_montana(root,run,{},1)
            fg.export(run,True,current_montana=ms)
            with zipfile.ZipFile(run/'REVIEW_RESULTS.zip') as z: self.assertTrue(any(k.endswith('MDT_joint_scores.csv') for k in z.namelist()))
            def interrupt(r,out,*args,**kwargs):
                self.assertEqual((run/'PA_REVIEW_RESULTS.zip').read_bytes(),before)
                (out/'MDT_joint_scores.csv').write_text('partial,2'); raise KeyboardInterrupt()
            with patch.object(mt,'execute',interrupt): fail=fg.run_montana(root,run,{},1)
            self.assertEqual(fail['status'],'MDT_INTERRUPTED'); self.assertNotEqual(fail['attempt_directory'],ms['attempt_directory'])
            fg.export(run,True,current_montana=fail)
            with zipfile.ZipFile(run/'REVIEW_RESULTS.zip') as z: self.assertFalse(any(k.endswith('MDT_joint_scores.csv') for k in z.namelist()))
            self.assertEqual((run/'PA_REVIEW_RESULTS.zip').read_bytes(),before)
            # Reject stale status even if a status write failed.
            with self.assertRaises(RuntimeError): fg.export(run,True,current_montana=ms)
            run2=root/'run2'; run2.mkdir(); (run2/'Montana').write_text('not a directory')
            self.assertEqual(fg.run_montana(root,run2,{},1)['status'],'MDT_FAILED')
        p.STAGE_LOG=None

    def test_mdt_input_change_and_scope(self):
        with TemporaryDirectory() as d:
            root=Path(d); fixture(root); path=root/'person_2016.csv'; original=path.read_bytes(); read=pd.read_csv
            def mutate(*args,**kwargs):
                z=read(*args,**kwargs)
                if kwargs.get('usecols')==mt.FIELDS['person']:
                    path.write_bytes(original.replace(b'Gallatin',b'Missoula',1))
                return z
            with patch.object(mt.pd,'read_csv',mutate):
                with self.assertRaisesRegex(RuntimeError,'changed during reading'): mt.read_year(root,2016)
            path.write_bytes(original); tables,_=mt.read_year(root,2016)
            # Same person_id in another unit is valid only if the source key is unit-scoped.
            z=tables['person']; duplicate=z.iloc[[0]].copy(); duplicate['unit_id']='2'; tables['person']=pd.concat([z,duplicate],ignore_index=True)
            with self.assertRaisesRegex(RuntimeError,'duplicate crash-scoped'): mt.prep(tables,2016,'crash')

if __name__=='__main__': unittest.main()
