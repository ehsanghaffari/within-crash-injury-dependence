"""Synthetic-only regression test. No local user data, no fitted user objects."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_2023 as r
import run_pilot as p
import run_step6 as a
import classical as cl
from test_pilot import fixture
class Fixed:
    def __init__(self,q): self.q=q
    def predict_proba(self,x):
        q=np.full(len(x),self.q); return np.c_[1-q,q]

def test():
    torch.set_num_threads(1); p.BOOT=12
    with TemporaryDirectory() as td:
        root=Path(td)/'raw'; root.mkdir(); old=p.YEARS; p.YEARS=(2023,)
        try: fixture(root)
        finally: p.YEARS=old
        d=root/'Statewide_2023'; cp=d/'CRASH_2023.csv'; pp=d/'PERSON_2023.csv'; c=pd.read_csv(cp,dtype=str); x=pd.read_csv(pp,dtype=str)
        c['COUNTY']='01'; c['DISTRICT']='08'; c['FATAL_COUNT']='0'; c['SUSP_SERIOUS_INJ_COUNT']=c.CRN.map(x.assign(ka=x.INJ_SEVERITY.eq('2')).groupby('CRN').ka.sum()).astype(str); c.to_csv(cp,index=False)
        for y in [2022,2024,2025]:
            try: r.source(root,y,'CRASH'); raise AssertionError('wrong year accepted')
            except ValueError: pass
        try: p.source(root,2023,'CRASH'); raise AssertionError('original source guard changed')
        except ValueError: pass
        f,c,stats,_,_=r.preprocess(root,2023); assert stats['complete']==79; v=r.roster_check(f,c); assert len(v)==80; assert r.raw_semantics(root,set(c.CRN))['verified_fatal_serious_counts_reconciled']; geo,gd=r.geo_metadata(root,set(c.CRN)); assert gd['COUNTY']['valid']==80
        assert p.feature_cols(f,'M2',True,True)==r.s.COLS
        enc={'cats':['p_PERSON_TYPE'],'levels':{'p_PERSON_TYPE':['1','2','7']},'nums':['p_age'],'mean':[40.],'std':[20.]}
        pe=cl.encoder(f,['p_age']); se=cl.encoder(c,['c_people']); p1={'beta':[-.6,0.,0.]}; p2={'beta':[-.6,0.,0.],'theta':[-.5,-.7]}; fits={'IND':{},'D1':{'theta':[-.5]},'D2':{'theta':[-.5,-.7]}}
        model=(Fixed(.25),['p_age']); models={'M2':(model,[0.,1.],fits),'M2_expanded':(model,[0.,1.],fits),'C1':((Fixed(.35),['c_people']),[0.,1.]),'direct':(Fixed(.35),Fixed(.25)),'direct_enc':enc,'direct_cal':[[0.,1.],[0.,1.]],'cal':{'aggregate':{'M2':[0.,1.],'M2_expanded':[0.,1.]},'P1_cal':[0.,1.],'P2_cal':[0.,1.],'matched_CB_cal':[0.,1.]},'selection':{'encoder':se,'fit':{'beta':[1.,0.,0.]},'weight_cap':3.},'probit':{'P1':p1,'P2':p2},'probit_enc':pe,'matched_CB':model,'matched_dep':{'D2':fits['D2']}}
        run=Path(td)/'out'; run.mkdir(); r.eval_all(f,c,geo,models,run); first=(run/'joint_scores.csv').read_bytes(); gate=(run/'secondary_endpoint_results.json').read_bytes()
        r.eval_all(f,c,geo,models,run); assert first==(run/'joint_scores.csv').read_bytes() and gate==(run/'secondary_endpoint_results.json').read_bytes()
        assert not r.s.json_read(run/'secondary_endpoint_results.json')['primary_confirmatory_claim_authorized']; assert pd.read_csv(run/'coherence_extended.csv').query('internal==True').violations.sum()==0
        a.review_zip(run)
        import zipfile
        with zipfile.ZipFile(run/'REVIEW_RESULTS.zip') as z: assert all(not k.endswith('.pkl') for k in z.namelist())
        x.loc[0,'INJ_SEVERITY']='19'; x.to_csv(pp,index=False)
        try: r.raw_semantics(root,set(c.CRN)); raise AssertionError('unknown code accepted')
        except RuntimeError: pass
    print('2023 synthetic end-to-end scoring and resume passed; no production checkpoint or raw dataset used.')
if __name__=='__main__':test()
