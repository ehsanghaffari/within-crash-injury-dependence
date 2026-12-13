import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from dependence_layer import crash_distribution,pair_joint,count_one_factor
import run_step6_final as f
import run_pilot as p
from run_recovery import stable_gh

class Tests(unittest.TestCase):
 def test_independent(self):
    prob=[.2,.3]; r=crash_distribution(prob,[1,1],[True,True],0,0,q=40,outcome=[1,0]); np.testing.assert_allclose(r['distribution'],[.56,.38,.06],atol=1e-12); self.assertAlmostEqual(r['joint_probability'],.14)
 def test_nested(self):
    r=crash_distribution([.05,.2,.3],[1,1,2],[True,True,False],1.2,.9,q=128,outcome=[1,0,1]); self.assertAlmostEqual(r['expected'],.55,places=10); self.assertTrue(.3<=r['any']<=1-.95*.8*.7); self.assertAlmostEqual(r['distribution'].sum(),1)
    p.gh=stable_gh; z=pd.DataFrame(dict(CRN=['1']*3,UNIT_NUM=['1','1','2'],PERSON_NUM=['1','2','1'],p=[.05,.2,.3],target=[1,0,1],motor=[True,True,False],c_COLLISION_TYPE=['1']*3,c_URBAN_RURAL=['1']*3,c_units=[2]*3,v_VEH_TYPE=['1']*3)); th=np.log(np.array([1.2,.9])/(2-np.array([1.2,.9]))); ev=p.evaluate(p.build_patterns(z),'D2',{'theta':th},'cpu',q=128).iloc[0]; np.testing.assert_allclose(r['distribution'],ev.distribution,atol=1e-11); self.assertAlmostEqual(-np.log(r['joint_probability']),ev.jnll,places=9)
 def test_pair(self):
    self.assertAlmostEqual(float(pair_joint(.2,.3,0)),.06); self.assertAlmostEqual(float(pair_joint(.2,.3,.5)),count_one_factor([.2,.3],.5)[2],places=12)
 def test_ni(self):
    y=[0,1,0,1]; q=[.2,.8,.2,.8]; r=f.relative_ni(y,q,q,draws=30); self.assertTrue(r['noninferiority_established']); self.assertEqual(r['upper_one_sided_95'],0); self.assertFalse(f.relative_ni(y,[.3,.7,.3,.7],q,draws=30)['noninferiority_established'])
 def test_geo(self):
    with tempfile.TemporaryDirectory() as t:
        d=Path(t); pd.DataFrame({'CRN':['001','2'],'CRASH_YEAR':[2022]*2,'COUNTY':['01','02'],'DISTRICT':['1','2'],'UNUSED':[1,2]}).to_csv(d/'CRASH_2022.csv',index=False); g,m=f.geo_metadata(d,{'1','2'}); self.assertEqual(set(g.CRN),{'1','2'}); self.assertEqual(set(g),{'CRN','COUNTY','DISTRICT'}); self.assertEqual(m['rows'],2)
        x=pd.DataFrame({'CRN':['1','2'],'n':[2,1],'y':[1,0],'IND':[.6,.1],'D2':[.5,.1]}); r,k=f.geographic(x,g,'test'); self.assertTrue(r and k)
        pd.DataFrame({'CRN':['1'],'CRASH_YEAR':[2023],'COUNTY':['1'],'DISTRICT':['1']}).to_csv(d/'CRASH_2022.csv',index=False); self.assertRaises(RuntimeError,f.geo_metadata,d,{'1'})
 def test_conditional(self):
    z=pd.DataFrame(dict(CRN=['1','1','2','2'],UNIT_NUM=['1']*4,complete=[True]*4,motor=[True]*4,p_PERSON_TYPE=['1','2','1','2'],target=[1,1,0,0],p=[.2,.3,.1,.2])); old=p.BOOT; p.BOOT=20
    try:
        out=f.conditional_scores(z,{'IND':{},'D2':{'theta':[0.,0.]}},'test'); self.assertEqual(out[0]['pairs_given_observed_KA_driver'],1); self.assertAlmostEqual(out[0]['predicted'],.3); self.assertGreater(out[1]['predicted'],.3)
    finally:p.BOOT=old
 def test_unit(self):
    p.gh=stable_gh; z=pd.DataFrame(dict(CRN=['1']*3,UNIT_NUM=['1','1','2'],PERSON_NUM=['1','2','1'],p=[.05,.2,.3],target=[1,0,1],motor=[True,True,False],complete=[True]*3,c_COLLISION_TYPE=['1']*3,c_URBAN_RURAL=['1']*3,c_units=[2]*3,v_VEH_TYPE=['1']*3)); rows,sums,checks=f.unit_counts(z,{'IND':{},'D2':{'theta':[0.,0.]}},'test'); self.assertAlmostEqual(sums[1][1].loc['1'],.55,places=10); self.assertTrue(checks[0]['checks'][-1]['passed']); self.assertEqual(rows[0]['units'],2)
 def test_ni_undefined(self):
    for first in [[0,1],[.2,.8]]:
        r=f.relative_ni([0,1],first,[0,1],draws=30)
        self.assertEqual(r['status'],'undefined_reference_score'); self.assertIsNone(r['relative_difference']); self.assertFalse(r['noninferiority_established']); self.assertFalse(r['inferiority_beyond_margin_established']); self.assertEqual(r['undefined_bootstrap_draws'],30)
    r=f.relative_ni([0,0],[.3,.3],[0,.1],draws=300)
    self.assertGreater(r['undefined_bootstrap_draws'],15); self.assertIsNone(r['upper_one_sided_95']); self.assertIsNone(r['lower_one_sided_95']); self.assertFalse(r['inferiority_beyond_margin_established'])
 def test_ni_stratified(self):
    y=np.array([0,1,0,1,0]); q=np.array([.2,.7,.1,.8,.4]); r=np.array([.3,.8,.3,.6,.2]); yrs=np.array([2024,2024,2025,2025,2025]); draws=37; seed=17
    result=f.relative_ni(y,q,r,draws=draws,seed=seed,years=yrs); rng=np.random.default_rng(seed); vals=[]
    for _ in range(draws):
        i=np.r_[rng.integers(0,2,2),rng.integers(2,5,3)]; A=((q[i]-y[i])**2).mean(); B=((r[i]-y[i])**2).mean(); vals.append((A-B)/B)
    self.assertEqual(result['strata'],{'2024':2,'2025':3}); self.assertAlmostEqual(result['upper_one_sided_95'],np.quantile(vals,.95,method='inverted_cdf'))
    self.assertRaises(ValueError,f.relative_ni,y,q,r,years=[2024])
 def test_geo_invalid(self):
    with tempfile.TemporaryDirectory() as t:
        d=Path(t); pd.DataFrame({'CRN':['1','2','3','4','5'],'CRASH_YEAR':[2022]*5,'COUNTY':['67','99','68','','X'],'DISTRICT':['12','7','0','999','']}).to_csv(d/'CRASH_2022.csv',index=False); g,m=f.geo_metadata(d,{'1','2','3','4','5'}); self.assertEqual(g.COUNTY.notna().sum(),1); self.assertEqual(g.DISTRICT.notna().sum(),1); self.assertEqual(m['diagnostics']['COUNTY']['invalid'],2); self.assertEqual(m['diagnostics']['COUNTY']['unknown_or_unlisted_placeholder'],1); self.assertEqual(m['diagnostics']['DISTRICT']['invalid'],2)
        x=pd.DataFrame({'CRN':g.CRN,'n':1,'y':0,'IND':.1,'D2':.1}); _,r=f.geographic(x,g,'test'); self.assertTrue(any(k['groups']==0 and k['spearman_IND'] is None for k in r))
 def test_coherence_enforcement(self):
    g=pd.DataFrame({'lower':[.3],'upper':[.5],'ind':[.44],'expected':[.5],'IND':[.44],'D2':[.4],'D2_multiple':[.1],'D2_expected':[.5],'C1':[.9]}); rows=f.coherence_report(g,'x','all'); f.enforce_coherence(rows); self.assertTrue(any(r['model']=='C1' and r['violations'] for r in rows))
    for col,v in [('D2',.47),('IND',.43),('D2_expected',.8),('D2_multiple',.6)]:
        bad=g.copy(); bad[col]=v; self.assertRaises(RuntimeError,f.enforce_coherence,f.coherence_report(bad,'x','all'))
 def test_ambiguous_driver(self):
    z=pd.DataFrame(dict(CRN=['1']*3,UNIT_NUM=['1']*3,complete=[True]*3,motor=[True,False,True],p_PERSON_TYPE=['1','1','2'],target=[1,0,1],p=[.2,.1,.3])); out=f.conditional_scores(z,{'IND':{},'D2':{'theta':[0.,0.]}},'test'); self.assertEqual(len(out),2); self.assertTrue(all(r['pairs_given_observed_KA_driver']==0 and r['ambiguous_driver_rows_excluded']==2 and r['Brier'] is None for r in out))
 def test_selection_empty_and_rare(self):
    c=pd.DataFrame({'complete':[True,True],'c_people':[2,2],'rare':[0.,1.]}); enc={'columns':['intercept','rare','rare__missing'],'spec':[['rare','num',0.,.001]]}; fit={'beta':[0.,-1.,0.]}; rows,features=f.selection_diagnosis(c,enc,fit,2.); self.assertIsNone(rows[0]['ESS']); self.assertEqual(rows[2]['n'],0); self.assertIsNone(rows[2]['ESS']); self.assertLess(rows[1]['ESS'],1.01); rare=features.set_index('feature').loc['rare']; self.assertTrue(rare.small_training_sd); self.assertEqual(rare.max_abs_encoded_all,1000); self.assertEqual(rare.min_contribution,-1000)
    rows,_=f.selection_diagnosis(c.iloc[:0],enc,fit,2.); self.assertTrue(all(r['n']==0 and r['ESS'] is None for r in rows))
 def test_module_invalid_and_log(self):
    for prob,unit,motor,q in [([.2],[None],[True],40),([.2],[1],['False'],40),([[.2]],[1],[True],40),([.2],[1],[True],0),([.2],[1],[True],40.5),([.2],[np.nan],[True],40),([.2],[1,2],[True],40),([.2],[pd.NA],[True],40)]:
        self.assertRaises(ValueError,crash_distribution,prob,unit,motor,1.,1.,q)
    r=crash_distribution([.2],[pd.NA],[False],1.,1.,40); self.assertAlmostEqual(r['expected'],.2)
    n=100; r=crash_distribution([1e-8]*n,[None]*n,[False]*n,0.,0.,q=16,outcome=[1]*n); self.assertEqual(r['joint_probability'],0.); self.assertAlmostEqual(r['joint_log_probability'],n*np.log(1e-8),places=8)
 def test_protocol_and_environment(self):
    self.assertEqual(f.verify_protocol(),f.p.sha(f.H/'CONFIRMATORY_PROTOCOL.md')); self.assertIn('catboost',f.software_environment()['packages'])
    with tempfile.TemporaryDirectory() as t:
        d=Path(t); (d/'CONFIRMATORY_PROTOCOL.md').write_text('changed'); (d/'PROTOCOL_FINGERPRINT.json').write_bytes((f.H/'PROTOCOL_FINGERPRINT.json').read_bytes()); self.assertRaises(RuntimeError,f.verify_protocol,d)
 def test_empty_units(self):
    rows,sums,checks=f.unit_counts(pd.DataFrame({'complete':pd.Series([],dtype=bool)}),{'IND':{}},'test'); self.assertEqual(len(rows),3); self.assertTrue(all(r['RPS'] is None for r in rows)); self.assertEqual(sums,[])
if __name__=='__main__': unittest.main()
