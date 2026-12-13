import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import run_pilot as p
import run_final_6fg as fg
import key_amendment_2024 as ka
from test_pilot import fixture

class KeyAmendmentTest(unittest.TestCase):
    def test_audited_whole_crash_and_strict_other_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(p,'YEARS',(2024,2025)): fixture(root)
            api=fg.annual_api(2024); clean=api['_preprocess'](root,2024)
            folder=root/'Statewide_2024'; pp=folder/'PERSON_2024.csv'; vp=folder/'VEHICLE_2024.csv'
            people=pd.read_csv(pp,dtype=str); vehicles=pd.read_csv(vp,dtype=str)
            crn='2024003'; ix=people.index[(people.CRN==crn)&(people.PERSON_TYPE=='2')][0]; unit=people.loc[ix,'UNIT_NUM']
            vehicles.loc[(vehicles.CRN==crn)&(vehicles.UNIT_NUM==unit),'UNIT_TYPE']='2'; vehicles.to_csv(vp,index=False)
            # Clean reference includes same vehicle category but original positive person key.
            clean=api['_preprocess'](root,2024)
            people.loc[ix,'PERSON_NUM']='0'; people.to_csv(pp,index=False)
            ref={t:{'sha256':p.sha(folder/f'{t}_2024.csv'),'member':None,'rows':len(pd.read_csv(folder/f'{t}_2024.csv'))} for t in p.CORE}
            with self.assertRaisesRegex(ValueError,'invalid or duplicate keys'): api['preprocess'](root,2024)
            with patch.object(ka,'H',root):
                import json
                (root/'KEY_AUDIT_2024_REFERENCE.json').write_text(json.dumps(ref))
                f,c,stats,_,_=api['preprocess'](root,2024)
                self.assertEqual(stats['raw_crashes'],80); self.assertEqual(stats['preprocessing_input_crashes'],79)
                self.assertEqual(stats['structural_key_exclusion']['removed_rows_by_table'],{'CRASH':1,'PERSON':3,'VEHICLE':2,'ROADWAY':2})
                for x,y in zip((f,c),clean[:2]):
                    pd.testing.assert_frame_equal(x.reset_index(drop=True),y[y.CRN!=crn].reset_index(drop=True))
                self.assertEqual(p.sha(pp),ref['PERSON']['sha256'])
                # A changed source cannot use the audited exception.
                pp.write_bytes(pp.read_bytes()+b'\n')
                with self.assertRaisesRegex(ValueError,'invalid or duplicate keys'): api['preprocess'](root,2024)
                # 2025 retains the strict validator.
                path=root/'Statewide_2025'/'PERSON_2025.csv'; x=pd.read_csv(path,dtype=str); x.loc[0,'PERSON_NUM']='0'; x.to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError,'invalid or duplicate keys'): fg.annual_api(2025)['preprocess'](root,2025)

if __name__=='__main__': unittest.main()
