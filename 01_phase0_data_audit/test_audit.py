"""Synthetic regression test; never reads project datasets."""
import importlib.util, tempfile, subprocess, sys, json, zipfile
from pathlib import Path
import pandas as pd
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('01_run_audit.py')); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def fixtures(root,y):
    d=root/f'Statewide_{y}';d.mkdir()
    crashes=[];people=[];units=[];roads=[]
    for i,inj,roles,types,flags,expected,declared in [(1,[1,2,0],[1,2,1],[1,1,2],[0,0,0],3,2),(2,[1,0],[1,2],[1,1],[0,1],2,1),(3,[2,8],[1,2],[1,1],[0,0],2,1),(4,[5],[1],[1],[0],1,1),(5,[2,2],[1,2],[1,1],[0,0],2,2),(6,[0],[1],[1],[0],1,1)]:
        crn=str(y*100+i); crashes.append(dict(CRN=crn,CRASH_YEAR=y,PERSON_COUNT=expected,TOTAL_UNITS=declared,MAX_SEVERITY_LEVEL=1 if i in (1,2) else 2,FATAL_COUNT=3 if i==1 else int(1 in inj),SUSP_SERIOUS_INJ_COUNT=inj.count(2),SUSP_MINOR_INJ_COUNT=0,POSSIBLE_INJ_COUNT=0,UNK_INJ_DEG_COUNT=inj.count(8),UNK_INJ_PER_COUNT=0,COLLISION_TYPE=1,URBAN_RURAL=1))
        for u in set(types): units.append(dict(CRN=crn,UNIT_NUM=u,UNIT_TYPE=1,PEOPLE_IN_UNIT=types.count(u),NON_MOTORIST=0))
        for j,(sev,role,u,flag) in enumerate(zip(inj,roles,types,flags),1): people.append(dict(CRN=crn,UNIT_NUM=u,PERSON_NUM=0 if i==6 else j,INJ_SEVERITY=sev,PERSON_TYPE=role,RESTRAINT_HELMET=3,NON_MOTORIST=flag))
        for r in (1,2): roads.append(dict(CRN=crn,RDWY_SEQ_NUM=r,SPEED_LIMIT=35+10*r,LANE_COUNT=r,ACCESS_CTRL=r,ROAD_OWNER=r))
    for t,rows in [('CRASH',crashes),('PERSON',people),('VEHICLE',units),('ROADWAY',roads)]: pd.DataFrame(rows).to_csv(d/f'{t}_{y}.csv',index=False)
    if y==2017:
        with zipfile.ZipFile(root/f'Statewide_{y}.zip','w') as z:
            for f in d.iterdir(): z.write(f,f.name);f.unlink()
        d.rmdir()

def test():
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp);root=base/'data';root.mkdir();out=base/'output'
        for y in m.YEARS: fixtures(root,y)
        (root/'Statewide_2023.zip').write_text('sealed invalid archive')
        a=m.audit(2022,root)
        def row(i,**kw): return next(x for x in a[m.FILES[i-1]] if all(x.get(k)==v for k,v in kw.items()))
        assert row(17,metric='conflicting_person_or_unit')['records']==1
        assert row(18,population='basic_complete')['crashes']==3
        assert row(18,population='complete_labels')['crashes']==2
        assert row(18,population='nested_eligible')['crashes']==1
        assert row(16,population='nested_complete',field='FATAL_COUNT')['derived_less']==1
        assert row(6,population='complete_nested',pair_type='same_motor_vehicle')['both_KA']==1
        assert row(6,population='complete_nested',pair_type='different_motor_vehicles')['pairs']==2
        assert row(21,table='PERSON',field='PERSON_NUM',metric='zero')['count']==1
        assert row(11,metric='multiple_nonblank_values_disagree',category='LANE_COUNT')['count']==6
        cmd=[sys.executable,str(Path(m.__file__)),'--root',str(root),'--output',str(out)]
        subprocess.run(cmd,check=True)
        run=next((out/'Phase_0_PennDOT_Audit').iterdir()); meta=run/'run_metadata.json'; j=json.loads(meta.read_text()); assert j['status']=='COMPLETE'; assert len(j['completed_years'])==7
        assert len(pd.read_csv(run/m.FILES[18]))>0
        before={f:(run/f).read_bytes() for f in m.FILES}; j['status']='INTERRUPTED';meta.write_text(json.dumps(j));(run/'annual_checkpoints'/'2022.json').unlink()
        subprocess.run(cmd,check=True)
        assert all((run/f).read_bytes()==b for f,b in before.items()); assert 'Resuming: verified checkpoint 2016' in (run/'audit.log').read_text()
        print('PASS: all synthetic regression tests, seven years, ZIP, sealed sentinel, resume equivalence')
if __name__=='__main__': test()
