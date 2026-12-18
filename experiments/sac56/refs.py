import json, subprocess, math, numpy as np
from pathlib import Path
from robot.adapter import forward_matrix
def extract(code):
    date='20261216' if code.startswith('08') else '20261218'
    p=f'records/policy_real_{date}_{code}/control.jsonl'
    data=Path(p).read_text() if date=='20261216' else Path(f'records/final/references/{code}.jsonl').read_text()
    events=list(map(json.loads,data.splitlines()))
    t=next(v['monotonic_s'] for v in events if v['event']=='step')
    ph='';rows=[];mon=[]
    for v in events:
        if v['monotonic_s']<t:continue
        dt=v['monotonic_s']-t
        if v['event']=='step':ph=v['phase']
        if v['event']=='published':
            rows.append([dt,ph,v['roll'],*np.round(1000*np.array(v['frame_xyz']),2),int(v['opened'])])
        if v['event']=='monitor' and v.get('running'):
            s=v['samples'];q=s['joints']['value'];w=np.array(s['fk']['value'])
            cu=s.get('cube',{}).get('value',{})
            mon.append([dt,ph,q[4],*(w*1000),q[5],cu.get('x_m',0)*1000,cu.get('y_m',0)*1000,cu.get('yaw_rad'),v.get('cube_occluded')])
    print(code, 'hz',len(rows)/rows[-1][0],len(mon),mon[0][7:10],mon[-1][7:10])
    for phase in dict.fromkeys(r[1] for r in rows):
        z=np.array([[r[0],*r[2:]] for r in rows if r[1]==phase])
        print(phase,round(z[0,0],2),round(z[-1,0],2),'roll range, TV',np.round(np.degrees([np.ptp(z[:,1]),np.abs(np.diff(z[:,1])).sum()]),1),'end',np.round(z[-1,1:5],2))
    return dict(code=code,targets=rows,measured=mon)
if __name__=='__main__':
 out=[extract(x) for x in ['081854','082402','064802','065228','070656']]
 Path('reference.json').write_text(json.dumps(out))
