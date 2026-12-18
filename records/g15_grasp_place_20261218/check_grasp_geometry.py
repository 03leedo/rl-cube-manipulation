"""Offline check. Run from repository root with PYTHONPATH=. python3 records/g15_grasp_place_20261218/check_grasp_geometry.py"""
import csv, json, subprocess
from pathlib import Path
import numpy as np
import yaml
from robot.adapter import forward_matrix, solve

root=Path(__file__).resolve().parent
commits=dict(zip('002007 004922 034947 035357 041618 043328 060450 063617'.split(),
                 'fd02223 1ab56c1 ddc474e ddc474e 67273b3 80596a4 4a4e5a1 de5cc59'.split()))
rows=[]
for rid,rev in commits.items():
    cfg=yaml.safe_load(subprocess.check_output(['git','show',rev+':config.yaml']))
    off=np.array(cfg['real']['gripper_frame_to_grasp_center'])
    z=cfg['real']['surface_z_m']+cfg['task']['cube_size_m']/2
    r=list(map(json.loads,(root/rid/'control.jsonl').open()))
    start=next(i['monotonic_s'] for i in r if i['event']=='policy_started')
    cmd=next(i for i in r if i['event']=='published' and i['monotonic_s']>=start and not i['opened'])
    t=cmd['monotonic_s']
    seq=min((i for i in r if i['event']=='step'),key=lambda i:abs(i['monotonic_s']-t))['cube_seq']
    mons=[i for i in r if i['event']=='monitor' and i['monotonic_s']>start]
    m=next(i for i in mons if i['monotonic_s']>=t)
    cubes=[i['samples']['cube']['value'] for i in mons if 'cube' in i['samples'] and i['samples']['cube']['value']['valid']]
    cube=min(cubes,key=lambda c:abs(c['seq']-seq))
    s=m['samples']
    q=np.array(s['joints']['value'])
    fk=np.array(s['fk']['value'])
    obs=forward_matrix(q[:5])
    qc=solve(q[:5],cmd['frame_xyz'],cmd['pitch'],roll=cmd['roll'])
    for kind,rot,w,dt in [('command',forward_matrix(qc)[:3,:3],np.array(cmd['frame_xyz']),0),
                          ('monitor',obs[:3,:3],fk,m['monotonic_s']-t)]:
        local=rot.T@(np.array([cube['x_m'],cube['y_m'],z])-w)
        centre=w+rot@off
        rows.append([rid,kind,round(dt,3),seq,cube['seq'],round(q[5],3) if kind=='monitor' else '',
                     *np.round(np.r_[w[2],centre[2],local,local-off,off,np.linalg.norm(fk-obs[:3,3])]*1000,2)])
with (root/'grasp_geometry.csv').open('w') as out:
    writer=csv.writer(out)
    writer.writerow('run kind delay_s requested_seq used_seq grip_rad wrist_z_mm centre_z_mm cube_local_x_mm cube_local_y_mm cube_local_z_mm dx_mm dy_mm dz_mm offset_x_mm offset_y_mm offset_z_mm fk_check_mm'.split())
    writer.writerows(rows)
