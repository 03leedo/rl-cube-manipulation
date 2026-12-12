"""Offline sample only. Run from repo root with python -m records.offline_x400.check."""
import json, math, yaml
from pathlib import Path
import numpy as np
from robot.adapter import Arm, read_yaml, solve, forward_matrix, check_workspace
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import FIXED, rx, rz
out=Path(__file__).parent
cfg=read_yaml('config.yaml')
limits=Arm(cfg).hardware['pose_range_limit'].copy()
limits['X_LIMIT']=[.05,.4]
(out/'candidate.yaml').write_text(yaml.safe_dump({'offline_only':{'pose_range_limit':limits}}))
def vertices(prefix):
    arrays=[]
    for path in Path('models/assets/gripper_collision').glob(prefix+'*.stl'):
        data=np.fromfile(path,dtype=[('norm','3f'),('p','(3,3)f'),('attr','u2')],offset=84)
        arrays.append(data['p'].reshape(-1,3))
    return np.unique(np.vstack(arrays),axis=0)
# model robot.xml collision mesh transforms, in wrist_roll body
fixed=vertices('fixed')* [1,-1,-1]+[0,-.000218214,.000949706]
moving=vertices('moving')+[0,0,.0189]
def jaws(angle):
    return np.vstack([fixed,moving@(rx(math.pi/2)@rz(angle)).T+[.0202,.0188,-.0234]])
seed=json.loads(Path('records/pose_w6ercwh6/summary.json').read_text())['median_rad'][:5]
surface=cfg['model']['surface_z_m']
for pitch in [1.,cfg['model']['ik']['fixed_joint_pitch_rad']]:
    q=seed
    for xy,z0,z1,grip in [((328.4,-.6),60,19,.35),((328.4,-.6),19,60,.31),((386,3),60,60,.31),((386,3),60,20,.31),((386,3),20,20,.35),((386,3),20,20,.49854),((386,3),20,20,1.081456455)]:
        points=jaws(grip)
        start=(328.4,-.6) if z0==z1==60 else xy
        results=[]
        for target in np.linspace([*start,z0],[*xy,z1],21):
            target=target/1000
            s=solve(q,target,pitch,offset=[-.0165,0,-.01],axis=[-1.,0,0],yaw=math.pi/2,yaw_period=2*math.pi)
            xyz=forward_matrix(s)[:3,3]
            check_workspace(xyz,pitch,limits)
            q=solve(q,xyz,pitch,roll=s[4])
            t=forward_matrix(q)@np.linalg.inv(FIXED[-1])
            results.append([xyz[0],np.min(points@t[2,:3])+t[2,3]-surface])
        print(f'pitch {pitch:.4f} to {xy} z {z1} grip {grip} max X {max(x for x,z in results)*1000:.2f} mm min jaw clearance {min(z for x,z in results)*1000:.2f} mm')
