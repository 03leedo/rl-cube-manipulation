"""Replay measured ROS IK targets offline. Run from the project root, no hardware."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from learning.env import PickPlaceEnv, load_config
from robot.adapter import forward_matrix

log = Path('records/ready_move_20261216_060630/control.jsonl')
rows = [json.loads(line) for line in log.read_text().splitlines()]
ik = [r for r in rows if r['event'] == 'ik_target']
samples = [r for r in rows if r['event'] == 'ready_tracking']
t0 = next(r['monotonic_s'] for r in ik if r['positions'][2] == ik[-1]['positions'][2])
q0 = np.array(samples[0]['measured'])
qt = np.array(ik[-1]['positions'])
qm = np.array(samples[-1]['measured'])
tick = np.pi / 2048
def ticks(q):
    return np.rint(np.array(q)/tick+2048).astype(int).tolist()

print('J3 targets per waypoint')
for i in range(3):
    s = [r for r in samples if r['index']==i]
    last_ik = [r for r in ik if r['monotonic_s']<=s[-1]['monotonic_s']][-1]
    print(i, 'planned', round(s[0]['planned'][2]/tick+2048,3), 'IK',ticks(last_ik['positions'])[2],
          'observations', len(s),'range_ms', [round(1000*(r['monotonic_s']-t0)) for r in (s[0],s[-1])],
          'observed ticks', [ticks(r['measured'])[2] for r in s])
print('last target repetitions',sum(r['positions']==ik[-1]['positions'] for r in ik))
print('start, goal, end',ticks(q0),ticks(qt),ticks(qm))
print('J3 tolerance ticks',.01/tick)
print('wrist xyz mm: start, goal, measured')
for q in [q0,qt,qm]:
    print((forward_matrix(q[:5])[:3,3]*1000).round(3))
def xyz(q):
    return 1000*forward_matrix(q[:5])[:3,3]
print('measured minus IK (mm)',(xyz(qm)-xyz(qt)).round(3))
adjusted=qm.copy()
adjusted[2]=qt[2]
print('replace only J3 with IK (mm)',(xyz(adjusted)-xyz(qt)).round(3))
print('first two planned wrist displacements from start (mm)',
      [round(np.linalg.norm(xyz(np.array(r['planned']))-xyz(q0)),3) for r in samples[1:3]])
print('final planned J3 margin at 3077 / 3079 (ticks)',
      [(0.01-abs(samples[-1]['planned'][2]-a))/tick for a in (q0[2],qm[2])])
env=PickPlaceEnv(config=load_config('policies/descend_ftpc_n_s12/config_resolved.yaml'),variant='smooth')
env.reset(seed=0,options={'placement':dict(x_m=.2643,y_m=-.0013,yaw_rad=.045)})
m,d=env.model,env.data
assert m.joint(2).name=='elbow_flex'
def pose(q):
    q=q.copy()
    q[5]-=.28
    return q
for q in [q0,qm]:
    env.robot.set_pose(pose(q))
    mj.mj_forward(m,d)
    print('gravity alone (Nm)',(-d.qfrc_bias[:6]).round(5))
print('model gains',m.actuator_gainprm[:6,0])
initial_state=d.qpos.copy()
gravity=m.opt.gravity.copy()
def simulate(g,only_elbow):
    mj.mj_resetData(m,d)
    d.qpos[:]=initial_state
    m.opt.gravity[:]=gravity*g
    env.robot.set_pose(pose(q0))
    mj.mj_forward(m,d)
    t=ik[0]['monotonic_s']
    k=0
    contacts=set()
    out=[]
    while d.time+t < t0+1:
        while k+1<len(ik) and ik[k+1]['monotonic_s']<=d.time+t:
            k+=1
        target=np.array(ik[k]['positions'])
        if only_elbow:
            target[[0,1,3,4,5]]=q0[[0,1,3,4,5]]
        env.robot.command(pose(target))
        mj.mj_step(m,d)
        for c in d.contact:
            contacts.add(tuple(m.body(m.geom_bodyid[i]).name for i in c.geom))
        if d.time+t>=t0:
            out.append([d.time+t-t0,d.qpos[2]/tick+2048])
    a=np.array(out)
    print('gravity',g,'J3 only',only_elbow,'ticks at 10/50/100/950 ms',
          np.interp([.01,.05,.1,.95],a[:,0],a[:,1]).round(3),'contacts',contacts)
for g in (1,0):
    for single in (False,True):
        simulate(g,single)
env.close()
