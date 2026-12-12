# 탑뷰 가림 시뮬 비교 (#50). 사용: MUJOCO_GL=osmesa python records/occlusion_sim.py runs/<run> 0.3 wide 2.5 [k]
# 사용: occ.py run_dir thr mode(old|new) hold_s [k]
# 탑뷰 분할 렌더로 큐브가 첫 장면 대비 thr 미만 보이면 '비전이 놓침'으로 본다.
# old: 놓치면 그 회차는 실물에서 멈춤(실패). new: ALIGN/CLOSE/LIFT에서는 마지막 관측 유지, 연속 hold+0.1 s 넘으면 멈춤.
import sys, math, json, collections, numpy as np, mujoco
from pathlib import Path
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
from robot.control import Phase
run=Path(sys.argv[1]); thr=float(sys.argv[2]); mode=sys.argv[3]; hold=float(sys.argv[4]); k=float(sys.argv[5]) if len(sys.argv)>5 else 1.0
LIMIT=hold+0.1   # observation_timeout_s 0.1 s 가정
OCC=(Phase.ALIGN_DESCEND, Phase.CLOSE, Phase.LIFT) if mode!='wide' else tuple(p for p in Phase if p!=Phase.TRANSPORT)
import os
cfg=load_config(run/'config_resolved.yaml'); cfg['control']['hold_clear_back_m']=float(os.environ.get('CLEAR','0'))
env=PickPlaceEnv(config=cfg, variant='smooth'); env.model.geom_friction[:,0]*=k
model=SAC.load(run/'policy_best.zip', device='cpu'); m=env.model
cube_geoms=[g for g in range(m.ngeom) if 'cube' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or '')]
r=mujoco.Renderer(m, 480, 640); r.enable_segmentation_rendering()
def count():
    r.update_scene(env.data, camera='top_view'); return int(np.isin(r.render()[...,0], cube_geoms).sum())
orig=env._measure
st={}
def measure():
    res=orig(); t=float(env.data.time); ph=env.controller.phase
    n=count()
    if st.get('ref') is None: st['ref']=max(n,1)
    frac=n/st['ref']; vis=frac>=thr
    st['ticks'][ph.name]+=1
    if not vis: st['occ'][ph.name]+=1
    if vis:
        if st['occ_start'] is not None:
            st['runs'].append((st['occ_phase'], t-st['occ_start']))
        st['occ_start']=None; st['last']=(res['seen_cube'][0].copy(), res['seen_cube'][1])
    else:
        if st['occ_start'] is None: st['occ_start']=t; st['occ_phase']=ph.name
        if st['stop'] is None:
            if mode=='old' or ph not in OCC or st['last'] is None:
                st['stop']='vision_stop:'+ph.name
            elif t-st['occ_start']>LIMIT:
                st['stop']='stale_cube:'+ph.name
        if mode in ('new','wide') and ph in OCC and st['last'] is not None:
            res=dict(res, seen_cube=(st['last'][0].copy(), st['last'][1]))
    return res
env._measure=measure
cases=[dict(seed=s) for s in range(100,130)]+[dict(seed=0, options={'placement':{'x_m':x,'y_m':y,'yaw_rad':math.radians(w)}}) for x in (0.27,0.33) for y in (-0.06,0.06) for w in (0,45)]
ok=[0,0]; reasons=collections.Counter(); occ=collections.Counter(); ticks=collections.Counter(); longest=collections.defaultdict(float)
for i,c in enumerate(cases):
    st.update(ref=None, last=None, occ_start=None, stop=None, runs=[], occ=collections.Counter(), ticks=collections.Counter())
    obs,_=env.reset(**c); done=False
    while not done:
        obs,_,te,tr,info=env.step(model.predict(obs,deterministic=True)[0]); done=te or tr
    if st['occ_start'] is not None: st['runs'].append((st['occ_phase'], float(env.data.time)-st['occ_start']))
    for p,dur in st['runs']: longest[p]=max(longest[p],dur)
    occ.update(st['occ']); ticks.update(st['ticks'])
    good=bool(info['success']) and st['stop'] is None
    ok[0 if i<30 else 1]+=good
    if not good: reasons[st['stop'] or info['termination_reason']]+=1
print(json.dumps({'clear':cfg['control']['hold_clear_back_m'],'thr':thr,'mode':mode,'hold':hold,'k':k,'dev':ok[0],'edge':ok[1],'fails':dict(reasons),
  'occ_pct':{p:round(100*occ[p]/ticks[p]) for p in ticks if occ[p]},'longest_s':{p:round(v,2) for p,v in longest.items()}},ensure_ascii=False))
