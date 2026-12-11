"""#41 탑뷰(top_view)에서 하강 높이별로 큐브가 보이는 비율.

분할 렌더로 큐브 화소 수를 세어 회차 시작 때 대비 비율로 낸다 (그리퍼가 큐브 위 15 mm 안일 때만).
사용 (저장소 루트에서): MUJOCO_GL=osmesa PYTHONPATH=. python3 records/topview_visibility.py runs/<run> <seed 수>
"""
import sys, math, numpy as np, mujoco, collections
from pathlib import Path
from stable_baselines3 import SAC
from learning.env import PickPlaceEnv, load_config
run=Path(sys.argv[1]); seeds=range(100,100+int(sys.argv[2]))
cfg=load_config(run/'config_resolved.yaml')
env=PickPlaceEnv(config=cfg, variant='smooth')
model=SAC.load(run/'policy_best.zip', device='cpu')
m=env.model
cube_geoms=[g for g in range(m.ngeom) if 'cube' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or '')]
r=mujoco.Renderer(m, 480, 640); r.enable_segmentation_rendering()
def count(d):
    r.update_scene(d, camera='top_view'); seg=r.render()[..., 0]
    return int(np.isin(seg, cube_geoms).sum())
bins=collections.defaultdict(list)
for seed in seeds:
    full={}
    def cb(rec):
        st=rec['stage']
        if 'n' not in full: full['n']=count(env.data)
        if st in ('APPROACH','ALIGN_DESCEND','CLOSE'):
            z=1000*rec['eef_position_m'][2]
            dxy=1000*math.dist(rec['eef_position_m'][:2], rec['cube_position_m'][:2])
            if dxy<15:
                key=('CLOSE' if st=='CLOSE' else f'{int(z//10)*10:3d}mm')
                bins[key].append(count(env.data)/max(full['n'],1))
    env._tick_callbacks=[cb]
    obs,_=env.reset(seed=seed); done=False
    while not done:
        obs,_,te,tr,info=env.step(model.predict(obs,deterministic=True)[0]); done=te or tr
for k in sorted(bins, key=lambda s:(s=='CLOSE', -int(s[:3]) if s!='CLOSE' else 0)):
    v=np.array(bins[k]); print(f'{k:>6s}: 보이는 비율 평균 {v.mean():.0%}, 최소 {v.min():.0%} (n={len(v)})')
