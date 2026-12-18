"""Continue a single SAC network, using existing actor, critics, targets and optimizer state."""
import os,csv,time,sys
from pathlib import Path
from collections import deque
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
from learning.train_xyz5_direct import DirectSAC, BaseCallback, configure, SubprocVecEnv, FullEnv, load_config, save_resolved, collect, fill_buffer
torch.set_num_threads(1)
out=Path(__file__).resolve().parent
src=Path("runs/xyz5_sac_long_1218/policy_12000.zip").resolve()
total=1200000
n=6
class CameraEnv(FullEnv):
    def reset(self,*,seed=None,options=None):
        if seed is not None or not hasattr(self,"cam"):
            self.cam=np.random.default_rng(seed)
        rng=self.cam
        self.delayed=rng.random()<0.5
        self.delay=rng.uniform(.06,.12)
        self.p=rng.uniform(0,.08)
        self.occlude=rng.uniform(.025,.065) if rng.random()<.7 else None
        self.next_frame=rng.uniform(0,.059)
        self.blocked=0
        self.last_seen=None
        self.queue=deque()
        return super().reset(seed=seed,options=options)
    def _measure(self):
        m=super()._measure()
        if not self.delayed:return m
        t=self.data.time
        if self.last_seen is None:self.last_seen=m["seen_cube"]
        while self.next_frame<=t+1e-9:
            c=self.next_frame
            self.next_frame+=.059
            if c<self.blocked:continue
            if self.cam.random()<self.p:
                self.blocked=c+self.cam.exponential(.08)
                continue
            xyz=m["pose"].center
            if self.occlude is not None and np.linalg.norm(m["eef"][:2]-xyz[:2])<.03 and m["eef"][2]<xyz[2]+.0125+self.occlude:continue
            self.queue.append((c+self.delay,m["seen_cube"]))
        while self.queue and self.queue[0][0]<=t+1e-9:self.last_seen=self.queue.popleft()[1]
        m["seen_cube"]=self.last_seen
        return m
class Credit:
    """Training rewards only. Never touch actions, physics, success, or the transition to HOLD."""
    def reset(self,**kwargs):
        self.near_time=0.
        self.last_wait_cost=0.
        return super().reset(**kwargs)
    def _score(self,m):
        phi=super()._score(m)
        c=self.controller
        st=m['status']
        if c._lifted and st.released and c.all_phases:
            z=m["eef"][2]
            h=c.config.transport_height_m-c.config.z_tolerance_m
            goal=np.asarray(self.config['task']['goal_center_xy_m'])
            lateral=min(1.,float(np.linalg.norm(m['eef'][:2]-goal))/.06)
            hold=2.*min(1.,c.hold_elapsed_s/2.)
            # Withhold idle hold and horizontal clearance credit below physical clearance.
            # Smooth height progress over the final 40mm. No repeated transition bonus.
            if z<h and "HOLD" not in self._stage_entry:
                phi-=lateral+hold
                phi-=1.5*np.clip((h-z)/.040,0.,1.)
        return float(phi)
    def _tick(self,action):
        before=float(self.data.time)
        reward,terms=super()._tick(action)
        m=self._measured
        dt=float(self.data.time)-before
        near=(self.controller.phase.name=="TRANSPORT" and self.controller._lifted
              and m["grasped"] and m["status"].bottom_inside
              and m["eef"][2] <= self.config["control"]["place_height_m"]+.010)
        self.near_time=self.near_time+dt if near else 0.
        # After a grace period only. Charge for prolonged holding over the target,
        # never pay for an open command or for dropping a cube.
        self.last_wait_cost=.4*dt if self.near_time>.50+1e-9 else 0.
        terms["time"]-=self.last_wait_cost
        return reward-self.last_wait_cost,terms
class ShapedCamera(Credit,CameraEnv):pass
class ShapedDemo(Credit,FullEnv):pass

class Placement(Credit,CameraEnv):
    def _tick(self,action):
        was_grasped=self._measured["grasped"]
        previous=self.controller.phase.name
        pos=self._measured['pose'].center[:2].copy()
        reward,terms=super()._tick(action)
        self.release_cost=0.
        if self.controller._lifted and (self.controller.phase.name in ('LOWER_RELEASE','RETREAT') or previous in ('LOWER_RELEASE','RETREAT')):
            goal=np.asarray(self.config["task"]["goal_center_xy_m"])
            after=self._measured['pose'].center[:2]
            increase=float(np.linalg.norm(after-goal)-np.linalg.norm(pos-goal))
            # Charge only outward movement, never add a bonus for repeated oscillation.
            self.release_cost=100.*max(0.,increase-.0001)
            terms["progress"]-=self.release_cost
        # No commands or thresholds changed. Charge only for the first three closing
        # frames, against the real cube position before it can be pushed by a jaw.
        self.close_cost=0.
        if previous=="APPROACH" and self.controller.phase.name=="CLOSE":
            self.close_origin=pos.copy()
            self.close_frames=0
        if self.controller.phase.name=="CLOSE" and not was_grasped and getattr(self,"close_frames",3)<3:
            self.close_frames+=1
            xyz=self._measured["eef"]
            xy=float(np.linalg.norm(xyz[:2]-self.close_origin))
            dz=abs(float(xyz[2])-self.controller.config.grasp_height_m)
            error=max(xy,dz)
            self.close_cost=.35*float(np.clip((error-.002)/.003,0.,1.))
            terms["progress"]-=self.close_cost
        return reward-self.release_cost-self.close_cost,terms
def rollouts(job):
    seeds,source,cfg=job
    policy=DirectSAC.load(source,device="cpu")
    assert policy.action_space.shape==(5,) and policy.observation_space.shape==(31,)
    env=Placement(cfg)
    data={k:[] for k in ('obs','action','next_obs','reward','done')}
    stats=[]
    try:
        for seed in seeds:
            x,_=env.reset(seed=seed)
            length=0
            cost=0.
            while True:
                action=policy.predict(x,deterministic=True)[0]
                y,r,t,tr,info=env.step(action)
                length+=1
                cost+=env.release_cost
                for k,v in zip(data,(x,action,y,r,t)):data[k].append(v)
                x=y
                if t or tr:break
            stats.append([seed,policy.num_timesteps,length,int(info["success"]),info["termination_reason"],cost])
    finally:env.close()
    return {k:np.asarray(v,dtype=np.float32) for k,v in data.items()},stats

class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%600==0:
            (out/'progress.txt').write_text(f"{self.num_timesteps} {self.model._n_updates} {time.time()}\n")
        return True
    def _on_rollout_start(self):
        s=self.num_timesteps
        if s>12000 and (s%12000==0 or (s<24000 and s%3000==0)):
            save(self.model,s)
def save(m,s):
    tmp=out/'pending.zip'
    m.save(tmp)
    tmp.replace(out/f'policy_{s}.zip')
    print('saved',s,m._n_updates,flush=True)
    if s%120000==0:
        m.save_replay_buffer(out/'pending.pkl')
        (out/'pending.pkl').replace(out/'replay_latest.pkl')
        (out/'replay_step.txt').write_text(str(s))
if __name__=='__main__':
    cfg=load_config(src.with_name("config_resolved.yaml"))
    cfg.pop('effective',None)
    hp=cfg['training']
    hp.update(demo_episodes=0,teacher_episodes=96,reach_floor_probability=0.,reach_floor_max_m=0.,actor_lr=2e-7,buffer_size=300000)
    hp["observation_noise"]["cube_yaw_std_rad"]=.045
    cfg["reward"].update(clearance_deficit_weight=1.5,wait_grace_s=.5,wait_cost_per_s=.4,gate_hold_on_clearance=True,release_outward_weight=100.,release_deadband_m=.0001,close_weight=.35,close_target_m=.002,close_frames=3)
    save_resolved(cfg,out,dict(source=str(src),start=12000,steps=total,seed=141,workers=n,algorithm="SAC",camera="50% delayed 60-120ms with drop and occlusion",replay="unmodified SAC teacher actions, successful and failed episodes",teachers=[12000,72000],interval=12000))
    jobs=[(list(range(640000+i,640096,n)),src if i%2==0 else src.with_name("policy_72000.zip"),cfg) for i in range(n)]
    print("rebuilding replay",flush=True)
    with ProcessPoolExecutor(n) as pool: parts=list(pool.map(rollouts,jobs))
    demos={k:np.concatenate([d[k] for d,_ in parts]) for k in parts[0][0]}
    with (out/'teachers.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['seed','step','transitions','success','reason','release_cost']); w.writerows(r for _,rows in parts for r in rows)
    env=SubprocVecEnv([partial(Placement,cfg) for _ in range(n)],start_method="fork")
    try:
        m=DirectSAC.load(src,env=env,device="cpu",buffer_size=300000,seed=141)
        assert m.num_timesteps==12000 and m._n_updates==2000 and m.action_space.shape==(5,) and m.observation_space.shape==(31,)
        m.actor_lr=hp["actor_lr"]
        m.set_logger(configure(str(out/"log"),["csv"]))
        print("resumed",m.num_timesteps,m._n_updates,"teacher transitions",fill_buffer(m,demos),flush=True)
        m.learn(total-m.num_timesteps,callback=Progress(),log_interval=10,reset_num_timesteps=False)
        save(m,m.num_timesteps)
        print("complete",flush=True)
    finally:env.close()

