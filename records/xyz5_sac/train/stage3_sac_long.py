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
src=Path("runs/xyz5_all_direct/policy_6000.zip").resolve()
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
class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%600==0:
            (out/'progress.txt').write_text(f"{self.num_timesteps} {self.model._n_updates} {time.time()}\n")
        return True
    def _on_rollout_start(self):
        s=self.num_timesteps
        if s>6000 and (s%12000==0 or (s<24000 and s%3000==0)):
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
    hp.update(reach_floor_probability=0.,reach_floor_max_m=0.,actor_lr=2e-7,buffer_size=300000)
    hp["observation_noise"]["cube_yaw_std_rad"]=.045
    save_resolved(cfg,out,dict(source=str(src),start=6000,steps=total,seed=141,workers=n,algorithm="SAC",camera="50% delayed 60-120ms with drop and occlusion",replay="rebuilt demos",interval=12000))
    jobs=[(list(range(961000+i,961096,n)),hp["demo_noise_std"],cfg,None,1.) for i in range(n)]
    print("rebuilding replay",flush=True)
    with ProcessPoolExecutor(n) as pool: parts=list(pool.map(collect,jobs))
    demos={k:np.concatenate([d[k] for d,_ in parts]) for k in parts[0][0]}
    env=SubprocVecEnv([partial(CameraEnv,cfg) for _ in range(n)],start_method="fork")
    try:
        m=DirectSAC.load(src,env=env,device="cpu",buffer_size=300000,seed=141)
        assert m.num_timesteps==6000 and m._n_updates==1000 and m.action_space.shape==(5,) and m.observation_space.shape==(31,)
        m.actor_lr=hp["actor_lr"]
        m.set_logger(configure(str(out/"log"),["csv"]))
        print("resumed",m.num_timesteps,m._n_updates,"demos",fill_buffer(m,demos),flush=True)
        m.learn(total-m.num_timesteps,callback=Progress(),log_interval=10,reset_num_timesteps=False)
        save(m,m.num_timesteps)
        print("complete",flush=True)
    finally:env.close()

