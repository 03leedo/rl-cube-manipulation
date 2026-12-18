"""Continue a saved SAC policy in local MuJoCo. No hardware or ROS."""
import os,sys,time,copy,json
from pathlib import Path
from functools import partial
from multiprocessing import Pool
import numpy as np, torch
from learning.train_xyz5_direct import DirectSAC, SaveAfterUpdate
from learning.train_full import fill_buffer,sample_weights,collect
from learning.env import load_config,save_resolved
from learning.full_env import FullEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
class Anchored(DirectSAC):
    def train(self,gradient_steps,batch_size=64):
        from stable_baselines3 import SAC
        SAC.train(self,gradient_steps,batch_size)
        for _ in range(gradient_steps):
            obs=self.replay_buffer.sample(batch_size).observations
            with torch.no_grad(): ref=self.teacher(obs,deterministic=True)
            action=self.actor(obs,deterministic=True)
            loss=10*((action-ref)**2).sum(1).mean()
            self.actor.optimizer.zero_grad()
            loss.backward()
            self.actor.optimizer.step()
            self.logger.record('train/reference_error',loss.item())
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['teacher']
class Track(SaveAfterUpdate):
    def _on_rollout_start(self):
        if self.num_timesteps%4000==0:print('progress',self.num_timesteps,self.model._n_updates,time.time(),flush=True)
        if self.num_timesteps>self.start:super()._on_rollout_start()
def train(src,out,end,kind):
    torch.set_num_threads(1)
    cfg=load_config(src.with_name('config_resolved.yaml'))
    out.mkdir(parents=True,exist_ok=True)
    orig=load_config('policies/free_sac_56/config_resolved.yaml')
    orig['control']['full'].update(lead_xy_m=.010,lead_z_m=.025)
    orig['control']['demo_side_m']=orig['control']['full'].pop('demo_side_m',.008)
    n=8
    cache=Path('runs/demo_135.npz')
    if not cache.exists():
        seeds=list(range(1035000,1035300))
        with Pool(12) as pool:parts=pool.map(collect,[(seeds[i::4][a:b],.3,orig,None,1.) for i in range(4) for a,b in [(0,25),(25,50),(50,75)]])
        np.savez(cache,**{k:np.concatenate([d[k] for d,s in parts]) for k in parts[0][0]})
        print('regenerated demos',sum(s for d,s in parts),flush=True)
    with np.load(cache) as data:demos=dict(data)
    if kind=='original':
        make=partial(FullEnv,orig)
    else:
        from domain import Domain
        make=partial(Domain,cfg)
    env=SubprocVecEnv([make]*n,start_method='fork')
    try:
        model=Anchored.load(src,env=env,device='cpu')
        model.teacher=copy.deepcopy(model.actor).eval()
        target=end-model.num_timesteps
        assert target>0 and target%4==0
        model.set_random_seed(600+model.num_timesteps//1000)
        model.set_logger(configure(str(out/'log'),['csv']))
        model.actor_lr=1.5e-6
        model.interval=20000
        model.gradient_steps=1
        model.bc_weight=10.
        count=fill_buffer(model,demos)
        rb=src.parent/'buffer.pkl'
        if rb.is_file():model.load_replay_buffer(rb)
        model.demos=(torch.as_tensor(demos['obs']),torch.as_tensor(demos['label']),torch.as_tensor(sample_weights(demos['obs'],demos['label']),dtype=torch.float32))
        cfg['continuation']=dict(source=str(src),start=model.num_timesteps,steps=target,workers=n,initial_updates=model._n_updates,actor_lr=model.actor_lr,bc_weight=model.bc_weight,replay_demo_count=count,kind=kind,previous_replay=rb.is_file())
        save_resolved(cfg,out,cfg['effective'])
        cb=Track();cb.start=model.num_timesteps
        print('start',kind,model.num_timesteps,model._n_updates,count,flush=True)
        model.learn(target,reset_num_timesteps=False,callback=cb,log_interval=10)
        model.save(out/f'policy_{end}.zip',exclude=['demos'])
        model.save_replay_buffer(out/'buffer.pkl')
        print('finished',model.num_timesteps,model._n_updates,flush=True)
    finally: env.close()
if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
