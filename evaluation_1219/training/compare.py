import os, sys, json, time
from pathlib import Path
from multiprocessing import Pool
import torch, numpy as np
torch.set_num_threads(1)
import real, twin, robot.free_control as fc, free_refactor as ref
from stable_baselines3 import SAC
from learning.full_env import FullEnv
W=Path(os.environ['W'])
old=(fc.FreeController,fc.build_free_observation)
models={'carry_fine9':('carry',-15,2),'carry_left7':('carry',-14,0),'carry_sim':('carry',-4,3),'anchor140':('anchor140',-4,3),'anchor140_left':('anchor140',-14,0),'original':('original',-4,3),'xy5':('servo_c',-10,4),'steady_x10':('steady',-10,-4),'steady_y0':('steady',-9,0),'steady_prev':('steady',-9,-4),'kwak':('kwak',-14,0),'servo_c':('servo_c',-4,3),'steady':('steady',-4,3),'left7':('kwak',-14,0),'steady_live':('steady',-12,-4),'kwak_sim':('kwak',-4,3)}
def run(v):
 name,seeds=v
 k,x,y=models[name]
 fc.FreeController,fc.build_free_observation=(ref.FreeController,ref.build_free_observation) if name.startswith(('kwak','anchor','original')) else old
 if name=='xy5':
  import free_live
  fc.FreeController,fc.build_free_observation=free_live.FreeController,free_live.build_free_observation
 orig=twin.make
 def check(**kwargs):
  e=orig(**kwargs)
  if name=='xy5':e.config.setdefault('real',{})['free_z_gain']=.85
  e.reset(seed=8200)
  if name=='xy5':assert e.controller.z_gain==.85
  assert isinstance(e.controller,fc.FreeController),type(e.controller)
  return e
 twin.make=check
 try:
  _,out=real.job((name,str(W/(k+'.zip')),(x/1000,y/1000),seeds))
 finally:twin.make=orig
 with (W/(name+'.'+str(seeds[0])+'.json')).open('w') as f:json.dump(out,f,default=float)
 print(name,seeds[0],len(out),sum(i['ok'] for i in out),flush=True)
if __name__=='__main__':
 jobs=[(m,list(range(8200+j,8400,6))) for m in sys.argv[1:] for j in range(6)]
 with Pool(min(18,len(jobs))) as p:list(p.imap_unordered(run,jobs))
