"""MuJoCo-only randomization. The actor has no access to times of hiding, movement phases or the reward."""
from sim_mj import Sim
import numpy as np,copy,math
from learning.env import ObservationNoise
class Domain(Sim):
    def __init__(self,cfg):
        super().__init__(config=copy.deepcopy(cfg))
        self.original=copy.deepcopy(cfg['model']['start_center_range'])
        self.config['training'].update(miss_probability=.02,edge_probability=.03)
    def reset(self,*,seed=None,options=None):
        if seed is not None or not hasattr(self,'randomizer'):self.randomizer=np.random.default_rng(seed)
        rng=self.randomizer
        realistic=rng.random()<.78
        if realistic:
            self.config['model']['start_center_range']=dict(x_m=[.21,.25],y_m=[-.024,.025],z_m=[.06,.08],roll_rad=[1.20,1.62],cube_clearance_m=.07)
        else:self.config['model']['start_center_range']=self.original
        self.config['model']['real_servo']['kp_range']=[12.,19.] if realistic else [16.,120.]
        self.observation_noise=ObservationNoise.from_config(self.config)
        self.blackout=float(rng.uniform(10,22)) if realistic else 0.
        self.hidden=False
        if hasattr(self,'camera'): del self.camera
        o,info=super().reset(seed=seed,options=options)
        self.delay=[self.data.ctrl[self.robot.actuators].copy() for _ in range(int(rng.integers(1,5)) if realistic else 0)]
        return o,info
    def step(self,a):
        prev=self.robot.qpos()[4]
        before=np.array(self.controller.previous_action)
        obs,reward,x,y,info=super().step(a)
        # Smoothness penalty independent of time, stage or target position.
        delta=abs(self.robot.qpos()[4]-prev)
        reward-=.18*delta+.012*float(np.square(np.asarray(a)[[0,1,2,4]]-before[[0,1,2,4]]).sum())
        return obs,reward,x,y,info
