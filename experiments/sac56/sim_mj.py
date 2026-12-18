"""Offline, no ROS. MuJoCo contact, servo droop, command latency and occluded policy input."""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import math, json, numpy as np, sys, copy, os
from robot.free_control import build_free_observation
from robot.adapter import bottom_inside
from learning.env import load_config
from learning.full_env import FullEnv
from learning.evaluate import load_sac
MODEL=Path(os.getenv('SIM_MODEL','policies/free_sac_56/policy_final.zip'))
base=load_config(MODEL.with_name("config_resolved.yaml"))
policy=load_sac(MODEL)
REFS={0:(.2976,.0099,-.044),1:(.28252,-.03429,.76363),2:(.29933,.05944,-.00874),3:(.29374,.03454,-.17947),4:(.30905,.00737,-.15261),5:(.30180,.00226,-.10198)}
class Sim(FullEnv):
    def _apply_command(self,command,m):
        if self.delay:self.data.ctrl[self.robot.actuators]=self.delay[-1]
        super()._apply_command(command,m)
    def _advance_physics(self,before):
        a=self.robot.actuators
        self.delay.append(self.data.ctrl[a].copy())
        self.data.ctrl[a]=self.delay.pop(0)
        return super()._advance_physics(before)
    def _controller_state(self,m):
        s=super()._controller_state(m)
        if self.hidden: s=replace(s,bottom_inside=False)
        return s
    def _observation(self):
        # Physics and success use true contact, position and support. The policy sees the cached estimate.
        m=self._measured
        c=self.controller
        s=super()._controller_state(m)
        t=self._ticks*.05
        self.hidden=(1.58<=t<self.blackout)
        if not self.blackout: return np.asarray(build_free_observation(c,s,self.config),np.float32)
        if not hasattr(self,'camera'): self.camera=[(s.cube_position_m[:2],s.cube_yaw_rad)]*2
        self.camera.append((s.cube_position_m[:2],s.cube_yaw_rad))
        sample=self.camera.pop(0)
        if m["grasped"]:
            self.cached=(s.eef_position_m[:2],math.remainder(s.gripper_yaw_rad,math.pi/2))
        elif not self.hidden:
            self.cached=sample
        xy,yaw=self.cached
        s=replace(s,cube_position_m=(*xy,s.cube_position_m[2]),cube_yaw_rad=yaw,bottom_inside=bottom_inside(xy,yaw,self.config["task"]))
        return np.asarray(build_free_observation(c,s,self.config),np.float32)
def run(a):
    seed,kp,lag,scale,turn,blackout,limit=a
    cfg=copy.deepcopy(base)
    cfg['training'].update(edge_probability=0.,miss_probability=0.)
    if blackout:
        cfg['model']['start_center_range'].update(x_m=[.238,.248],y_m=[-.002,.008],z_m=[.063,.076],roll_rad=[1.25,1.52])
    if kp:cfg['model']['real_servo']['kp_range']=[kp,kp]
    f=cfg['control']['full']
    f['action_scale_m']*=scale
    f['yaw_scale_rad']*=turn
    env=Sim(config=cfg)
    env.hidden=False; env.blackout=blackout
    xyz=REFS.get(seed)
    obs,_=env.reset(seed=seed,options={'placement':dict(x_m=xyz[0],y_m=xyz[1],yaw_rad=xyz[2])} if xyz else None)
    env.delay=[env.data.ctrl[env.robot.actuators].copy() for _ in range(lag)]
    c=env.controller
    changes=[]; last=True; trace=[]; sag=[]; lift=0; first=None; ever=False; push=0; pos=env._measured['pose'].center.copy()
    for i in range(round(limit*20)):
        m=env._measured; t=i*.05
        if m['grasped']: ever=True
        if not ever:push=max(push,math.dist(pos[:2],m['pose'].center[:2]))
        if m['grasped'] and c.target and m['eef'][0]>.35:sag.append((c.target[2]-m['eef'][2])*1000)
        if m['grasped']:lift=max(lift,m['pose'].center[2]-pos[2])
        if first is None and lift>=.010 and m['gripper_open'] and not m['grasped'] and m['status'].supported: first=t
        trace.append([t,*m['eef'],env.robot.qpos()[4],float(m['gripper_open']),*m['pose'].center[:2],float(m['status'].bottom_inside),float(m['status'].supported),m['jaw_yaw'],m['pose'].yaw,*obs[12:16],obs[33]])
        obs,_,x,y,info=env.step(policy.predict(obs,deterministic=True)[0])
        if last!=c.open_command:
            changes.append(round(t,2)); last=c.open_command
        if x or y: break
    reason=env._termination_reason or 'limit'
    d=np.array(trace)
    t1,t2=(changes+[limit,limit])[:2]
    def metrics(lo,hi):
        z=d[(d[:,0]>=lo)&(d[:,0]<hi)]
        if len(z)<2:return [None,None]
        return [round(math.degrees(np.ptp(z[:,4])),1),round(math.degrees(abs(np.diff(z[:,4])).sum()),1)]
    placed=clear=stay=False; late=None; again=0
    if first is not None:
        h=d[(d[:,0]>=first)]
        far=(np.linalg.norm(h[:,1:3]-h[:,6:8],axis=1)>.04)&(h[:,3]>.035)&(h[:,5]>0)
        placed=bool(h[min(len(h)-1,6),8] and h[-1,8] and h[-1,9])
        clear=bool(far[:60].any())
        stay=bool(len(h)>62 and far[55:].mean()>=.95)
        late=metrics(first+2.75,limit)[0]
        again=sum(t>first for t in changes[::2])
    env.close()
    if seed==0 and kp==14:np.savetxt("runs/"+MODEL.parent.name+"_mj.csv",d,delimiter=",",fmt="%.6f",header="time,x,y,z,roll,open,cube_x,cube_y,inside,supported,jaw_yaw,cube_yaw,gx,gy,gxf,gyf,seen_inside",comments="")
    if os.getenv("SAVE_D"):np.savetxt(f"runs/t{seed}_{scale}.csv",d,delimiter=',',fmt="%.5f")
    rel=np.round(h[0,1:4]*1000,1).tolist() + np.round(h[min(len(h)-1,6),6:8]*1000,1).tolist()+[round(float(h[0,10]),2),float(h[0,-1])] if first else None
    steady=None
    if first is not None:
        w=h[(h[:,0]>=first+3.5)&(h[:,0]<first+7.5)]
        if len(w)>=20:steady=[round(math.degrees(np.ptp(w[:,4])),2),round(1000*float(np.ptp(w[:,3])),1)]
    def excess(lo,hi):
        z=d[(d[:,0]>=lo)&(d[:,0]<hi),4]
        return round(math.degrees(np.abs(np.diff(z)).sum()-abs(z[-1]-z[0])),2) if len(z)>1 else None
    return dict(excess=excess(0,t1),steady=steady,rel=rel,final_mm=np.round(1000*d[-1,6:8],1).tolist(),final_tip=np.round(1000*d[-1,1:4],1).tolist(),seed=seed,kp=kp,lag=lag,scale=scale,turn=turn,blackout=blackout,reason=reason,changes=changes[:6],release=first,lift=round(1000*lift,1),placed=placed,clear=clear,stay=stay,late=late,again=again,approach=metrics(0,t1),carry=metrics(t1,t2),sag=round(float(np.median(sag)),1) if sag else None,push=round(push*1000,1),end=round(t,2))
def launch(file,jobs):
    with Pool(12) as pool,open(file,'w') as f:
        for r in pool.imap(run,jobs):print(json.dumps(r),file=f,flush=True)

