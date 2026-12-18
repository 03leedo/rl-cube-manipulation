"""Offline only. SAC + Arm + Trial.step with delayed actuator response, no ROS or devices."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import os
import numpy as np, math, sys, copy, json
import robot.runner as rr
from robot.adapter import Arm,read_yaml,policy_config,load_policy,solve,forward_matrix,heading,bottom_inside
from robot.ready import policy_goal
from robot.free_control import build_free_observation
path=Path("config.yaml")
model=Path(os.getenv("SIM_MODEL","policies/free_sac_56/policy_final.zip"))
base=policy_config(read_yaml(path),path,model)
predict=load_policy(model,path,base)
def run(scale=1,turn=1,lag=1,gain=.55,sag=.018,mode='long',verbose=False,xy=(.2976,.0099),yaw=-.044,limit=14,pre=False,seed=0,contact=.275,noise=0.,tracefile=None,slip=(0,0),vision=(0,0),aim=(-4,3),**opts):
    cfg=copy.deepcopy(base)
    cfg["control"]["place_offset_xy_m"]=[a/1000 for a in aim]
    rng=np.random.default_rng(seed)
    full=cfg['control']['full']
    full['action_scale_m']*=scale
    full['yaw_scale_rad']*=turn
    if pre: cfg['real']['gripper_frame_to_grasp_center']=[-.0165,0.,-.014]
    full.update(opts)
    args=SimpleNamespace(mode='policy',real=False,model=model,config=path)
    actions=[]
    def obs(c,s):
        actions.append(s)
        return predict(c,s)
    with patch.object(rr,'load_policy',return_value=obs):
        trial=rr.Trial(args,cfg,lambda *a,**kw:None)
    arm=trial.arm
    q,_=policy_goal(arm,arm.ready_goal())
    c=arm.controller
    trial.started=trial.last_update=0.
    trial.last_hold_capture=trial.grasp_sample=None
    queue=[q.copy() for _ in range(lag)]
    box=np.array(xy); ang=yaw
    held=False; lifted=False; opened=True
    transitions=[]; trace=[]; released=None; first_release=None; mx=0; gt=False; fb=0; reclose=0
    frames=[]; packet=None; visible=True; done='limit'
    with patch.object(rr,'time',SimpleNamespace(monotonic=lambda:t)):
      for i in range(1,round(limit*20)+1):
        t=i*.05
        m=forward_matrix(q[:5]); fk=m[:3,3]; tip=fk+m[:3,:3]@arm.offset
        jaw=heading(m[:3,:3],arm.axis)
        if held and q[5]>.36:
            held=False; released=t
            if mode=='shift' and first_release is None: box[0]-=.018
            if first_release is None: first_release=(t,bool(bottom_inside(box,ang,cfg['task'])),mx,box.copy())
        if held:
            box=tip[:2].copy()+slip; ang=math.remainder(jaw,math.pi/2); mx=max(mx,tip[2]-.019)
            lifted|=mx>.010
        if mode=="glitch": visible=t<1.58 or (t>21.76 and i%13!=0)
        elif mode=='clear': visible=True
        elif mode=='short': visible=math.dist(tip[:2],box)>.03 or i%9==0
        elif mode=='blind': visible=t<1.58
        else: visible=t<1.58 or t>21.76 or (mode!='long' and released is not None and math.dist(tip[:2],box)>.04)
        frames.append(dict(x_m=box[0]+vision[0]*np.clip((box[0]-.33)/.05,0,1)+noise*rng.normal()-(.018 if mode=='bias' and released else 0),y_m=box[1]+vision[1]*np.clip((box[0]-.33)/.05,0,1)+noise*rng.normal(),yaw_rad=ang+noise*50*rng.normal(),capture_stamp_sec=t))
        if visible:
            packet=frames[max(0,len(frames)-3)]
            trial.occluded_since=None
        elif trial.occluded_since is None: trial.occluded_since=t
        trial.samples['fk']=(fk,t)
        trial.check=lambda now:(q,fk,packet)
        try: trial.step()
        except ValueError as exc:
            if "IK rejected" not in str(exc):raise
            done="ik_failure"; break
        if trial.started is None:
            done=c._last_command.reason; break
        target=trial.target; fb+=bool(target.fallback)
        if target.opened!=opened:
            opened=target.opened
            transitions.append(round(t,2))
            if released and not opened: reclose+=1
        s=actions[-1]
        trace.append([t,*tip,q[4],q[5],target.roll,*c.previous_action,s.bottom_inside,*s.cube_position_m[:2],*box,held,visible])
        if verbose and (i%4==0 or t in transitions):
            print(f'{t:5.2f}',np.round(tip*1000).astype(int), 'roll %.2f->%.2f grip %.2f'%(q[4],target.roll,q[5]),int(opened),int(s.grasped),int(s.bottom_inside),np.round(np.array(s.cube_position_m[:2])*1000).astype(int),np.round(c.previous_action,2))
        goal=solve(q[:5],target.frame_xyz,target.pitch,roll=target.roll)
        # Approximate angle droop proportional to extension, not a measured drive model.
        goal[1]+=sag/.34*min(1.,max(0.,(tip[0]-.17)/.2))
        queue.append(np.r_[goal,target.gripper_rad])
        demand=queue.pop(0)
        q[:5]+=np.clip((demand[:5]-q[:5])*gain,-.17,.17)
        q[5]+=np.clip(demand[5]-q[5],-.04,.04)
        if not held and q[5]<=contact and demand[5]<contact and math.dist(tip[:2],box)<.010 and abs(tip[2]-.019)<.009:
            held=True
        if held:q[5]=max(q[5],contact)
        q=np.rint(q/arm.encoder_tick)*arm.encoder_tick
    d=np.asarray(trace)
    first,second=(transitions+[limit+1,limit+1])[:2]
    def metrics(lo,hi):
        z=d[(d[:,0]>=lo)&(d[:,0]<hi)]
        if len(z)<2: return [None,None,None]
        return [round(math.degrees(np.ptp(z[:,4])),1),round(math.degrees(abs(np.diff(z[:,4])).sum()),1),round(float(np.mean(abs(z[:,11])>.85)),2)]
    h=d[(d[:,0]>second+.5)&(d[:,0]<second+3.5)]
    clear=False; placed=False; time=None
    if first_release is not None:
        time,inside,up,where=first_release
        placed=bool(inside and up>.01)
        h=d[(d[:,0]>=time)&(d[:,0]<time+4.)]
        clear=bool(len(h) and np.any((np.linalg.norm(h[:,1:3]-where,axis=1)>.04)&(h[:,3]>.035)&(h[:,5]>.58)))
    if tracefile: np.savetxt(tracefile,d,delimiter=",",fmt="%.6f",header="time,x,y,z,roll,grip,roll_target,dx,dy,dz,g,turn,inside,est_x,est_y,cube_x,cube_y,held,visible",comments="")
    stay=False; late=None; closeup=None
    if time is not None:
        h=d[d[:,0]>=time+2.75]
        if len(h):
            far=(np.linalg.norm(h[:,1:3]-where,axis=1)>.04)&(h[:,3]>.035)&(h[:,5]>.58)
            stay=bool(len(h)>=8 and far.mean()>=.95)
            late=round(math.degrees(np.ptp(h[:,4])),2)
            closeup=round(float(far.mean()),3)
    steady=None
    if time is not None:
        w=d[(d[:,0]>=time+3.5)&(d[:,0]<time+7.5)]
        if len(w)>=20:steady=[round(math.degrees(np.ptp(w[:,4])),2),round(1000*float(np.ptp(w[:,3])),1)]
    z=d[d[:,0]<first,4]
    extra=round(math.degrees(np.abs(np.diff(z)).sum()-abs(z[-1]-z[0])),2) if len(z)>1 else None
    return dict(first_xy=first_release[3].tolist() if first_release else None,excess=extra,steady=steady,end=t,seed=seed,xy=xy,yaw=yaw,contact=contact,noise=noise,stay=stay,far=closeup,late=late,placed=placed,release=time,scale=scale,turn=turn,lag=lag,gain=gain,sag=sag,mode=mode,reason=done,changes=transitions[:6],lift=round(1000*mx),inside=bool(bottom_inside(box,ang,cfg['task'])),clear=clear,again=reclose,approach=metrics(.0,first),carry=metrics(first,second),after=metrics(second+.5,second+4.5),fb=fb)
if __name__=='__main__':
    for p in sys.argv[1:]:print(json.dumps(run(**json.loads(p))),flush=True)
