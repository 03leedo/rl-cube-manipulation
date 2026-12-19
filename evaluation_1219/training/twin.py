"""실물 닮은 시뮬. 실물 4회와 같은 큐브 위치에서 mix(-14 mm)를 돌려 놓는 순간이 맞는 조건(지연, 서보 힘, 마찰)을 찾는다."""
import sys,math,collections,itertools,numpy as np
from multiprocessing import Pool
CUBE=[(.2992,-.0131,-.05),(.2925,.0533,.04),(.3056,.0274,.36),(.3001,.0533,.50)]
def make(off=(-.014,0.),delay=0,kp=70.,fr=0.,tw=0.,axis=None,d=.075,tau=.10,ready=True):
    from learning.env import load_config
    from learning.full_env import FullEnv
    cfg=load_config('policies/free_sac_56_mix/config_resolved.yaml'); T=cfg['training']; T.update(edge_probability=0.,miss_probability=0.,reach_floor_probability=0.,command_delay_ticks=[delay,delay]); cfg['model']['real_servo']['kp_range']=[kp,kp]; cfg['control']['place_offset_xy_m']=list(off)
    if d: T['servo_response']=dict(delay_s=[d,d],tau_s=[tau,tau])
    if not delay: T.pop('command_delay_ticks')
    if ready: cfg['model']['start_center_range'].update(x_m=[.232,.240],y_m=[0.,.010],z_m=[.055,.065],roll_rad=[1.25,1.45],cube_clearance_m=.04)
    if axis is not None: cfg['control']['grasp_axis_yaw_rad']=axis
    env=FullEnv(config=cfg)
    import mujoco
    for j in range(env.model.nu):
        jn=env.model.actuator_trnid[j,0]
        if j in env.robot.actuators[:5]: env.model.dof_frictionloss[env.model.jnt_dofadr[jn]]=fr
    env.TW=tw; s0=env._start_mismatch
    def sm(): s0(); env._twist=tw
    env._start_mismatch=sm; return env
def run(env,pol,s,cube):
    o,i=env.reset(seed=s,options={'placement':dict(x_m=cube[0],y_m=cube[1],yaw_rad=cube[2])}); d=False; was=True; nb=0; r={}; t=0; Z=[]; lag=[]; PH=[]
    while not d:
        st=env._controller_state(env._measured); o,_,x,y,i=env.step(pol.predict(o,deterministic=True)[0]); d=x or y; t+=.05; c=env.controller; op=c.open_command
        PH.append((0 if op and not c._lifted else 1 if not op else 2,*(1000*env._measured['eef'])))
        if was and not op: nb+=1; r.setdefault('tc',t)
        if op and not was and c._lifted: r.update(to=t,ex=1000*st.eef_position_m[0],ey=1000*st.eef_position_m[1],yaw=math.degrees(st.gripper_yaw_rad))
        if not op and c._lifted and c.target: Z.append(1000*c.target[2]); lag.append(1000*(c.target[2]-env._measured['eef'][2]))
        was=op
    A=np.array(PH)
    for n,k in (('wa',0),('wc',1)):
        P=A[A[:,0]==k][:,1:]; D=np.diff(P,axis=0) if len(P)>1 else np.zeros((1,3))
        r[n]=float(np.abs(D[:,2]).sum()-abs(D[:,2].sum())) if k==0 else float(max(0,np.abs(D[:,2]).sum()-2*(P[:,2].max()-P[0,2]) if len(P) else 0))
        big=D[np.abs(D[:,2])>.3][:,2]; r[n+'f']=int((np.sign(big[1:])!=np.sign(big[:-1])).sum())
    q=env._cube_pose(); r.update(ok=bool(i['success']),nb=nb,T=t,cx=1000*q.center[0],cy=1000*q.center[1],lag=np.median(lag) if lag else np.nan); return r
def job(a):
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import SAC
    k,path,seeds=a; env=make(**dict(k)); pol=SAC.load(path,device='cpu'); return k,path,[run(env,pol,s,CUBE[s%4]) for s in seeds]
def show(v):
    g=[x for x in v if 'to' in x]; m=lambda q:np.median([x[q] for x in g]) if g else float('nan')
    return '성공 %d/%d 한번 %d | 닫기 %.1f 놓기 %.1f초 | 놓을 때 x %.0f y %+.0f 손목 %.0f도 처짐 %.0f | 큐브 %.0f,%+.0f'%(sum(x['ok'] for x in v),len(v),sum(x['nb']==1 and x['ok'] for x in v),np.median([x.get('tc',30) for x in v]),m('to'),m('ex'),m('ey'),m('yaw'),m('lag'),np.median([x['cx'] for x in v if x['ok']] or [0]),np.median([x['cy'] for x in v if x['ok']] or [0]))
if __name__=='__main__':
    print('실물 4회: 닫기 2.5~3.2 놓기 7.1~7.6초 | 놓을 때 x 384~391 y -5~0 손목 89도 목표-측정 높이 7~15 | 큐브 388~394, +1~+9'); P='policies/free_sac_56_mix/policy_final.zip'
    K=[tuple(dict(kp=k,d=d,tau=t).items()) for k in (45.,70.,110.,300.) for d,t in ((.05,.07),(.075,.10),(.10,.13))]+[tuple(dict(kp=70.,fr=f,tw=w).items()) for f,w in ((.1,0.),(.25,0.),(0.,.08))]
    R=collections.defaultdict(list)
    with Pool(21,maxtasksperchild=1) as p:
        for k,_,o in p.imap_unordered(job,[(k,P,list(range(j,12,3))) for k in K for j in range(3)],chunksize=1): R[k]+=o
    for k in K: print(dict(k),show(R[k]))
