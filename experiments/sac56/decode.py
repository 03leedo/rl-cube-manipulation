import math, numpy as np
from robot.adapter import *
from robot.ready import policy_goal
cfg=read_yaml('config.yaml')
a=Arm(policy_config(cfg,'config.yaml','policies/free_sac_56/policy_final.zip'))
a.configure_policy()
q,w=policy_goal(a,a.ready_goal())
def decode(w,roll,pitch=.56):
    r=solve(np.array([0.,.35,.35,-.14,roll]),w,pitch,roll=roll)
    m=forward_matrix(r)
    e=w+m[:3,:3]@a.offset
    yaw=heading(m[:3,:3],a.axis)
    return [*(e*1000), math.degrees(yaw)-90, int(bottom_inside(e[:2],yaw,cfg['task']))]
if __name__=='__main__':
 print(q,w,a.controller.place_xy,decode(w,q[4]))
 data=[]
 for ln in open('trace.csv'):
    v=list(map(float,ln.split(',')))
    if len(v)!=11: continue
    t,*act,op,x,y,z,r=v
    try: res=decode(np.array([x,y,z])/1000,r)
    except ValueError: print('failed',t);continue
    data.append([t,*act,op,x,y,z,r,*res])
    print('%5.2f %5.2f %4.2f %3d %3d %3d %.1f %d'%(t,act[-1],r,*np.round(res[:3]),*res[3:]))
 np.savetxt('decoded.csv',data,delimiter=',',fmt='%.4f',header='t,ax,ay,az,grip,turn,open,wx,wy,wz,roll,tip_x,tip_y,tip_z,yaw_minus90_deg,inside_if_cube_at_target',comments='')
 for lo,hi in [(6,7),(7.6,12),(17,17.4),(17.6,19.8),(20.6,21)]:
    d=np.array([row for row in data if lo<=row[0]<=hi])
    print(lo,hi,len(d),np.round(np.ptp(d[:,10:15],axis=0),2),np.round(np.abs(np.diff(d[:,10])).sum()*180/math.pi), sum(abs(d[:,5])>=.9),sum(np.diff(np.sign(d[:,5]))!=0))
