from refine import *
@torch.no_grad()
def train():
 base=load('xy5'); actor=base.actor;actor.eval()
 rows=[]
 for p in sorted(D.glob('train_xy5*.npz')):
  with np.load(p) as v:
   z=v['z'];a=v['act'][:,2];ts=np.arange(len(z));start=int(v['close']);end=int(v['release'])
   part=np.where(ts<start,1,np.where(ts<end,2,3))
   cols=[]
   for sigma in (2.5,3.5,5):
    x=np.arange(-12,13);k=np.exp(-.5*(x/sigma)**2)
    cols.append(np.convolve(np.pad(a,12,mode='edge'),k/k.sum(),mode='valid'))
   rows.append((v['obs'],part,z,np.stack(cols,axis=1),np.minimum(abs(ts-start),abs(ts-end))))
 o,part,z,smooth,edge=[np.concatenate(k) for k in zip(*rows)]
 features=actor.latent_pi(torch.tensor(o,dtype=torch.float32)).double()
 features=torch.cat([features,torch.ones(len(features),1)],1)
 prior=torch.cat([actor.mu.weight[2],actor.mu.bias[2:3]]).double()
 orig=features@prior
 print('fit',len(rows),len(o),flush=True)
 def fit(sig,level,keep,reg,weights,fade=0,mode=0):
  top=torch.tensor(np.clip((z-level)/8,0,1) if fade else (z>level).astype(float))
  mask=torch.tensor(np.take([0.,*weights],part))
  cell=top*mask
  if fade:cell*=torch.tensor(np.clip((edge-3)/5,0,1))
  goal=torch.atanh(torch.tensor(smooth[:,sig],dtype=torch.double).clamp(-.985,.985))
  retreat=torch.tensor((part==3)&(z>45.))
  if mode>0:
   # Supervise residual oscillation at high clearance, only in the training labels.
   cap=torch.tensor(np.clip((61-z)/15,0,1)*.60,dtype=torch.double)
   goal[retreat]=torch.atanh(cap[retreat]) * mode+(1-mode)*goal[retreat]
  rhs=features.T@((goal-orig)*cell)
  w=top+(1-top)*keep
  return torch.linalg.solve(features.T@(features*w[:,None])+reg*torch.eye(len(prior)),rhs)
 definitions={
 'ra1':(0,42,.12,2,(.65,1.,1.),1,.6),
 'ra2':(0,42,.12,2,(.65,1.,1.),1,1.),
 'ra3':(0,42,.12,2,(.6,.9,1.15),1,.85),
 'ra4':(0,42,.15,2,(.55,.88,.85),1,.85),
 'ra5':(1,44,.22,4,(.44,.79,.75),1,.5),
 'ra6':(0,44,.28,4,(.62,.95,.90),1,.75)}
 for k,args in definitions.items():
  change=fit(*args)
  replace_z(actor,(prior+change).float())
  base.save(W/(k+'.zip'),exclude=['demos'])
  print(k,change.norm().item(),flush=True)
if __name__=='__main__':train()
