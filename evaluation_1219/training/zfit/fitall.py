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
 def fit(sig,level,keep,reg,weights,fade=0):
  top=torch.tensor(np.clip((z-level)/8,0,1) if fade else (z>level).astype(float))
  mask=torch.tensor(np.take([0.,*weights],part))
  cell=top*mask
  if fade:cell*=torch.tensor(np.clip((edge-3)/5,0,1))
  goal=torch.atanh(torch.tensor(smooth[:,sig],dtype=torch.double).clamp(-.985,.985))
  rhs=features.T@((goal-orig)*cell)
  w=top+(1-top)*keep
  return torch.linalg.solve(features.T@(features*w[:,None])+reg*torch.eye(len(prior)),rhs)
 definitions={
 'rz1':(1,44,.08,2,(.40,.92,.85)),
 'rz2':(1,44,.08,2,(.65,.90,1.0)),
 'rz3':(1,44,.08,2,(.80,1.,1.)),
 'rz4':(2,42,.18,4,(.5,.85,.95),1),
 'rz5':(1,40,.20,4,(.55,1.,1.),1),
 'rz6':(2,44,.08,2,(.44,.70,.85)),
 'rz7':(0,42,.12,2,(.65,1.,1.1),1),
 'rz8':(1,43,.08,2,(.30,.75,.90),1)}
 for k,args in definitions.items():
  change=fit(*args)
  replace_z(actor,(prior+change).float())
  base.save(W/(k+'.zip'),exclude=['demos'])
  print(k,change.norm().item(),flush=True)
if __name__=='__main__':train()
