import sys,math,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(20); torch.manual_seed(0)
def net():
    c=lambda i,o,s:[nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU()]
    return nn.Sequential(*c(3,16,1),*c(16,24,2),*c(24,32,1),*c(32,48,2),*c(48,64,1),*c(64,96,2),*c(96,96,1),nn.Flatten(),nn.Linear(96*64,128),nn.ReLU(),nn.Linear(128,5))
def load(s): D=sys.argv[1]; z=np.load(f'{D}/{s}.npz'); return torch.from_numpy(z['x']).permute(0,3,1,2).contiguous(),torch.from_numpy(z['y'])
def stat(p,y):
    k=y[:,4]<.1; e=10*(p[:,:2]-y[:,:2]).norm(dim=1)[k]; a=torch.rad2deg(torch.remainder(torch.atan2(p[:,3],p[:,2])-torch.atan2(y[:,3],y[:,2])+math.pi,2*math.pi)-math.pi).abs()[k]/4
    v=torch.sigmoid(p[:,4])>.5; return '위치 %.2f/%.2f mm 각도 %.2f/%.2f도 10도초과 %.1f%% | 보임판정: 맞는 큐브 통과 %.1f%%, 25%%넘게 가림 통과 %.1f%%'%(e.median(),e.quantile(.95),a.median(),a.quantile(.95),100*(a>10).float().mean(),100*v[k].float().mean(),100*v[y[:,4]>.25].float().mean())
if __name__=='__main__':
    D,EP=sys.argv[1],int(sys.argv[2])
    X,Y=load('train'); VX,VY=load('val'); m=net().to(memory_format=torch.channels_last); n=len(X); B=256; o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); S=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=EP*(n//B)); t=time.time()
    for ep in range(EP):
        m.train()
        for i in torch.randperm(n)[:n//B*B].view(-1,B):
            x=X[i].float()/255-.5; y=Y[i]; x=x*(1+.15*torch.randn(B,1,1,1))+.05*torch.randn(B,1,1,1)+.03*torch.randn(B,3,1,1)
            p=m(x.to(memory_format=torch.channels_last)); w=(y[:,4]<.35).float(); vis=(y[:,4]<.1).float(); sure=((y[:,4]<.1)|(y[:,4]>.2)).float()
            L=(w*F.smooth_l1_loss(p[:,:2],y[:,:2],beta=.05,reduction='none').sum(1)).mean()*2+(w*F.smooth_l1_loss(p[:,2:4],y[:,2:4],beta=.1,reduction='none').sum(1)).mean()+.3*(sure*F.binary_cross_entropy_with_logits(p[:,4],vis,reduction='none')).mean()
            o.zero_grad(); L.backward(); o.step(); S.step()
        m.eval()
        with torch.no_grad(): P=torch.cat([m((v.float()/255-.5)) for v in VX.split(500)])
        print(f'{ep+1}/{EP} {time.time()-t:.0f}s',stat(P,VY),flush=True); torch.save(m.state_dict(),f'{D}/net.pt')
