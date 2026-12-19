"""steady의 편향값을 진화 전략으로 조정(학습 전용). 점수: 성공, 한 번에 잡기, 시간, 위아래 헛움직임. es.py 출력 분"""
import sys,time,os,numpy as np
from multiprocessing import Pool
S=__import__('os').environ['ES_INIT']; E={}
def biases(a): return [p for n,p in a.named_parameters() if n.endswith('bias') and 'log_std' not in n]
def start():
    import torch; torch.set_num_threads(1); import twin
    from stable_baselines3 import SAC
    E['pol']=SAC.load(S,device='cpu'); E['b']=biases(E['pol'].actor); E['v0']=[p.detach().clone() for p in E['b']]
    E['env']=[twin.make(off=o) for o in ((-.004,.003),(-.009,0.))]
    for e in E['env']: e._start_mismatch=type(e)._start_mismatch.__get__(e)     # 어긋남을 회차 설정대로 뽑는다
def job(a):
    import torch,twin
    i,vec,seeds=a; k=0
    with torch.no_grad():
        for p,v in zip(E['b'],E['v0']): n=p.numel(); p.copy_(v+torch.as_tensor(vec[k:k+n],dtype=p.dtype)); k+=n
    out=[]
    for s in seeds:
        r=np.random.default_rng(s); env=E['env'][int(r.random()<.5)]; c=(r.uniform(.27,.33),r.uniform(-.06,.06),r.uniform(-3.14,3.14)); T=env.config['training']; hard=r.random()<.6; T['mismatch']=dict(xy_m=.008 if hard else .002,z_m=.003 if hard else .001,yaw_rad=.16 if hard else .05); env.friction_scale_range=(.5,1.3) if hard else (.7,1.3); k=float(np.exp(r.uniform(np.log(16),np.log(150)))) if hard else 70.; env.config['model']['real_servo']['kp_range']=[k,k]
        lag=.10 if r.random()<.25 else 0.; env.config['training']['servo_response']=dict(delay_s=[.05,.10+lag],tau_s=[.07,.13])
        x=twin.run(env,E['pol'],s,c); one=x['ok'] and x['nb']==1; out.append((x['ok']+.5*one-.02*x['T']-.002*min(x['wa']+x['wc'],150),x['ok'],one,x['T']))
    return i,out
def evaluate(pool,V,seeds,chunk=10):
    R=[[] for _ in V]
    for i,o in pool.imap_unordered(job,[(i,v,seeds[j:j+chunk]) for i,v in enumerate(V) for j in range(0,len(seeds),chunk)]): R[i]+=o
    return np.array([np.mean(r,0) for r in R])
if __name__=='__main__':
    out,minutes=sys.argv[1],float(sys.argv[2]); os.makedirs(out); t0=time.time(); rng=np.random.default_rng(5)
    from stable_baselines3 import SAC
    pol=SAC.load(S,device='cpu'); B=biases(pol.actor); n=sum(p.numel() for p in B); x=np.zeros(n); mom=np.zeros(n); val=list(range(300000,300400)); best=-9; g=0; sig=.02
    def save(path,x):
        import torch; k=0; q=SAC.load(S,device='cpu')
        with torch.no_grad():
            for p in biases(q.actor): m=p.numel(); p.add_(torch.as_tensor(x[k:k+m],dtype=p.dtype)); k+=m
        q.save(path,exclude=['demos'])
    with Pool(21,start) as pool:
        while time.time()-t0<minutes*60:
            if g%8==0:
                m=evaluate(pool,[x],val)[0]; print('세대',g,'%.0f분'%((time.time()-t0)/60),'검증 400회 점수 %.3f 성공 %.3f 한번에 %.3f 시간 %.1f'%tuple(m),'변화 %.3f'%np.linalg.norm(x),flush=True)
                if m[0]>best: best=m[0]; save(out+'/policy_final.zip',x)
            e=rng.normal(size=(16,n)); seeds=[int(v) for v in rng.integers(400000,10**8,40)]
            f=evaluate(pool,[x+sig*v for v in e]+[x-sig*v for v in e],seeds)[:,0]; d=f[:16]-f[16:]; grad=(d[:,None]*e).mean(0)/(d.std()+1e-6); mom=.8*mom+.2*grad; x=x+.02*mom/ (np.linalg.norm(mom)+1e-9)*np.sqrt(n)*.3; g+=1
        m=evaluate(pool,[x],val)[0]; print('마지막',g,m.round(3)); 
        if m[0]>best: save(out+'/policy_final.zip',x)
