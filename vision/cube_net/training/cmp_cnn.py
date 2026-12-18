"""같은 사진으로 계산식과 신경망 비교. 합성은 학습에 없던 배경, 실제는 12/18 사진."""
import sys,glob,math,torch; from gen import *; from train_cnn import net; import perception.observation as Q
def rule(a):
    cv2.setNumThreads(1); im,b,c,y,h=sample('val',a); o=Q.estimate_pose(im,np.clip(b,0,[640,480,640,480]),H,.025,.22,purple=True); m=base((b[:2]+b[2:])/2)
    return None if o is None else (*o[0],o[1]),warp(im,m),m,c,y,h
def deg(a,b): return math.degrees(abs(math.remainder(a-b,math.pi/2)))
if __name__=='__main__':
    with Pool(18) as p: R=p.map(rule,range(100000,101500),chunksize=20)
    n=net(); n.load_state_dict(torch.load(sys.argv[1]+'/net.pt')); n.eval(); torch.set_num_threads(4)
    def cnn(ims,ms):
        with torch.no_grad(): P=n(torch.from_numpy(np.stack(ims)).permute(0,3,1,2).float()/255-.5).numpy()
        return [(m[0]+p[0]*.01,m[1]+p[1]*.01,math.atan2(p[3],p[2])/4,1/(1+math.exp(-p[4]))) for p,m in zip(P,ms)]
    C=cnn([r[1] for r in R],[r[2] for r in R]); ok=[i for i,r in enumerate(R) if r[5]<.1]; hid=[i for i,r in enumerate(R) if r[5]>.25]
    for nm,G in (('계산식',[r[0] for r in R]),('신경망',[c if c[3]>.5 else None for c in C])):
        e=np.array([(1000*math.dist(G[i][:2],R[i][3]),deg(G[i][2],R[i][4])) for i in ok if G[i]]); print(nm,'합성 통과 %d/%d 위치 %.1f/%.1f mm 각도 %.1f/%.1f도 최대 %.0f 10도초과 %.1f%% | 많이 가린·빈 사진 통과 %d/%d'%(len(e),len(ok),np.median(e[:,0]),np.percentile(e[:,0],95),np.median(e[:,1]),np.percentile(e[:,1],95),e[:,1].max(),100*(e[:,1]>10).mean(),sum(G[i] is not None for i in hid),len(hid)))
    rng=np.random.default_rng(0); T=[]; S={'계산식':[], '신경망':[]}; D=[]; N=[0,0,0]; hf=em=0
    for f in sorted(glob.glob('vision/datasets/g15_253/images/*/new_*.jpg')):
        im=cv2.imread(f); L=[np.array(l.split(),float) for l in open(f.replace('/images/','/labels/').replace('.jpg','.txt')) if l.strip()]
        for v in L:
            if v[0]!=1: continue
            c=v[1:3]*[640,480]; w=v[3:5]*[640,480]; b=np.r_[c-w/2,c+w/2]; J=[(im,b)]+[(np.clip(im+rng.normal(0,3,im.shape),0,255).astype(np.uint8),b+rng.normal(0,1,4)) for _ in range(8)]
            ms=[base((q[:2]+q[2:])/2) for _,q in J]; K=cnn([warp(i,m) for (i,_),m in zip(J,ms)],ms); o=Q.estimate_pose(im,b,H,.025,.22,purple=True); N[0]+=1; N[1]+=o is not None; N[2]+=K[0][3]>.5
            if K[0][3]>.5: S['신경망'].append((max(1000*math.dist(k[:2],K[0][:2]) for k in K[1:]),max(deg(k[2],K[0][2]) for k in K[1:])))
            if o: 
                O=[Q.estimate_pose(i,q,H,.025,.22,purple=True) for i,q in J[1:]]; O=[x for x in O if x]
                if O: S['계산식'].append((max(1000*math.dist(x[0],o[0]) for x in O),max(deg(x[1],o[1]) for x in O)))
                if K[0][3]>.5: D.append((1000*(K[0][0]-o[0][0]),1000*(K[0][1]-o[0][1]),deg(K[0][2],o[1])))
            h=im.copy(); x1,y1,x2,y2=b.astype(int); h[y1-2:y2+2,x1-2:(x1+x2)//2]=(60,60,60); hf+=cnn([warp(h,ms[0])],[ms[0]])[0][3]>.5
            k=K[0]; x,y=np.clip(c.astype(int)-20,0,[600,440]); t=cv2.resize(im[y:y+40,x:x+40],(200,200),interpolation=0); co,si=math.cos(k[2]),math.sin(k[2]); p=px(.0125*np.array([[1,1],[-1,1],[-1,-1],[1,-1]])@np.array([[co,si],[-si,co]])+k[:2]); cv2.polylines(t,[np.round((p-[x,y]+.5)*5).astype(int)],True,(0,255,0) if k[3]>.5 else (0,0,255),1); cv2.putText(t,'%.2f'%k[3],(3,14),0,.45,(0,255,255),1); T.append(t)
        for _ in range(3):
            u=rng.uniform([150,220],[450,430])
            if all(np.abs(u-l[1:3]*[640,480]).max()>40 for l in L): m=base(u); em+=cnn([warp(im,m)],[m])[0][3]>.5
    print('실제 42장 통과: 계산식 %d 신경망 %d | 신경망 잘못 통과: 절반 가림 %d, 빈 바닥 %d'%(N[1],N[2],hf,em))
    for k,v in S.items(): v=np.array(v); print(k,'잡음 흔들림(8회 최대) 위치 %.1f/%.1f mm 각도 중앙 %.1f 최대 %.1f도'%(np.median(v[:,0]),v[:,0].max(),np.median(v[:,1]),v[:,1].max()))
    D=np.array(D); print('신경망-계산식: 평균 x %.1f y %.1f mm, 각도 차 중앙 %.1f 최대 %.1f'%(*D[:,:2].mean(0),np.median(D[:,2]),D[:,2].max()))
    cv2.imwrite(sys.argv[2]+'/cnn.png',np.vstack([np.hstack(T[i:i+7]) for i in range(0,42,7)]))
