"""학습 사진: 실제 작업판 배경 + 정답을 아는 큐브. 상자 중심 둘레 64 mm를 1 mm/px로 편 64x64 그림을 만든다."""
import glob,math,os,sys,numpy as np,cv2
from multiprocessing import Pool
from perception.calibration import load_calibration
H=load_calibration('calibration.yaml'); INV=np.linalg.inv(H); CX=np.array([320.,240.]); N=64
def px(p): w=np.c_[p,np.ones(len(p))]@INV.T; return w[:,:2]/w[:,2:]
def base(u): w=np.r_[u,1.]@H.T; return w[:2]/w[2]
g=(np.arange(N)-(N-1)/2)*.001; GX,GY=np.meshgrid(g,g,indexing='ij')
def warp(im,c):
    q=px(np.c_[GX.ravel()+c[0],GY.ravel()+c[1]]).reshape(N,N,2).astype(np.float32); return cv2.remap(im,q[...,0],q[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def load(split):
    B=[]
    for f in sorted(glob.glob(f'vision/datasets/g15_253/images/{split}/*.jpg')):
        B.append((cv2.imread(f),[np.array(l.split()[1:5],float)*[640,480,640,480] for l in open(f.replace('/images/','/labels/').replace('.jpg','.txt')) if l.strip()]))
    return B
BG={}
def sample(split,seed):
    if split not in BG: BG[split]=load(split)
    r=np.random.default_rng([seed,{'train':1,'val':2}[split]])
    while True:
        im,L=BG[split][r.integers(len(BG[split]))]; u=r.uniform([135,200],[470,430])
        if all(np.abs(u-l[:2]).max()>l[2:].max()/2+30 for l in L): break
    yaw=r.uniform(-math.pi/4,math.pi/4); c=base(u); co,si=math.cos(yaw),math.sin(yaw); h=.0125*r.uniform(.97,1.03)
    sq=c+h*np.array([[1,1],[-1,1],[-1,-1],[1,-1]])@np.array([[co,si],[-si,co]]); top=px(sq); low=CX+(top-CX)*r.uniform(.93,1.0)+r.normal(0,.7,2)
    o=np.floor(u).astype(int)-32; S=6; P=cv2.resize(im[o[1]:o[1]+64,o[0]:o[0]+64],None,fx=S,fy=S,interpolation=cv2.INTER_LINEAR).astype(np.float32); P*=r.uniform(.75,1.2)
    T=np.array([100.,58.,92.])*r.uniform(.6,1.5)+r.normal(0,[6,5,6]); T[1]=min(T[1],min(T[0],T[2])-12); q=lambda p:np.round((p-o+.5)*S).astype(np.int32)
    empty=r.random()<.08
    if not empty:
        if r.random()<.7:                                            # 그림자
            sh=np.zeros(P.shape[:2],np.uint8); cv2.fillConvexPoly(sh,q(cv2.convexHull((np.r_[top,low+r.uniform(-9,9,2)]).astype(np.float32))[:,0]),1); a=cv2.GaussianBlur(sh.astype(np.float32),(0,0),S*1.5)*r.uniform(.1,.5); P*=1-a[...,None]
        hull=q(cv2.convexHull(np.r_[top,low].astype(np.float32))[:,0]); cv2.fillConvexPoly(P,hull,(T*r.uniform(.6,1.15)).tolist(),cv2.LINE_AA)
        for k in range(4):
            if r.random()<.5: cv2.fillConvexPoly(P,q(np.array([top[k],top[(k+1)%4],low[(k+1)%4],low[k]])),(T*r.uniform(.55,1.2)).tolist(),cv2.LINE_AA)
        cv2.fillConvexPoly(P,q(top),T.tolist(),cv2.LINE_AA)
    m=np.zeros(P.shape[:2],np.uint8); cv2.fillConvexPoly(m,q(top),1); area=max(m.sum(),1); cov=np.zeros_like(m)
    if r.random()<.45:                                               # 집게 손가락, 빨간 부분
        a=r.uniform(0,2*math.pi); d=np.array([math.cos(a),math.sin(a)]); e=np.array([-d[1],d[0]]); s=u+d*r.uniform(0,22)+e*r.uniform(-8,8); w=r.uniform(3,9); far=s+d*60
        poly=q(np.array([s-e*w*.5,s+e*w*.5,far+e*w,far-e*w])); col=(np.array([150,175,185.]) if r.random()<.65 else np.array([50,45,190.]))*r.uniform(.6,1.2)
        cv2.fillConvexPoly(P,poly,col.tolist(),cv2.LINE_AA); cv2.fillConvexPoly(cov,poly,1)
    if r.random()<.2: z=q((u+r.normal(0,13,2))[None])[0]; R=int(r.uniform(4,7)*S); cv2.circle(P,z.tolist(),R,(55,45,190),-1); cv2.circle(cov,z.tolist(),R,1,-1)
    hid=1. if empty else float((m&cov).sum()/area)
    P=cv2.GaussianBlur(P,(0,0),S*r.uniform(.45,1.1)); p=cv2.resize(P,(64,64),interpolation=cv2.INTER_AREA)+r.normal(0,r.uniform(1,4),(64,64,3)); out=im.copy(); out[o[1]:o[1]+64,o[0]:o[0]+64]=np.clip(p,0,255)
    y0,x0=max(0,o[1]-16),max(0,o[0]-16); z=out[y0:o[1]+80,x0:o[0]+80]; out[y0:o[1]+80,x0:o[0]+80]=cv2.imdecode(cv2.imencode('.jpg',z,[1,int(r.uniform(80,98))])[1],1)
    a=np.r_[top,low]; b=np.r_[a.min(0),a.max(0)]+r.normal(0,1.5,4); return out,b,c,yaw,hid
def one(a):
    cv2.setNumThreads(1); im,b,c,y,h=sample(*a); m=base((b[:2]+b[2:])/2); return warp(im,m),np.array([*(1000*(c-m)/10),math.cos(4*y),math.sin(4*y),h],np.float32)
if __name__=='__main__':
    n=int(sys.argv[2])
    with Pool(20) as p:
        for s,k in (('val',4000),('train',n)):
            R=p.map(one,[(s,i) for i in range(k)],chunksize=100); np.savez(f'{sys.argv[1]}/{s}.npz',x=np.stack([r[0] for r in R]),y=np.stack([r[1] for r in R])); print(s,len(R),'가림 10%% 미만 %.2f'%np.mean([r[1][4]<.1 for r in R]),flush=True)
    X=np.load(f'{sys.argv[1]}/val.npz')['x'][:28]; cv2.imwrite(sys.argv[3]+'/gen.png',np.vstack([np.hstack([cv2.resize(x,(160,160),interpolation=0) for x in X[i:i+7]]) for i in range(0,28,7)]))
