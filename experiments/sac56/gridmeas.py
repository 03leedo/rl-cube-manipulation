import numpy as np, os,cv2
from pathlib import Path
for k in range(10):
 im=cv2.imread(str(Path(os.environ["OUT"]).parent/'work'/f'grid{k}.png'))
 g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
 def edges(trans,inds,h):
  a=g.T if trans else g
  pts=[]
  for i in inds:
   z=a[i,h-7:h+8]
   j=abs(np.diff(z)).argmax()
   if abs(z[j]-z[j+1])<10: continue
   mid=(np.median(z[:3])+np.median(z[-3:]))/2
   p=np.flatnonzero(np.diff(z>mid))
   if len(p)!=1: continue
   j=p[0];pts.append([i,h-7+j+(mid-z[j])/(z[j+1]-z[j])])
  return np.polyfit(*np.array(pts).T,1)
 a,b=edges(False,[*range(363,387),*range(425,443)],307)
 c,d=edges(True,[*range(276,290),*range(319,339)],402)
 u=(a*d+b)/(1-a*c);v=c*u+d
 b,g,r=cv2.split(im.astype(float))
 mask=((r-g>9)&(b-g>21)&(b-r>7)&(r<162)).astype('uint8')
 cc=cv2.findContours(mask[380:431,280:330],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
 p=max(cc,key=cv2.contourArea)+np.array([280,380],np.int32)
 rect=cv2.minAreaRect(p)
 print(k,np.round([u,v,*rect[0],*rect[1],cv2.contourArea(p)],2))
 if k==0:print(cv2.boxPoints(rect))
