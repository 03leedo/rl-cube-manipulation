from simulate import *
import imageio_ffmpeg as ff, mujoco as mj,subprocess as sp
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from multiprocessing import Pool
import sys
navy='#101e30';muted='#aec2d5';green='#63e9c2';white='#f5f8fc';gold='#ffd36c'
@lru_cache(None)
def font(n,b):
 return ImageFont.truetype(os.environ.get('FONT_DIR','/mnt/c/Windows/Fonts')+('/malgunbd.ttf' if b else '/malgun.ttf'),n)
def txt(d,x,y,s,n=20,c=white,b=True,anchor='lm'):
 d.text((x,y),str(s),fill=c,font=font(n,b),anchor=anchor)
def writer(p):
 return sp.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',str(p)],stdin=sp.PIPE)
def camera(az,el,dist,x,z):
 c=mj.MjvCamera();mj.mjv_defaultCamera(c);c.azimuth=az;c.elevation=el;c.distance=dist;c.lookat[:]=[x,0,z]
 return c
def shot(r,e,c):
 r.update_scene(e.data,camera=c)
 for flag in [mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION]:r.scene.flags[flag]=0
 return Image.fromarray(r.render())
def trial(job):
 name,s,preview=job
 e=make();e.reset(seed=s);m=e.model;m.vis.quality.offsamples=0
 a=camera(109,-18,.615,.221,.089);b=camera(0,-90,.268,.341,0)
 z=np.load(V/f'{name}_{s}.npz');rows=z['f'];qs=z['q']
 canvas=Image.new('RGB',(1280,720),navy);d=ImageDraw.Draw(canvas)
 txt(d,24,26,'G15    /    ADVANCED     •     '+name,19,green)
 txt(d,22,65,'큐브 집기와 운반',30)
 txt(d,498,47,f'회차  {s+1:02d} / 10',24)
 txt(d,730,47,f'SEED  {s}',24,gold)
 txt(d,970,47,'경과 시간',19,muted)
 txt(d,24,598,'시작 위치  (mm)',17,muted)
 x,y,yaw=e.initial_placement
 txt(d,24,631,f'X  {x*1000:.1f}      Y  {y*1000:+.1f}      θ  {math.degrees(yaw):+.1f}°',21)
 txt(d,464,598,'큐브 밑면 높이',17,muted)
 txt(d,694,598,'목표 안 유지',17,muted)
 txt(d,966,598,'목표 영역  50 × 50 mm',17,muted)
 txt(d,966,631,'X  390      Y  0 mm',21)
 d.line((24,657,1256,657),fill='#374c60')
 if not preview: out=writer(V/f'{name}_{s}.mp4')
 with mj.Renderer(m,476,788) as ra,mj.Renderer(m,476,432) as rb:
  for j,(q,row) in enumerate(zip(qs,rows)):
   if preview and j not in [0,95,len(rows)-1]:continue
   e.data.qpos[:]=q;e.data.time=row[0];mj.mj_forward(m,e.data)
   im=canvas.copy();d=ImageDraw.Draw(im)
   im.paste(shot(ra,e,a),(24,96));im.paste(shot(rb,e,b),(824,96))
   for x0,label in [(24,'전체 동작'),(824,'목표 영역 · 탑뷰')]:
    d.rectangle((x0,96,x0+(105 if x0==24 else 170),129),fill=navy);txt(d,x0+10,111,label,16)
   t,h,g,l,r,inside,sup,hold,cx,cy=row
   txt(d,1254,46,f'{t:05.2f} s',34,white,True,'rm')
   txt(d,464,631,f'{max(0,h):.1f} mm',22)
   txt(d,694,631,f'{hold:.2f} / 2.00 s',22,green if hold>=1.999 else white)
   for k,(label,on) in enumerate([('파지 중',g),('들기 확인',l),('집게 해제',r),('밑면 전체 진입',inside),('작업면 안착',sup)]):
    x0=26+k*201;d.ellipse((x0,685,x0+10,695),fill=green if on else '#435b72')
    txt(d,x0+22,689,label,18,green if on else muted)
   txt(d,1254,689,'MuJoCo   /   1.0×',17,muted,True,'rm')
   if preview:im.save(os.environ['PREVIEW']+f'/frame{j}.png')
   else:out.stdin.write(im.tobytes())
 if not preview:out.stdin.close();assert out.wait()==0
 e.close()
 print(name,s,len(rows),flush=True)
if __name__=='__main__':
 if 'preview' in sys.argv:trial(('GA3B',0,True))
 else:
  with Pool(8) as pool:pool.map(trial,[(n,s,False) for n in ['GA3B',] for s in [3,0,1,2,4,5,6,7,8,9]],chunksize=1)

