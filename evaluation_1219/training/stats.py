import numpy as np, csv, json, sys, os
from pathlib import Path
W=Path(os.environ['W'])
O=Path(os.environ['OUT'])
O.mkdir(exist_ok=True)
labels={'kwak':'mix_left7','kwak_sim':'mix','steady_prev':'steady_-9_-4','steady_live':'steady_-12_-4','steady_x10':'steady_-10_-4','steady_y0':'steady_-9_0','xy5':'servo_c_xy5'}
models=eval(next(i for i in (W/'compare.py').read_text().splitlines() if i.startswith('models='))[7:],{'__builtins__':{}})
with (O/'simulation_trials.csv').open('w',encoding='utf-8-sig') as f,(O/'simulation_summary.csv').open('w',encoding='utf-8-sig') as g:
 a=csv.writer(f);b=csv.writer(g)
 a.writerow(['모델','보정X_mm','보정Y_mm','시드','큐브X_mm','큐브Y_mm','큐브각도_deg','성공','닫기횟수','시간_s','접근_추가상하이동_mm','운반_추가상하이동_mm','최종X오차_mm','최종Y오차_mm'])
 b.writerow(['모델','보정X_mm','보정Y_mm','성공/200','한번에성공/200','y<-30mm 성공/49','접근_상하중앙_mm','운반_상하중앙_mm','운반_상하90%_mm','성공시간중앙_s','성공X오차중앙_mm','성공Y오차중앙_mm'])
 for k,(_,x,y) in models.items():
  r=sorted([i for p in W.glob(k+'.*.json') for i in json.loads(p.read_text())],key=lambda i:i['s'])
  if not r:continue
  assert [i['s'] for i in r]==list(range(8200,8400)),k
  key=labels.get(k,k)
  for i in r:
   rng=np.random.default_rng(i['s']); px=rng.uniform(270,330);py=rng.uniform(-60,60);ang=np.degrees(rng.uniform(-3.14,3.14))
   assert abs(py-1000*i['y0'])<1e-6
   a.writerow([key,x,y,i['s'],round(px,3),round(py,3),round(ang,3),int(i['ok']),i['nb'],round(i['T'],2),round(i['wa'],2),round(i['wc'],2),round(i['cx']-390,2),round(i['cy'],2)])
  s=[i for i in r if i['ok']];q=lambda n,t=50,off=0:round(np.percentile([i[n] for i in s],t)-off,2) if s else ''
  row=[key,x,y,len(s),sum(i['nb']==1 for i in s),sum(i['y0']<-.03 for i in s),q('wa'),q('wc'),q('wc',90),q('T'),q('cx',50,390),q('cy')]
  print(*row);b.writerow(row)
