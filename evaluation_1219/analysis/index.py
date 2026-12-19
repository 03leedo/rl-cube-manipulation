from pathlib import Path
import json,math,csv,os,numpy as np
from collections import Counter
out=Path(os.environ['OUT'])
rs=[]
for f in sorted(Path('jetson/records').glob('session_*/*.jsonl')):
 a=[json.loads(l) for l in open(f) if l.endswith('\n')]
 p=[i for i in a if i['event']=='published']
 moves=[i for i in a if i['event']=='go']
 op=[i for j,i in zip(p,p[1:]) if j['opened']!=i['opened']]
 close=[i for i in op if not i['opened']];opens=[i for i in op if i['opened']]
 end=next((i for i in a if i['event']=='finished'),{})
 model=next((i['model'].split('/')[-2].replace('servo_c_low50_','') for i in a if 'model'in i and '/' in i['model']),'')
 label=('success' if end.get('success') else 'stopped' if end else 'incomplete' if moves or p else 'preflight_only' if a else 'empty')
 c=[]
 for i in a:
  if i['event']!='monitor':continue
  s=i['samples'];v=s.get('cube',{}).get('value',{})
  if v.get('valid') and not i.get('cube_occluded') and s['cube']['age_s']<.25 and 'joints' in s:
   dx=v['x_m']*1000-390;dy=v['y_m']*1000;w=v['yaw_rad'];edge=25-12.5*(abs(math.sin(w))+abs(math.cos(w)))-max(abs(dx),abs(dy))
   c.append((v['capture_stamp_sec'],s['joints']['value'][5],dx,dy,math.degrees(w),edge))
 r=dict(file=str(f),model=model,status=label,reason=end.get('reason',''),start_monotonic=a[0]['monotonic_s'] if a else None,runtime_s=end.get('elapsed_s'),close_commands=len(close),open_commands=len(opens),published=len(p),fresh_samples=len(c),start_yaw_deg=c[0][4] if c else None)
 for tag in ['first','final']:
  lo=opens[0 if tag=='first' else -1]['stamp_ns']/1e9 if opens else float('inf')
  hi=close[1]['stamp_ns']/1e9 if tag=='first' and len(close)>1 else float('inf')
  valid=[v for v in c if lo<v[0]<hi and v[1]>.58]
  vals=valid[0 if tag=='first' else -1][2:] if valid and (tag=='first' or label=='success') else [None]*4
  for k,v in zip(['x_mm','y_mm','yaw_deg','margin_mm'],vals):r[tag+'_'+k]=round(v,3) if v!=None else None
 rs.append(r)
rs.sort(key=lambda r:r['start_monotonic'] or -1)
with (out/'G15_real_sessions.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
print(len(rs),Counter(r['status'] for r in rs))
for name in ('ga3','ga3b','xy5z'):
 g=[r for r in rs if r['model']==name and r['published']]
 ok=[r for r in g if r['status']=='success'];one=[r for r in ok if r['close_commands']==1 and r['final_x_mm']!=None]
 print(name,len(g),len(ok),len(one),np.mean([[r[k] for k in ('runtime_s','final_x_mm','final_y_mm','final_margin_mm')] for r in one],axis=0))
 for r in g[-6:]:print(r['file'][-22:],r['status'],r['close_commands'],round(r['runtime_s'] or 0,2),r['final_x_mm'],r['final_y_mm'],r['final_margin_mm'])
