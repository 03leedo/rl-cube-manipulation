"""Offline only. No ROS publishers. Ideal joint feedback, recorded cube, deployed SAC."""
import json, numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from robot.adapter import read_yaml,forward_matrix
from robot.runner import Trial
d=Path(__file__).parent
s=json.loads(Path('records/hold_ece3_l72/policy_check.json').read_text())
q=np.array(json.loads((d/'q10/control.jsonl').read_text().splitlines()[0])['samples']['joints']['value'])
args=SimpleNamespace(config=str(d/'preview_only.yaml'),model='policies/policy_final.zip',
                     prepare_first=True,mode='policy',real=True)
cfg=read_yaml(args.config)
cfg['real']['observation_timeout_s']=.3
events=[]
clock=100.
t=Trial(args,cfg,lambda e,**kw: events.append(dict(event=e,**kw)),lambda:clock)
def sample(q):
 t.receive('joints',lambda:q)
 t.receive('fk',lambda:forward_matrix(q[:5])[:3,3])
 t.receive('cube',lambda:dict(capture_stamp_sec=clock,seq=len(events),**s['placement']))
with patch('robot.runner.time.monotonic',side_effect=lambda:clock):
 sample(q)
 t.start()
 for i in range(500):
  if not t.preparing:break
  t.output()
  t.sent(i)
  t.feedback(dict(ok=True,stamp_ns=i))
  clock+=.05
  sample(t.path[t.index][0])
  t.step()
 assert not t.preparing
 clock+=.05
 sample(t.path[-1][0])
 t.step()
 assert t.output() is not None and events[-1]['phase']=='APPROACH'
 print([e['event'] for e in events],len(t.path),events[-1])
 (d/'handoff.json').write_text(json.dumps(dict(physical_execution=False,ideal_feedback=True,events=events),default=lambda o:o.tolist(),indent=2))
