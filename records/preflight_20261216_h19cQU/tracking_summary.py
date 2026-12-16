"""Summarize planned, IK and measured positions from a ready-mode record."""
import json
import sys
from pathlib import Path
from math import pi

path=Path(sys.argv[1])
tick=2*pi/4096
ik=None
trace={}
for line in (path/'control.jsonl').read_text().splitlines():
    row=json.loads(line)
    event=row['event']
    if event=='ik_target':
        ik=dict(zip(row['names'],row['positions']))
    if event=='ready_tracking':
        trace[row['index']]=(row,ik)
    if event=='finished':
        print('Result:',row['reason'],round(row['elapsed_s'],3),'s')
if not trace:
    sys.exit("No paired samples")
print('waypoint  worst joint   planned/IK/measured (ticks)  error(rad)  elapsed(s)')
for idx,(row,ik) in list(trace.items())[-6:]:
    name=row['worst_joint']
    j=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper'].index(name)
    values=[row['planned'][j],ik.get(name) if ik else None,row['measured'][j]]
    ticks=[round(a/tick)+2048 if a is not None else None for a in values]
    print(idx,name,ticks,round(row['error_rad'],5),round(row['elapsed_s'],3))
