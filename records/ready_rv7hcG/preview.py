from pathlib import Path
from types import SimpleNamespace
import sys,rclpy
from rclpy.node import Node
from robot.runner import run
d=Path(__file__).parent
path=sys.argv[1]
orig=Node.create_subscription
def subscribe(self,t,name,cb,q,*args,**kw):
    return orig(self,t,name,cb,10 if name in ('/joint_states','/ee_pose') else q,*args,**kw)
Node.create_subscription=subscribe
sys.argv=['preview','--ros-args','-r','/g15/ready/start:=/g15/preview/start','-r','/g15/stop:=/g15/preview/stop','-r','__node:=g15_ready_preview']
run(SimpleNamespace(config=str(d/'preview_only.yaml'),mode='ready',real=False,record=str(path),model=None))
