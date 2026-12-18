"""Preflight only. No substitution of missing coordinates, no command publishers."""
import json
import numpy as np
from robot.adapter import cube_packet

class CameraWindow:
    def __init__(self):
        self.frames = []

    def ready(self, now):
        self.frames = [f for f in self.frames if now-f[0]<=2.0]
        packets = [p for _,p in self.frames]
        good = [p for p in packets if p['valid']]
        if len(packets)<30 or len(good)*4 < 3*len(packets) or not all(p['valid'] for p in packets[-3:]):
            return False
        if self.frames[-1][0]-self.frames[0][0]<1.8 or len({p['session_id'] for p in packets})!=1:
            return False
        xy=np.array([[p['x_m'],p['y_m']] for p in good])
        return (np.linalg.norm(np.ptp(xy,axis=0))<=.004 and np.std([p['yaw_rad'] for p in good])<=.1
                and max(abs(p['yaw_rad']) for p in good)<.61
                and np.all((xy[:,0]>.27)&(xy[:,0]<.33)&(abs(xy[:,1])<.06)))

    def attach(self,trial,clock):
        def receive(data):
            def read():
                p=cube_packet(data,trial.frame_seq,trial.frame_capture,trial.cube_session,
                              trial.retired_cube_sessions,allow_occlusion=True)
                if not p['valid'] and p.get('reason')!='unreliable_face':
                    raise ValueError('missing cube')
                if trial.capture_age(p)>trial.timeout or not p.get('session_id'):
                    raise ValueError('stale or unidentified camera')
                self.frames.append((clock(),p))
                return p
            trial.receive('cube',read)
        trial.receive_cube=receive
