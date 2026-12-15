"""Read-only timing diagnostic. Receive [PC receipt time, cube packet] over ROS."""
import json
import math
import time
from pathlib import Path
import numpy as np

def summarize(rows):
    if len(rows)<2:
        raise ValueError('need at least two matched packets')
    t=np.array(rows,dtype=float)
    capt,proc,pc,back,seq,valid=t.T
    # Each PC receive lies in [proc,back] in Jetson time. Offset = PC - Jetson.
    lo=max(pc-back)
    hi=min(pc-proc)
    good=valid==1
    if good.sum()<2:
        raise ValueError('not enough valid observations')
    c,b=capt[good],back[good]
    def stats(v):
        return dict(zip(['mean','p95','max'],[round(1000*float(x),3) for x in (v.mean(),np.percentile(v,95),v.max())]))
    return dict(matched=len(rows),valid=int(good.sum()),seq_gaps=int((np.diff(seq)!=1).sum()),
                raw_clock_errors=int((pc<proc).sum()),constant_offset_possible=bool(lo<=hi),
                pc_minus_jetson_ms=[round(lo*1000,3),round(hi*1000,3)] if lo<=hi else None,
                capture_to_pc_upper_ms=stats(b-c),
                age_before_next_valid_upper_ms=stats(b[1:]-c[:-1]))

def main():
    import rclpy
    from std_msgs.msg import String
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node=rclpy.create_node('g15_clock_check')
    rows=[]; seen={}; pending={}; start=time.monotonic()
    def ingest(msg,echo):
        now=time.time()
        try:
            if echo:
                pc,p=json.loads(msg.data)
                if not isinstance(pc,(float,int)) or not math.isfinite(pc):return
            else:p=json.loads(msg.data)
            key=p['session_id'],int(p['seq'])
            if echo:pending[key]=(pc,now)
            else:seen[key]=p
            if key not in seen or key not in pending:return
            pc,back=pending.pop(key)
            p=seen.pop(key)
            c,d=float(p['capture_stamp_sec']),float(p['processed_stamp_sec'])
            if 0<c<=d<=back and back-c<10:
                rows.append([c,d,pc,back,key[1],int(p['valid'])])
        except (ValueError,TypeError,KeyError):return
    node.create_subscription(String,'/g15/cube_observation',lambda m:ingest(m,False),qos_profile_sensor_data)
    node.create_subscription(String,'/g15/latency_return',lambda m:ingest(m,True),qos_profile_sensor_data)
    print('READY',flush=True)
    try:
        while time.monotonic()-start<360:
            rclpy.spin_once(node,timeout_sec=.25)
            if rows and (rows[-1][3]-rows[0][3]>=30 or time.time()-rows[-1][3]>4):break
        if len(rows)<2:
            print('No matching PC observations');return
        result=summarize(rows)
        print(json.dumps(result,indent=2),flush=True)
        path=Path('records')/('clock_check_'+str(time.time_ns())+'.json')
        with path.open('x') as f:json.dump(dict(summary=result,columns=['capture','processed','pc_receive','jetson_return','seq','valid'],rows=rows),f)
        print(path)
    finally:
        node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
