from types import SimpleNamespace
from week06_ee_control.hardware_interface import FeetechBus,load_joint_config
import scservo_sdk as sdk,subprocess,math
cfg=load_joint_config("ros2_ws/src/week06_ee_control/config/joints.yaml")
cfg.device="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79082484-if00"
if subprocess.run(['fuser',cfg.device]).returncode!=1: raise RuntimeError('port busy')
port=sdk.PortHandler(cfg.device)
if not port.openPort():raise RuntimeError('port unavailable')
try:
 if not port.setBaudRate(cfg.baudrate):raise RuntimeError('baud')
 bus=object.__new__(FeetechBus);bus.config=cfg;bus._controller=SimpleNamespace(packet_handler=sdk.sms_sts(port))
 readings=[bus.inspect_hold() for _ in range(8)]
 for name in cfg.joint_names:
  motor=cfg.servo_id[name]; h=bus._controller.packet_handler; print(name,"servo limits ticks", [bus._read(h.read2ByteTxRx,motor,addr) for addr in [sdk.SMS_STS_MIN_ANGLE_LIMIT_L,sdk.SMS_STS_MAX_ANGLE_LIMIT_L]])
  print(name, {a:bus._read(h.read1ByteTxRx,motor,a) for a in (21,22,23,26,27,40,62,63)}, "goal", readings[0][name][2])
  ticks=[s[name][3] for s in readings]; angle=bus.tick_to_rad(name,ticks[-1]); low,high=cfg.limit_rad[name]
  print(name, min(ticks),max(ticks),round(angle,5),round(math.degrees(angle),2),'deg','OK' if low<=angle<=high else 'OUT OF RANGE', 'torque',set(s[name][1] for s in readings))
finally:port.closePort()
