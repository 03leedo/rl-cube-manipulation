import os,subprocess,signal,time,pathlib,tempfile,sys
pid=int(sys.argv[1])
p=pathlib.Path('/proc')/str(pid)
argv=p.joinpath('cmdline').read_bytes().strip(b'\0').split(b'\0')[:2]
env=dict(v.split(b'=',1) for v in p.joinpath('environ').read_bytes().strip(b'\0').split(b'\0'))
assert argv[-1].endswith(b'/week06_ee_control/arm_driver')
assert subprocess.check_output(['fuser','/dev/ttyACM0']).split()==[str(pid).encode()]
dest=pathlib.Path(__file__).parent/(sys.argv[2]+'.log')
if sys.argv[2]=='opening2':
 argv.extend([b'--ros-args',b'-p',b'g15_gripper_check:=true'])
with dest.open('xb') as f:
 os.kill(pid,signal.SIGINT)
 for _ in range(60):
  if not p.exists(): break
  time.sleep(.1)
 assert not p.exists() and subprocess.run(['fuser','/dev/ttyACM0']).returncode==1
 proc=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 print(proc.pid,dest)
 time.sleep(2)
 print(proc.poll(),dest.read_text()[-900:])
