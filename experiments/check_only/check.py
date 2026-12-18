import sys,runpy
from pathlib import Path
sys.path.insert(1,str(Path.cwd()))
from robot.window import CameraWindow
assert '--check-start' in sys.argv and '--real' not in sys.argv
w=CameraWindow()
def examples(bad):
 w.frames=[(i*.05,dict(valid=i not in bad,session_id='a',x_m=.30,y_m=.02,yaw_rad=.2)) for i in range(40)]
 return w.ready(1.96)
assert examples(set(range(0,36,5)))
assert not examples(set(range(0,36,3)))
assert not examples({39})
assert examples(set())
w.frames[10][1]['x_m']+=.006
assert not w.ready(1.96)
assert not w.ready(3.)
print('window tests passed')
from robot.control import main; main()
