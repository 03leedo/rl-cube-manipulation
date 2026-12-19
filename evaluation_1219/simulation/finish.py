from render import *
def finish(name):
 rows=list(csv.DictReader(open(V/f'{name}.csv')))
 assert [int(r['seed']) for r in rows]==list(range(10))
 success=sum(int(r['success']) for r in rows)
 im=Image.new('RGB',(1280,720),navy);d=ImageDraw.Draw(im)
 txt(d,58,54,'G15    /    ADVANCED     •     '+name,23,green)
 txt(d,54,116,'시뮬레이션 평가 결과',39)
 txt(d,1220,65,f'{success*10}%',58,green,True,'rm')
 txt(d,1220,123,f'10회 중 {success}회 성공',22,white,True,'rm')
 for j,(label,x) in enumerate(zip(['회차','SEED','시작 X, Y (mm)','시작 각도','경과 시간','종료 사유'],[72,195,370,663,871,1080])):
  txt(d,x,188,label,19,muted)
 for j,r in enumerate(rows):
  y=236+j*43
  if j%2==0:d.rectangle((56,y-20,1225,y+21),fill='#1a2e44')
  for x,v in zip([72,195,370,663,871,1080],[f'{j+1:02d}',str(j),f"{float(r['x_m'])*1000:.1f},  {float(r['y_m'])*1000:+.1f}",f"{float(r['yaw_deg']):+.1f}°",f"{float(r['time_s']):.2f} s",'성공' if int(r['success']) else r['reason']]):
   txt(d,x,y,v,21,green if x==1080 else white)
 txt(d,58,680,'성공 조건     파지 및 들어 올리기  ·  목표 영역에 밑면 전체 안착  ·  집게 완전 해제 후 2초 유지',19,muted)
 im.save(V/f'{name}_end.png')
 out=writer(V/f'{name}_end.mp4')
 for j in range(160):out.stdin.write(im.tobytes())
 out.stdin.close();assert out.wait()==0
 files=[V/f'{name}_{i}.mp4' for i in list(range(10))+['end']]
 lst=V/f'{name}_list.txt';lst.write_text(''.join("file '"+p.name+"'\n" for p in files))
 outpath=Path(os.environ.get('OUT',V))/f'G15_Advanced_{name}_Seed0-9.mp4'
 sp.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','concat','-safe','0','-i',str(lst),'-c','copy','-movflags','+faststart',str(outpath)],check=True)
 count=sum(round(float(r['time_s'])*20)+1 for r in rows)+160
 print(name,count,ff.count_frames_and_secs(str(outpath)),flush=True)
 assert ff.count_frames_and_secs(str(outpath))[0]==count
if __name__=='__main__':
 for n in ('GA3B',):finish(n)
