import ast,json,math,csv,zipfile
from pathlib import Path
r=Path(__file__).parent
p=r.parent
md=p/'g15_motion_20261212.md'
data=md.with_suffix('.csv')
s=json.loads((r/'pregrasp_summary.json').read_text())[0]
rows=[]
for name,j in [('bench','gripper'),('wrist','wrist_roll'),('opening','gripper'),('opening2','gripper'),('roll10','wrist_roll')]:
 lines=(r/(name+'.log')).read_text().splitlines()
 a,b=[ast.literal_eval(l[l.index('{'):]) for l in lines if 'STS (mode' in l or 'check torque off:' in l]
 assert all(v[1]==0 for v in b.values())
 outcome=next(l.split('aborted: ')[1].split()[0] for l in lines if 'aborted: ' in l) if any('aborted:' in l for l in lines) else 'reached'
 start=a[j][3];end=b[j][3]
 rows.append([name,j,start,b[j][2],end,round((end-start)*360/4096,3),outcome])
with data.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('log joint start_tick last_goal_tick torque_off_tick delta_deg result'.split());w.writerows(rows)
md.write_text('''# G15 실물 추가 측정 · 2026-12-12

손목 단독 시험 2회는 목표 허용 범위에 도달했다. 빈 집게 개방 3회는 중단됐다. 모든 시험 종료 후 6축 토크 해제를 확인했다. 팔 전체 준비 자세 이동과 큐브 파지는 미실시 상태다.

| 로그 | 축 | 시작 틱 | 마지막 명령 틱 | 해제 후 틱 | 변화량(°) | 결과 |
|---|---|---:|---:|---:|---:|---|
'''+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)+'''
1회전은 4096틱이다. bench는 추종 오차, opening과 opening2는 시간 초과로 종료됐다. opening2는 4.002초에 목표보다 8틱 부족했다. 마지막 명령은 중간 목표일 수 있다.

## 손목 회전 후의 정지 자세

| 관절 | 실측 rad | 준비 후보 rad |
|---|---:|---:|
| shoulder_pan | 0.018408 | −0.050621 |
| shoulder_lift | −1.612214 | −1.072253 |
| elbow_flex | 1.601476 | 0.852893 |
| wrist_flex | 0.682621 | 1.219515 |
| wrist_roll | 1.389787 | 1.507903 |
| gripper | 0.618194 | 0.630466 |

손목 FK는 base_link 기준 (213.90, −11.14, 46.21) mm이다. J1~J4의 저장 목표는 모두 0틱이고 실측은 2060, 997, 3092, 2493틱이다. 드라이버의 초기 유지 검사를 통과하지 못한다. 집게 열림 목표 0.63 rad와의 차이도 허용값 0.01 rad를 넘는다.

## 집기 직전 카메라 관측

Jetson에서 10초 동안 171건 모두 유효했다. 평균 XY는 (328.52, −2.35) mm, 표준편차는 (0.341, 0.324) mm이다. 평균 방향은 −7.60°, 방향 흔들림은 1.95°이다. 기준 위치를 별도로 측정하지 않아 절대 위치 오차는 알 수 없다. 같은 장치에서 촬영부터 수신까지 평균 56.95 ms, p95 84.05 ms, 최대 104.47 ms였다. 시계 순서 오류는 0건이다. WSL 수신 지연은 별도 측정이 필요하다.

## 계산 결과와 한계

준비 자세 미리보기는 집게를 실측 0.618194 rad로 유지한다고 가정해 151개 지점을 계산했다. 실제 이동 시간과 성공 여부는 미확인이다. 평균 큐브 위치와 모델의 파지 중심 후보를 사용한 기하 계산에서 접근, 하강, 닫기까지 20개 목표의 역기구학 해를 얻었다. 닫기 단계의 손목 FK는 약 (332.0, −18.9, 9.7) mm이다. 이는 손목 원점 높이이며 집게 끝의 바닥 여유를 의미하지 않는다. SAC 추론, 충돌, 물체 접촉과 파지력은 검증하지 않았다.

원본은 records/hold_ece3_l72 폴더의 개별 로그, pregrasp.jsonl, pregrasp_summary.json, geometry.json과 records/ready_rv7hcG/q10/control.jsonl에 있다.
''')
print(md,data,rows)
