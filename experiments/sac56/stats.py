import json, numpy as np
R=list(map(json.loads,open("run.jsonl")))
print([r for r in R if "error" in r][:3])
def show(rs):
 g=[r for r in rs if 'error' not in r]
 print(len(g),sum(r['placed'] for r in g),sum(r['placed'] and r['clear'] for r in g),sum(r['again']>0 for r in g),sum(r['fb']>0 for r in g),end=' ')
 for p in ['approach','carry','after']:
    x=[r[p][:2] for r in g if r[p][0]!=None and (p=='approach' or r['placed'])]
    print(np.round(np.median(x,0),1) if x else '-',end=' ')
 print()
for i in range(0,60,12):
 r=R[i]; print(r.get('scale'),r.get('turn'));show(R[i:i+12])
 for j in range(i,i+12,4):show(R[j:j+4])
for r in R[60:]:
 print(r.get('scale'),r.get('lag'),r.get('mode'),r.get('changes'),r.get('release'),r.get('placed'),r.get('clear'),r.get('reason'),r.get('inside'),r.get('after'))
for r in R[:12]:
 print(r.get('lag'),r.get('gain'),r.get('sag'),r.get('changes'),r.get('release'),r.get('placed'),r.get('clear'),r.get('approach'),r.get('carry'),r.get('after'))

