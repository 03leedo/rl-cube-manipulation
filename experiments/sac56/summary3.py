from summary import *
v=load('check3.jsonl')
for k in sorted(set(r['name'] for r in v)):
 a=[r for r in v if r['name']==k]
 print(k,len(a),sum(r['reason']=='success' for r in a),sum(r['stay'] and r['placed'] for r in a),sum(r['reason']=='cube_out_of_workspace' for r in a))
