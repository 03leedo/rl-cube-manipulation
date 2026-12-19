from pathlib import Path
import numpy as np,os,json
w=Path(os.environ['W']);z=w/'zfit'
def read(k,s):
 if k=='xy5' and s==8200:
  a=[x for p in w.glob('xy5.*.json') for x in json.loads(p.read_text())];return {x['s']:x for x in a}
 return {x['seed']:x for x in json.loads((z/f'{k}_{s}.json').read_text())}
def report(s,keys):
 ref=read('xy5',s)
 for k in keys:
  if k!='xy5' and not (z/f'{k}_{s}.json').exists():continue
  a=read(k,s);assert ref.keys()==a.keys()
  ok=[i for i in a if a[i]['ok']]
  g=[a[i] for i in ok]
  both=[i for i in ok if ref[i]['ok'] and a[i]['nb']==ref[i]['nb']==1]
  print(k,len(g),len([x for x in g if x['nb']==1]),len(both),[round(np.median([x[m] for x in g]),2) for m in ['wa','wc','cx','cy','T']], 'paired one', np.round([np.median([a[i][m] for i in both]) for m in ['wa','wc']],2),'less',sum(a[i]['wc']<ref[i]['wc'] for i in both))
report(8200,['xy5','carry100','blend35','both65'])
