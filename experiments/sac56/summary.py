import numpy as np,json,sys,collections
def load(file):
 return [json.loads(x) for x in open(file)]
def med(v):
 a=[x for x in v if x!=None];return round(float(np.median(a)),1) if a else '-'
def show(rs):
 print('n lift placed clear stay good again success | approach_TV carry_TV late_span | reasons')
 for k,v in sorted(group(rs).items()):
    g=[r for r in v if r['placed'] and r['stay'] and not r['again']]
    print(k,len(v),sum(r['lift']>=10 for r in v),sum(r['placed'] for r in v),sum(r['clear']and r['placed'] for r in v),sum(r['stay'] for r in v),len(g),sum(r['again']>0 for r in v),sum(r['reason']=='success' for r in v),med(r['approach'][1] for r in v),med(r['carry'][1] for r in v if r['lift']>=10),med(r['late'] for r in v if r['placed']),dict(collections.Counter(r['reason'] for r in v)))
def group(rs):
 d=collections.defaultdict(list)
 for r in rs:d[r['scale'],r['turn']].append(r)
 return d
if __name__=='__main__':
 for f in sys.argv[1:]:print(f);show(load(f))
