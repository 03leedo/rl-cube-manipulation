"""Consistent comparison on matched seeds; display counters are independent of training."""
from pathlib import Path
import csv, json, math, statistics
def read(f):return [json.loads(line) for line in Path(f).read_text().splitlines()]
def initial():
    v=read('free_sac_56_mu.jsonl')
    return v[:86]+read('free_sac_56_arm.jsonl')[:24]
def rows():
    yield 'original60',initial()
    for k in ('long','lagged','anchor'):
        for s in (60,80,100,120,140,160,180):
            if k!='lagged' and s==60:continue
            key='mix60' if s==60 else k+str(s)
            p=Path('runs')/((('anchor_ext'+str(s)) if k=='anchor' and s>120 else key)+'.jsonl')
            if p.exists() and len(v:=read(p))==110:
                yield key,v
def md(xs):
    x=[i for i in xs if i is not None]
    return round(statistics.median(x),2) if x else None
def stats(v):
    return dict(n=len(v),success=sum(r['reason']=='success' for r in v),
                clean=sum(r['reason']=='success' and r['placed'] and r['stay'] and not r['again'] for r in v),
                reclose=sum(bool(r['again']) for r in v),
                approach_deg=md(r['approach'][1] for r in v),excess_deg=md(r['excess'] for r in v),
                carry_deg=md(r['carry'][1] for r in v if r['lift']>=10),carry_n=sum(r['lift']>=10 and r['carry'][1]!=None for r in v),
                wrist_span_deg=md(r['steady'][0] for r in v if r['steady']),z_span_mm=md(r['steady'][1] for r in v if r['steady']),
                post_n=sum(r['steady']!=None for r in v),release_s=md(r['release'] for r in v),
                workspace_fail=sum(r['reason']=='cube_out_of_workspace' for r in v))
def save():
    long=[]
    for name,v in rows():
        assert [r['seed'] for r in v]==[r['seed'] for r in initial()]
        for typ,s in [('stress',v[:48]),('reference',v[48:54]),('nominal',v[54:86:2]),('droop',v[55:86:2]),('adapter',v[86:])]:
            long.append(dict(model=name,scenario=typ,**stats(s)))
        x=stats(v[:48])
        print(name,*(x[k] for k in ['success','clean','reclose','approach_deg','carry_deg','wrist_span_deg','z_span_mm','release_s']), 'refs',stats(v[48:54])['success'],'no lag',stats(v[54:86])['success'],'adapter',stats(v[86:])['success'])
    with open('comparison.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=long[0]);w.writeheader();w.writerows(long)
if __name__=='__main__':save()
