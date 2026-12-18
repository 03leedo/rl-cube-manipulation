from summary import *
from pathlib import Path
def stats(rows):
 good=[r for r in rows if r['placed'] and r['stay'] and not r['again'] and r['reason']=='success']
 steady=[r['steady'] for r in rows if r['steady']]
 print('n',len(rows),'succ',sum(r['reason']=='success' for r in rows),'good',len(good),'place',sum(r['placed'] for r in rows),'stay',sum(r['stay'] for r in rows),'rec',sum(bool(r['again']) for r in rows),'TV',med(r['approach'][1] for r in rows),med(r['carry'][1] for r in rows if r['lift']>=10),'backtrack',med(r['excess'] for r in rows),'steady',len(steady),med(u[0] for u in steady),med(u[1] for u in steady),'time',med(r['release'] for r in rows),'sag',med(r['sag'] for r in rows),collections.Counter(r['reason'] for r in rows))
if __name__=='__main__':
 for model in ['free_sac_56_smooth_sim','free_sac_56']:
    for key in ['mu','arm']:
        f=model+'_'+key+'.jsonl'
        if not Path(f).exists(): continue
        rs=load(f)
        print(f)
        stats(rs[:48])
        for r in rs[48:54]:print('ref',r['seed'],r['reason'],r['placed'],r['stay'],r['again'],r['changes'],r['steady'],r['approach'],r['carry'])
        for sub in ([0,16] if key=='mu' else ['blind','glitch','shift','bias','clear','reveal']):
            print(sub,end=' ');stats([r for r in rs[54:] if r.get('kp',r.get('mode'))==sub])
