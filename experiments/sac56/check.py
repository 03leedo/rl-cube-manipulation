from summary import *
def report(f):
 rows=load(f)
 for name,scale in sorted(set((r['name'],r['scale']) for r in rows)):
    print(name,scale,end=' ')
    for src in ['mj','proxy']:
        v=[r for r in rows if (r['name'],r['scale'],r['source'])==(name,scale,src)]
        print(src,len(v),sum(r['placed'] for r in v),sum(r['placed'] and r['stay'] and not r['again'] for r in v),sum(bool(r['again']) for r in v),med(r['release'] for r in v),med(r['late'] for r in v),end=' | ')
    print()
if __name__=='__main__':report('selection.jsonl')
