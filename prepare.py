"""Rebuild both feature caches from original archive(s) and a full ZIP mirror."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from features import jobs,one,LENGTH
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',nargs='+',required=True)
    p.add_argument('--mirror',required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    local=dict(jobs(a.local,None))
    mirror=dict(jobs([a.mirror],None))
    assert all(mirror[k][2]==v[2] for k,v in local.items()),'Source CRC mismatch'
    subset={b for b in LENGTH if b not in ('3_1','3_2')}
    ids=[(b,m) for b in sorted(subset) for m in range(1,LENGTH[b]+1)]
    missing=sorted(k for k in local if k[0]=='3_2')
    assert len(missing)==1030
    Path('data').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name,keys in [('features',ids),('partial',missing)]:
            it=[(k,local.get(k,mirror[k])) for k in keys]
            df=pd.DataFrame(pool.map(one,it,chunksize=12))
            df.to_csv(f'data/{name}.csv.gz',index=False,float_format='%.10g')
            print(name,len(df))
