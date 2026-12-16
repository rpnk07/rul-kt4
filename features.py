"""Signal features from one or several XJTU-SY archives. No future samples used."""
from pathlib import Path
import argparse, io, re, zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
import tsfel
from scipy.signal import hilbert, butter, sosfiltfilt

LENGTH = dict(zip([f'{i}_{j}' for i in (1,2,3) for j in range(1,6)],
                  [123,161,158,122,52,491,161,533,42,339,2538,2496,371,1515,114]))
FAULT = dict(zip(LENGTH, 'outer outer outer cage mixed inner outer cage outer outer outer mixed inner inner outer'.split()))
FS, N = 25600,32768
F = np.fft.rfftfreq(N,1/FS)
WIN = np.hanning(N)
SOS = butter(4,[2000,10000],fs=FS,btype='bandpass',output='sos')
def frequencies(fr):
    r = 7.92/34.55
    return dict(FTF=fr*(1-r)/2,BSF=fr*(1-r*r)/(2*r),BPFO=4*fr*(1-r),BPFI=4*fr*(1+r))

def extract(buf,fr):
    x = pd.read_csv(io.BytesIO(buf),float_precision='high').to_numpy().T
    if x.shape != (2,N) or not np.isfinite(x).all():
        raise ValueError(f'Corrupt vibration snapshot {x.shape}')
    x = x - x.mean(axis=1,keepdims=True)
    env = np.abs(hilbert(sosfiltfilt(SOS,x,axis=1),axis=1))
    env -= env.mean(axis=1,keepdims=True)
    a,e = (np.abs(np.fft.rfft(s*WIN,axis=1))*2/WIN.sum() for s in (x,env))
    result={}
    for c,u,sp,es in zip('hv',x,a,e):
        for name,fn in [('rms',tsfel.rms),('iqr',tsfel.interq_range),('kurt',tsfel.kurtosis),
                        ('skew',tsfel.skewness),('ptp',tsfel.pk_pk_distance),
                        ('mad',tsfel.mean_abs_deviation),('zcr',tsfel.zero_cross),
                        ('diff',tsfel.mean_abs_diff)]:
            result[f'ts_{c}_{name}']=float(fn(u))
        result[f'ts_{c}_crest']=np.max(np.abs(u))/max(result[f'ts_{c}_rms'],1e-12)
        for k,b in enumerate(np.split(sp[:-1],32)):
            result[f'fft_{c}_{k:02}']=np.linalg.norm(b)
        for k,b in enumerate(np.split(es[1:1281],80)):
            result[f'env_{c}_{k:02}']=np.linalg.norm(b)
        for key,f0 in frequencies(fr).items():
            for n in (1,2,3,4):
                width=max(2,n*f0*0.02)
                result[f'harm_{c}_{key}_{n}']=es[np.abs(F-n*f0)<=width].max()
    return result

@lru_cache(None)
def archive(path):
    return zipfile.ZipFile(path)
def one(job):
    (bear,m),(p,n,crc) = job
    fr=[35,37.5,40][int(bear[0])-1]
    return dict(bearing=bear,minute=m,fault=FAULT[bear],hz=fr,rul=LENGTH[bear]-m,
                crc32=f'{crc:08x}',**extract(archive(p).read(n),fr))

def jobs(paths,only):
    entries={}
    for path in paths:
        for i in archive(path).infolist():
            q=re.search(r'Bearing(\d_\d)/(\d+)\.csv$',i.filename)
            if not q or not i.file_size: continue
            b,m=q[1],int(q[2])
            if only and b not in only: continue
            if b not in LENGTH or not 1<=m<=LENGTH[b]: raise ValueError(i.filename)
            entries.setdefault((b,m),(path,i.filename,i.CRC))
    return sorted(entries.items())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+')
    p.add_argument('--only',nargs='+')
    p.add_argument('--out',default='data/features.csv.gz')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    items=jobs(args.paths,args.only)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(one,items,chunksize=12),1):
            rows.append(row)
            if i%100==0:print(i,len(items),row['bearing'],flush=True)
    df=pd.DataFrame(rows)
    print(df.groupby('bearing').minute.agg(['min','max','count']))
    Path(args.out).parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(args.out,index=False,float_format='%.10g')

