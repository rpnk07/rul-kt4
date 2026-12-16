"""External stress test. No imputed snapshots or rolling windows for Bearing3_2."""
from experiment import *
from predict import predict
part=pd.read_csv('data/partial.csv.gz')
assert part.bearing.eq('3_2').all() and part.minute.is_unique
assert (part.rul==2496-part.minute).all()
assert '3_2' not in pd.read_csv(FEATURES).bearing.unique()
out=part[['bearing','minute','rul','crc32']].copy()
rows=[]
for k in ['fft','log-fft','ts','env','harm','all','log-all']:
    reg=joblib.load('models/'+k+'.joblib')
    x=part.copy()
    # Only 'all' needs a reference. Use the first available record at minute 3.
    if 'all' in k:
        v=np.hypot(part.ts_h_rms,part.ts_v_rms)
        x['hi']=np.log(v/v.iloc[0])
    pred=reg.predict(x[reg.feature_names_in_])
    if k.startswith('log-'): pred=np.expm1(pred)
    out[k]=pred
    err=pred-part.rul
    rows.append(dict(model=k,n=len(err),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),bias=err.mean()))
z=part.set_index('minute').filter(regex='^fft_')
times=z.index[(z.index>10)&(z.index-10).isin(z.index)]
rate=(z.loc[times]-z.loc[times-10].to_numpy()).div(10).add_prefix('slope_')
reg=joblib.load('models/log-fftspeed.joblib')
v=np.expm1(reg.predict(pd.concat([z.loc[times],rate],axis=1)))
out['log-fftspeed']=out.minute.map(pd.Series(v,index=times))
for key in ['log-fft','log-fftspeed']:
    err=(out[key]-out.rul)[out.minute.isin(times)]
    rows.append(dict(model=key+'-paired',n=len(err),mae=err.abs().mean(),
                     rmse=np.sqrt((err**2).mean()),bias=err.mean()))
out.to_csv(OUT/'partial_3_2.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'partial_scores.csv',index=False)
print(pd.DataFrame(rows))
