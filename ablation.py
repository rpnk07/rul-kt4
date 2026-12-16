"""Paired sensitivity checks with the same log target as the selected model."""
from experiment import *
d=pd.read_csv(FEATURES)
x=design(d)
x['known']=pd.concat([x['fft'],pd.get_dummies(d.fault,dtype=float)],axis=1)
rows=[]
pred=d[['bearing','minute','rul']].copy()
for b,g in d.groupby('bearing'):
    test=d.bearing==b
    for name in ['fft','fftmean','fftspeed','ffthist','known','special']:
        mask=~test
        if name=='special':
            mask=mask & (d.fault==g.fault.iloc[0])
            if not mask.any():continue
        z=x['fft' if name=='special' else name]
        reg=fit_tree(z[mask],np.log1p(d.rul[mask]),d.bearing[mask])
        y=np.expm1(reg.predict(z[test]))
        pred.loc[test,name]=y
        e=y-g.rul.to_numpy()
        rows.append(dict(bearing=b,fault=g.fault.iloc[0],method=name,train_ids=' '.join(sorted(d.bearing[mask].unique())),
                         rmse=np.sqrt(np.mean(e**2)),mae=np.abs(e).mean(),mae_last30=np.abs(e[-30:]).mean()))
base=pd.read_csv(OUT/'predictions.csv.gz')
np.testing.assert_allclose(pred.fft,base.L_fft,rtol=1e-6)
pred.to_csv(OUT/'log_predictions.csv.gz',index=False)
t=pd.DataFrame(rows)
t.to_csv(OUT/'log_metrics.csv',index=False)
print(t.groupby('method')[['rmse','mae','mae_last30']].mean())
print(t[t.bearing!='1_5'].groupby('method')[['rmse','mae','mae_last30']].mean())
print(t.pivot(index='bearing',columns='method',values='mae').round(2).to_string())
print(t[t.bearing!='1_5'].groupby(['fault','method']).mae.mean().unstack())
for f,group in d.groupby('fault'):
    if group.bearing.nunique()<2: continue
    reg=fit_tree(x['fft'].loc[group.index],np.log1p(group.rul),group.bearing)
    joblib.dump(reg,'models/log-fft_'+f+'.joblib',compress=3)

# Add the same comparisons for FFT slopes, and merge all nonduplicate runs.
for b,g in d.groupby('bearing'):
    test=d.bearing==b
    for name in ['speed_known','speed_special']:
        mask=~test
        z=x['fftspeed']
        if name=='speed_special':
            mask=mask & (d.fault==g.fault.iloc[0])
            if not mask.any():continue
        else:
            z=pd.concat([z,pd.get_dummies(d.fault,dtype=float)],axis=1)
        reg=fit_tree(z[mask],np.log1p(d.rul[mask]),d.bearing[mask])
        y=np.expm1(reg.predict(z[test]))
        pred.loc[test,name]=y
        e=y-g.rul.to_numpy()
        rows.append(dict(bearing=b,fault=g.fault.iloc[0],method=name,train_ids=' '.join(sorted(d.bearing[mask].unique())),
                         rmse=np.sqrt(np.mean(e**2)),mae=np.abs(e).mean(),mae_last30=np.abs(e[-30:]).mean()))
t=pd.DataFrame(rows)
t.to_csv(OUT/'log_metrics.csv',index=False)
pred.to_csv(OUT/'log_predictions.csv.gz',index=False)
methods={'fftmean':'L_fftmean','fftspeed':'L_fftspeed','ffthist':'L_ffthist','known':'LD_fft',
         'special':'LS_fft','speed_known':'LD_fftspeed','speed_special':'LS_fftspeed'}
m=pd.read_csv(OUT/'metrics.csv')
m=m[~m.method.isin(methods.values())]
for key,method in methods.items():
    base[method]=pred[key]
    scores=t[t.method==key].copy()
    scores['method']=method
    scores['n']=scores.bearing.map(LENGTH)
    scores['bias']=scores.bearing.map((pred[key]-pred.rul).groupby(pred.bearing).mean())
    m=pd.concat([m,scores],ignore_index=True)
m.to_csv(OUT/'metrics.csv',index=False)
base.to_csv(OUT/'predictions.csv.gz',index=False,float_format='%.9g')
m.groupby('method').agg(n=('bearing','size'),rmse=('rmse','mean'),mae=('mae','mean'),
    median_mae=('mae','median'),mae_last30=('mae_last30','mean')).sort_values('mae').to_csv(OUT/'summary.csv')
for k in ['fftmean','fftspeed','ffthist']:
    reg=fit_tree(x[k],np.log1p(d.rul),d.bearing)
    joblib.dump(reg,'models/log-'+k+'.joblib',compress=3)
for f,group in d.groupby('fault'):
    if group.bearing.nunique()<2: continue
    reg=fit_tree(x['fftspeed'].loc[group.index],np.log1p(group.rul),group.bearing)
    joblib.dump(reg,'models/log-fftspeed_'+f+'.joblib',compress=3)
print(t[t.bearing!='1_5'].groupby('method')[['rmse','mae','mae_last30']].mean())
print(t[t.bearing!='1_5'].groupby(['fault','method']).mae.mean().unstack().to_string())
print(m[m.method=='L_fftspeed'].round(2).to_string())

