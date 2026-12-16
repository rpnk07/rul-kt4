"""Grouped cross-validation and export. All experiments use absolute minutes."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from itertools import combinations
import joblib
from features import LENGTH, FAULT, frequencies
OUT=Path('results')
FEATURES='data/features.csv.gz'
FAMILIES=['ts','fft','env','harm','hi','all']
def design(d):
    """Row order must be chronological within bearing. Same transform at inference."""
    d=d.reset_index(drop=True)
    by=d.bearing
    if not d.groupby('bearing').minute.diff().dropna().eq(1).all():
        raise ValueError('Need consecutive minute indices for history')
    blocks={k:d.filter(regex='^'+k+'_') for k in FAMILIES[:4]}
    # One physical scalar, relative to the very first snapshot.
    rms=np.sqrt((d.ts_h_rms**2+d.ts_v_rms**2)/2)
    hi=np.log(rms.clip(lower=1e-10)/rms.groupby(by).transform('first').clip(lower=1e-10))
    blocks['hi']=hi.to_frame('hi')
    blocks['all']=pd.concat(blocks.values(),axis=1)
    z=pd.concat([blocks['ts'],blocks['harm'],blocks['hi']],axis=1)
    lag=z.groupby(by).shift(10).fillna(z.groupby(by).transform('first'))
    delta=z.sub(lag).div(d.groupby('bearing').cumcount().clip(1,10),axis=0).add_prefix('slope_')
    avg=z.groupby(by,sort=False).rolling(10,min_periods=1).mean().droplevel(0).sort_index().add_prefix('mean_')
    blocks.update(compact=z,mean=pd.concat([z,avg],axis=1),speed=pd.concat([z,delta],axis=1),
                  history=pd.concat([z,avg,delta],axis=1),age=d[['minute']])
    blocks['context']=pd.concat([blocks['history'],d[['hz','minute']]],axis=1)
    blocks['mode']=pd.concat([blocks['history'],d[['hz']]],axis=1)
    spec=blocks['fft']
    old=spec.groupby(by).shift(10).fillna(spec.groupby(by).transform('first'))
    rate=spec.sub(old).div(d.groupby('bearing').cumcount().clip(1,10),axis=0).add_prefix('slope_')
    smooth=spec.groupby(by,sort=False).rolling(10,min_periods=1).mean().droplevel(0).sort_index().add_prefix('mean_')
    blocks['fftmean']=pd.concat([spec,smooth],axis=1)
    blocks['fftspeed']=pd.concat([spec,rate],axis=1)
    blocks['ffthist']=pd.concat([spec,smooth,rate],axis=1)
    blocks['fftcontext']=pd.concat([blocks['ffthist'],d[['hz','minute']]],axis=1)
    return blocks

def model():
    return ExtraTreesRegressor(n_estimators=48,min_samples_leaf=6,max_features='sqrt',
                               max_depth=16,random_state=42,n_jobs=2)
def weights(b):
    return len(b)/b.nunique()/b.map(b.value_counts()).to_numpy()
def fit_tree(x,y,b):
    return model().fit(x,y,sample_weight=weights(b))

def evaluate(d):
    OUT.mkdir(exist_ok=True)
    assert d.bearing.nunique()>=3
    for b,g in d.groupby('bearing'):
        assert np.array_equal(g.minute,np.arange(1,LENGTH[b]+1)),b
        assert np.array_equal(g.rul,LENGTH[b]-g.minute) and (g.fault==FAULT[b]).all()
    blocks=design(d)
    d[['bearing','fault','hz','minute','rul','crc32']].to_csv(OUT/'inventory.csv',index=False)
    pd.DataFrame([dict(hz=f,**frequencies(f)) for f in [35,37.5,40]]).to_csv(OUT/'frequencies.csv',index=False)
    allpred=[]; results=[]; choices=[]
    for b,g in d.groupby('bearing'):
        print('Test',b,flush=True)
        test=d.bearing.eq(b)
        train=~test
        fault=g.fault.iloc[0]
        specialist=train & d.fault.eq(fault)
        yt=g.rul.to_numpy()
        predictions=g[['bearing','minute','fault','rul']].copy()
        def record(key,p,mask=train):
            pred=np.maximum(np.asarray(p),0.)
            assert pred.shape==yt.shape and np.isfinite(pred).all()
            err=pred-yt
            predictions[key]=pred
            results.append(dict(bearing=b,fault=fault,method=key,n=len(g),
                train_ids=' '.join(sorted(d.bearing[mask].unique())),rmse=np.sqrt(np.mean(err**2)),
                mae=np.abs(err).mean(),bias=err.mean(),mae_last30=np.abs(err[yt<30]).mean()))
        life=d[train].groupby('bearing').minute.max().to_numpy()
        record('median',np.median(life)-g.minute.to_numpy())
        record('survival',[np.median(life[life>=m])-m if (life>=m).any() else 0 for m in g.minute])
        for k,x in blocks.items():
            reg=fit_tree(x[train],d.rul[train],d.bearing[train])
            record('U_'+k,reg.predict(x[test]))
            if specialist.any() and k in FAMILIES+['history','context','ffthist','fftcontext']:
                reg=fit_tree(x[specialist],d.rul[specialist],d.bearing[specialist])
                record('S_'+k,reg.predict(x[test]),specialist)
        for k in ['fft','all','history','context','ffthist','fftcontext']:
            x=pd.concat([blocks[k],pd.get_dummies(d.fault,dtype=float).reindex(columns=['inner','outer','cage','mixed'],fill_value=0)],axis=1)
            reg=fit_tree(x[train],d.rul[train],d.bearing[train])
            record('D_'+k,reg.predict(x[test]))
        for k in ['fft','fftcontext','all','history','context']:
            x=blocks[k]
            reg=fit_tree(x[train],np.log1p(d.rul[train]),d.bearing[train])
            record('L_'+k,np.expm1(reg.predict(x[test])))
        x=blocks['all']
        # Average absolute within-bearing Spearman correlation, training only.
        scores=[]
        for bid,t in d[train].groupby('bearing'):
            ranks=rankdata(x.loc[t.index].values,axis=0)
            ranks-=ranks.mean(axis=0)
            yr=rankdata(t.rul);yr-=yr.mean()
            scores.append(np.abs(yr@ranks)/np.maximum(1e-12,np.linalg.norm(yr)*np.linalg.norm(ranks,axis=0)))
        score=np.mean(scores,axis=0)
        cols=x.columns[np.argsort(-score,kind='stable')[:20]]
        choices.extend(dict(test=b,feature=col,score=s) for col,s in zip(cols,sorted(score,reverse=True)[:20]))
        reg=fit_tree(x.loc[train,cols],d.rul[train],d.bearing[train])
        record('U_top20',reg.predict(x.loc[test,cols]))
        for tag,z in [('all',x),('top20',x[cols])]:
            for norm,transform in [('raw','passthrough'),('z',StandardScaler()),('iqr',RobustScaler())]:
                reg=make_pipeline(transform,Ridge(alpha=100,solver='cholesky'))
                reg.fit(z[train],d.rul[train],ridge__sample_weight=weights(d.bearing[train]))
                record('R_'+tag+'_'+norm,reg.predict(z[test]))
        allpred.append(predictions)
    res=pd.DataFrame(results)
    res.to_csv(OUT/'metrics.csv',index=False)
    pred=pd.concat(allpred,ignore_index=True)
    pred.to_csv(OUT/'predictions.csv.gz',index=False,float_format='%.9g')
    pd.DataFrame(choices).to_csv(OUT/'selection.csv',index=False)
    summary=res.groupby('method').agg(n=('bearing','size'),rmse=('rmse','mean'),mae=('mae','mean'),
        median_mae=('mae','median'),mae_last30=('mae_last30','mean')).sort_values('mae')
    summary.to_csv(OUT/'summary.csv')
    print(summary.round(2))
    pairs=[]
    for k in FAMILIES+['history','context','ffthist','fftcontext']:
        a=res[res.method=='U_'+k].set_index('bearing')
        c=res[res.method=='S_'+k].set_index('bearing')
        for b in c.index:
            pairs.append(dict(bearing=b,fault=FAULT[b],features=k,rmse_u=a.at[b,'rmse'],rmse_s=c.at[b,'rmse'],
                              mae_u=a.at[b,'mae'],mae_s=c.at[b,'mae'],delta=c.at[b,'mae']-a.at[b,'mae']))
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    similarity(d,blocks)
    Path('models').mkdir(exist_ok=True)
    for k in blocks:
        reg=fit_tree(blocks[k],d.rul,d.bearing)
        joblib.dump(reg,'models/'+k+'.joblib',compress=3)
        if k in ['fft','fftcontext','all','history','context']:
            reg=fit_tree(blocks[k],np.log1p(d.rul),d.bearing)
            joblib.dump(reg,'models/log-'+k+'.joblib',compress=3)
    for f,group in d.groupby('fault'):
        reg=fit_tree(blocks['context'].loc[group.index],group.rul,group.bearing)
        joblib.dump(reg,'models/context_'+f+'.joblib',compress=3)

def similarity(d,blocks):
    """Compare curves on their common absolute RUL support, in minutes."""
    x=d[['bearing','fault','rul','ts_h_rms','ts_v_rms','harm_h_BPFO_1','harm_h_BPFI_1']].copy()
    x['hi']=blocks['hi']['hi']
    x['env']=np.linalg.norm(blocks['env'],axis=1)
    x['fft']=np.linalg.norm(blocks['fft'],axis=1)
    cols=x.columns[3:]
    corrs=[];pairs=[]
    for b,g in x.groupby('bearing'):
        for c in cols:
            corrs.append(dict(bearing=b,feature=c,rho=g.rul.corr(g[c],method='spearman')))
    for b1,b2 in combinations(sorted(x.bearing.unique()),2):
        a,b=[x[x.bearing==k].set_index('rul')[cols].sort_index().rolling(5,min_periods=1).mean() for k in (b1,b2)]
        n=min(len(a),len(b))
        for c in cols:
            pairs.append(dict(a=b1,b=b2,n=n,feature=c,same_type=FAULT[b1]==FAULT[b2],
                same_mode=b1[0]==b2[0],rho=a[c][:n].corr(b[c][:n],method='spearman')))
    pd.DataFrame(corrs).to_csv(OUT/'correlations.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'similarity.csv',index=False)
    x.to_csv(OUT/'relationships.csv',index=False)

if __name__=='__main__':
    evaluate(pd.read_csv(FEATURES).sort_values(['bearing','minute']).reset_index(drop=True))
