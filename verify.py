"""Run from the root of the repository after experiment.py."""
import numpy as np
import pandas as pd
from experiment import design,FEATURES,OUT
from features import FAULT,LENGTH
from predict import predict
d=pd.read_csv(FEATURES)
oof=pd.read_csv(OUT/'predictions.csv.gz')
scores=pd.read_csv(OUT/'metrics.csv')
assert not d.duplicated(['bearing','minute']).any()
assert np.isfinite(d.select_dtypes('number')).all().all()
assert d[['bearing','minute','rul']].equals(oof[['bearing','minute','rul']])
for b,x in d.groupby('bearing'):
    assert np.array_equal(x.minute,np.arange(1,LENGTH[b]+1))
    assert np.array_equal(x.rul,LENGTH[b]-x.minute)
    z=design(x); a=design(x.iloc[:31])
    for key in z:
        np.testing.assert_allclose(z[key].iloc[:31],a[key])
        assert not set(['rul','fault','bearing','crc32'])&set(z[key])
    assert np.isclose(predict(x.iloc[:31])[-1],predict(x)[30])
for row in scores.itertuples():
    train=set(row.train_ids.split())
    assert row.bearing not in train
    expect=set(d.bearing.unique())-{row.bearing}
    if row.method.startswith(('S_','LS_')):
        expect={k for k in expect if FAULT[k]==row.fault}
    assert train==expect
    x=oof[oof.bearing==row.bearing]
    e=x[row.method]-x.rul
    assert e.notna().all() and (x[row.method]>=0).all()
    np.testing.assert_allclose([row.rmse,row.mae,row.mae_last30],
          [np.sqrt((e**2).mean()),e.abs().mean(),e[x.rul<30].abs().mean()],rtol=1e-6)
print(f'OK: {len(d)} snapshots, {len(scores)} fold metrics, chronology and prefix invariance.')
