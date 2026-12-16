"""One estimate per minute. Include the whole prefix beginning at minute 1."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from experiment import design
from features import extract

def predict(frame, name='log-fftspeed'):
    if frame.bearing.nunique()!=1 or frame.minute.iloc[0]!=1:
        raise ValueError('Pass one bearing, starting at minute 1')
    model=joblib.load(Path(__file__).parent/'models'/f'{name}.joblib')
    x=design(frame)[name.split('_')[0].removeprefix('log-')]
    p=model.predict(x)
    return np.expm1(p) if name.startswith('log-') else p

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='log-fftspeed')
    parser.add_argument('--folder',type=Path,help='CSV files 1.csv, 2.csv, ...')
    parser.add_argument('--hz',type=float,choices=[35,37.5,40])
    parser.add_argument('--demo',help='Bearing ID from the cached training data')
    parser.add_argument('--until',type=int,help='Last minute to use')
    args=parser.parse_args()
    if args.demo:
        df=pd.read_csv('data/features.csv.gz')
        df=df[df.bearing.eq(args.demo)].drop(columns=['fault','rul','crc32'])
        if args.until is not None: df=df[df.minute<=args.until]
    elif args.folder and args.hz:
        files=sorted(args.folder.glob('[0-9]*.csv'),key=lambda f:int(f.stem))
        df=pd.DataFrame([dict(bearing='new',minute=int(f.stem),hz=args.hz,**extract(f.read_bytes(),args.hz))
                         for f in files if args.until is None or int(f.stem)<=args.until])
    else: parser.error('Supply --folder and --hz, or --demo')
    if not len(df): parser.error('No rows')
    print(f'minute={df.minute.iloc[-1]}  RUL={predict(df,args.model)[-1]:.2f} min')
