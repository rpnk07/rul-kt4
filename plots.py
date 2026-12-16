"""Figures for the report. All predictions here are held-out predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path('results')
D=Path('figures')
D.mkdir(exist_ok=True)
navy,teal,coral,gray='#17344B','#007D76','#D45B2E','#546F7D'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#A6B6BE','axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'axes.titlecolor':navy,'axes.titleweight':'bold','text.color':navy,
                     'axes.grid':True,'grid.alpha':.22,'axes.axisbelow':True,'savefig.dpi':180})
def save(fig,name):
    fig.savefig(D/(name+'.png'),facecolor='white',bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def plot_predictions(pred,ids,method,name,cols):
    rows=int(np.ceil(len(ids)/cols))
    fig,axes=plt.subplots(rows,cols,figsize=(11,3.05*rows+.35),squeeze=False)
    for ax,b in zip(axes.flat,ids):
        g=pred[pred.bearing==b]
        ax.plot(g.minute,g[method],color=teal,lw=1.2)
        ax.plot(g.minute,g.rul,color=navy,lw=2,ls='--')
        ax.set_title('Подшипник '+b,loc='left',pad=8)
        ax.set(xlim=(1,g.minute.max()),ylim=(0,None),xlabel='Минута испытания',ylabel='RUL, мин')
    for ax in list(axes.flat)[len(ids):]:ax.axis('off')
    fig.legend(handles=[Line2D([0],[0],color=navy,lw=2,ls='--',label='Истинный RUL'),
                        Line2D([0],[0],color=teal,lw=2,label='Прогноз '+method)],ncol=2,loc='upper center',frameon=False)
    fig.tight_layout(rect=(0,0,1,1-.42/fig.get_figheight()),h_pad=2.2,w_pad=2.2)
    save(fig,name)

if __name__=='__main__':
    pred=pd.read_csv(R/'predictions.csv.gz')
    summary=pd.read_csv(R/'summary.csv').set_index('method')
    main=next(k for k in summary.index if k.startswith(('U_','L_')) and k!='U_top20')
    print(main)
    ids=sorted(pred.bearing.unique())
    plot_predictions(pred,ids,main,'rul_all',3)
    plot_predictions(pred,['1_1','2_3','3_3','3_4'],main,'rul_examples',2)
    rel=pd.read_csv(R/'relationships.csv')
    sample=['1_1','1_2','1_3','2_1','3_3','3_4']
    fig,axes=plt.subplots(2,2,figsize=(11,6.1))
    for row,(bears,typ) in enumerate([(sample[:3],'Наружное кольцо'),(sample[3:],'Внутреннее кольцо')]):
        for j,(key,label) in enumerate([('ts_h_rms','RMS по горизонтали, g'),('hi','Индекс HI')]):
            ax=axes[row,j]
            for b,color in zip(bears,[teal,coral,'#5756A8']):
                g=rel[rel.bearing==b]
                ax.scatter(g[key],g.rul,s=6,alpha=.52,lw=0,label=b,color=color)
            if j==0:ax.set_xscale('log')
            ax.set(xlabel=label,ylabel='Истинный RUL, мин')
            ax.set_title(typ,loc='left')
            ax.legend(frameon=False,markerscale=2.4,ncol=3,loc='upper right',fontsize=9)
    fig.tight_layout(w_pad=2,h_pad=2)
    save(fig,'dependence')
    fig,axes=plt.subplots(2,2,figsize=(11,6.3))
    for ax,(key,lab) in zip(axes.flat,[('harm_h_BPFO_1','Амплитуда BPFO, g'),('harm_h_BPFI_1','Амплитуда BPFI, g'),
                                       ('fft','Норма полос FFT, g'),('env','Норма спектра огибающей, g')]):
        for b,color in zip(['1_1','1_2','1_3','3_5'],[teal,coral,'#5756A8','#947A30']):
            g=rel[rel.bearing==b]
            ax.scatter(g[key],g.rul,s=8,alpha=.6,lw=0,label=b,color=color)
        ax.set(xlabel=lab,ylabel='Истинный RUL, мин',xscale='log')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,markerscale=2)
    fig.tight_layout(rect=(0,0,1,.93),w_pad=2,h_pad=2)
    save(fig,'spectral_dependence')
    a=pd.read_csv(R/'partial_3_2.csv')
    fig,ax=plt.subplots(figsize=(11,3.8))
    ax.scatter(a.minute,a['log-fftspeed'],s=6,alpha=.8,c=teal,label='FFT и скорость при наличии лага 10 мин')
    ax.scatter(a.minute,a.rul,s=3,c=navy,label='Истинный RUL')
    ax.set(xlabel='Минута испытания',ylabel='RUL, мин',ylim=(0,None),xlim=(0,2496))
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig,'partial')
    # The full set of signed, paired differences is more informative than a single mean.
    df=pd.read_csv(R/'paired.csv')
    a=df[df.features=='fft'].sort_values('delta')
    fig,ax=plt.subplots(figsize=(10.5,3.55))
    ax.bar(a.bearing,a.delta,color=[teal if v<0 else coral for v in a.delta],width=.68)
    ax.axhline(0,color=navy,lw=.9)
    ax.set(ylabel='MAE спец. − MAE общей, мин',xlabel='Тестовый подшипник')
    fig.tight_layout()
    save(fig,'specialists')
