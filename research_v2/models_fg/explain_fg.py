"""Native LightGBM TreeSHAP on held-out windows, never a selection signal."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from models import permutation

def font():
 names={f.name for f in font_manager.fontManager.ttflist}
 for n in ('Noto Sans CJK JP','Yu Gothic','Meiryo'):
  if n in names:plt.rcParams['font.family']=n;break

def calculate(booster,x,y):
 contrib=booster.predict(x,pred_contrib=True,num_threads=1)
 raw=booster.predict(x,raw_score=True,num_threads=1)
 if not np.allclose(contrib.sum(axis=1),raw,atol=1e-6):raise ValueError('SHAP加算性不一致')
 p=permutation(booster,x,y,repeats=3).set_index('feature')
 gain=booster.feature_importance(importance_type='gain')
 rows=[dict(feature=f,gain=float(gain[i]),mean_abs_shap=float(np.abs(contrib[:,i]).mean()),**p.loc[f].to_dict()) for i,f in enumerate(x)]
 return contrib,rows

def save(out,stem,x,meta,contrib,importance,names):
 folder=out/'shap';folder.mkdir(exist_ok=True);font()
 s=pd.DataFrame(contrib,columns=[*x.columns,'expected_log_odds']);s.insert(0,'window_id',meta.window_id.to_numpy());s.insert(1,'label',meta.label.to_numpy());s.to_csv(folder/(stem+'.csv'),index=False,encoding='utf-8-sig')
 v=x.copy();v.insert(0,'window_id',meta.window_id.to_numpy());v.to_csv(folder/(stem+'_values.csv'),index=False,encoding='utf-8-sig')
 ranked=sorted(importance,key=lambda r:(-r['mean_abs_shap'],r['feature']));top=[r['feature'] for r in ranked[:20]];rng=np.random.default_rng(29)
 fig,ax=plt.subplots(figsize=(12,max(5,len(top)*.35)))
 for i,f in enumerate(reversed(top)):
  j=list(x).index(f);z=x[f].to_numpy();finite=np.isfinite(z);yy=i+rng.uniform(-.22,.22,len(z));scale=np.zeros(len(z))
  if finite.any():scale[finite]=(z[finite]-z[finite].min())/(np.ptp(z[finite]) or 1.)
  ax.scatter(contrib[finite,j],yy[finite],c=scale[finite],cmap='coolwarm',vmin=0,vmax=1,s=13,alpha=.7)
  ax.scatter(contrib[~finite,j],yy[~finite],c='gray',s=13,alpha=.7)
 ax.set_yticks(range(len(top)),[f'{f}: {names.get(f,f)[:24]}' for f in reversed(top)]);ax.axvline(0,color='gray',lw=.7);ax.set_xlabel('SHAP（高段位log-odds寄与）');ax.set_title(stem+' / 青=低値、赤=高値、灰=欠損')
 fig.tight_layout();fig.savefig(folder/(stem+'_summary.png'),dpi=130);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(16,4))
 for ax,f in zip(axes,top[:3]):
  j=list(x).index(f);ax.scatter(x[f],contrib[:,j],c=meta.label.to_numpy(),cmap='coolwarm',vmin=0,vmax=1,s=16,alpha=.7);ax.set_xlabel(f'{f}: {names.get(f,f)[:24]}');ax.set_ylabel('SHAP log-odds');ax.set_title('評価側の探索的図（欠損は省略）')
 for ax in axes[len(top[:3]):]:ax.set_axis_off()
 fig.tight_layout();fig.savefig(folder/(stem+'_dependence.png'),dpi=130);plt.close(fig)
