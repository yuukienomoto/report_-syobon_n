"""Read saved counters only; validate signatures, fixed windows and prior predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import read,sha,require,split
from models import PARAMS,metrics
from pipeline_ext import inputs
from analysis_ext import pool,validate_counters
from definitions_ext import IDS,KINDS,catalog
from selection import definitions

def marker(folder,names):
 p=Path(folder);m=json.loads((p/'complete.json').read_text(encoding='utf8'))
 for name in names:require(m['files'].get(name)==sha(p/name),'保存CSVハッシュ不一致 '+str(p/name))
 return m

def checked_previous(folder,blocks,hours,receipt,kind):
 p=Path(folder);needed=['model_metrics.csv','predictions.csv','fold_audit.csv']
 if kind=='ABCD':needed.append('fold_membership.csv')
 marker(p,needed);protocol=json.loads((p/'protocol.json').read_text(encoding='utf8'))
 require(protocol['params']==PARAMS,'過去モデルの固定パラメータ不一致')
 require(sorted(protocol['inputs']['hashes'].values())==sorted(receipt['hashes'].values()),'過去モデルの入力ハッシュ不一致')
 if kind=='E':require(protocol['threshold']==.5,'モデルEの閾値不一致')
 scores=read(p/'model_metrics.csv');pred=read(p/'predictions.csv');audit=read(p/'fold_audit.csv');members=read(p/'fold_membership.csv') if kind=='ABCD' else None
 wanted=scores.model.isin(list('ABCD')) if kind=='ABCD' else scores.model.str.startswith('E_')
 scores=scores[wanted].copy();rows=[]
 require(not scores.duplicated(['width','fold','model']).any(),'過去指標重複')
 for w,(m,_,_) in blocks.items():
  for tr,va,a in split(m,hours=hours):
   aa=audit[(audit.width==w)&audit.fold.eq(a['fold'])];require(len(aa)==1,'過去fold不足')
   for key in ('train_end','validation_end'):require(pd.Timestamp(aa.iloc[0][key])==pd.Timestamp(a[key]),'過去時刻境界不一致')
   for field in ('train_n','validation_n','train_low','train_high','validation_low','validation_high'):require(aa.iloc[0][field]==a[field],'過去fold群数不一致 '+field)
   if members is not None:
    for role,idx in [('train',tr),('validation',va)]:
     z=members[(members.width==w)&members.fold.eq(a['fold'])&members.role.eq(role)].set_index('window_id')
     require(z.index.is_unique and set(z.index)==set(m.iloc[idx].window_id),'過去窓不一致')
     for r in m.iloc[idx].itertuples():require(json.loads(z.loc[r.window_id,'ids'])==r.ids and z.loc[r.window_id,'label']==r.label,'過去元対局/群不一致')
   q=scores[(scores.width==w)&scores.fold.eq(a['fold'])]
   require(len(q)==(4 if kind=='ABCD' else 6),'過去モデル数不一致')
   for r in q.to_dict('records'):
    if r['status']!='ok':rows.append(r);continue
    z=pred[(pred.width==w)&pred.fold.eq(a['fold'])&pred.model.eq(r['model'])].set_index('window_id')
    require(z.index.is_unique and set(z.index)==set(m.iloc[va].window_id),'過去予測窓不一致')
    z=z.loc[m.iloc[va].window_id];require(np.array_equal(z.label,m.iloc[va].label),'過去予測群不一致')
    require(np.isfinite(z.probability).all() and z.probability.between(0,1).all(),'過去予測確率不正')
    vals=metrics(z.label,z.probability)
    for field in ('accuracy','roc_auc','pr_auc_ap','balanced_accuracy','f1','recall_low','recall_high'):
     require(np.isclose(vals[field],r[field],equal_nan=True,rtol=1e-10,atol=1e-12),'過去指標と予測不一致 '+field)
    rows.append(dict(r,**vals))
 return pd.DataFrame(rows),pred[pred.model.isin(scores.model.unique())].copy(),protocol

def verify_windows(saved,width,meta,x,den):
 z=saved[saved.width.eq(width)]
 require(not z.duplicated(['window_id','feature']).any(),'118窓値のキー重複')
 require(set(z.window_id)==set(meta.window_id) and set(z.feature)==set(x.columns) and len(z)==len(meta)*len(x.columns),'118窓×特徴量不一致')
 linked=z.merge(meta[['window_id','label','end']],on='window_id',suffixes=('','_meta'),validate='many_to_one')
 require(linked.label.eq(linked.label_meta).all() and pd.to_datetime(linked.hour).eq(linked.end).all(),'118窓の群/時刻不一致')
 for field,expected in [('value',x),('opportunities',den)]:
  actual=z.pivot(index='window_id',columns='feature',values=field).reindex(index=meta.window_id,columns=x.columns)
  require(np.allclose(actual.to_numpy(),expected.to_numpy(),equal_nan=True,atol=1e-12,rtol=1e-12),'保存窓値と元計数不一致 '+field)

def load_fg(c):
 print('探索ID・固定キャッシュ・元100窓を確認',flush=True)
 blocks,base,hours,receipt,target,_,_,signature=inputs(c)
 full=Path(c['extensions']);fm=json.loads((full/'complete.json').read_text(encoding='utf8'))
 require(fm['mode']=='full' and fm['games']==4119 and fm['signature']==signature and fm['counters_sha256']==sha(full/'counters.csv'),'18抽出完了/署名不一致')
 raw=read(full/'counters.csv');validate_counters(raw,target.game_id)
 analysis=Path(c['extension_analysis']);marker(analysis,['all_window_values.csv','new_window_values.csv','population.csv'])
 ap=json.loads((analysis/'protocol.json').read_text(encoding='utf8'))
 require(ap['extension_signature']==signature and ap['extension_counter_sha']==fm['counters_sha256'],'18分析の出典不一致')
 require(sorted(ap['inputs']['hashes'].values())==sorted(receipt['hashes'].values()),'18分析と現入力が不一致')
 saved=read(analysis/'all_window_values.csv');require(set(saved.width)==set(blocks),'分析窓幅不一致')
 by={f:raw[raw.feature.eq(f)].set_index('game_id',drop=False) for f in IDS};newblocks={};components=[]
 for w,(m,x,d) in blocks.items():
  xx=x.copy();dd=d.copy()
  for f in IDS:
   vals=[];dens=[]
   for r in m.itertuples():
    v,n,ns,u=pool(by[f].loc[r.ids],f);vals.append(np.nan if v is None else v);dens.append(n)
    components.append(dict(width=w,window_id=r.window_id,feature=f,**{'n_'+k:v for k,v in ns.items()},unknown=u))
   xx[f]=vals;dd[f]=dens
  require(len(xx.columns)==118,'118特徴量不一致');verify_windows(saved,w,m,xx,dd);newblocks[w]=(m,xx,dd)
  print(f'{w}対局: {len(m)}窓、118項目の保存値・計数一致',flush=True)
 old_scores,old_pred,_=checked_previous(c['previous'],blocks,hours,receipt,'ABCD')
 e_scores,e_pred,ep=checked_previous(c['model_e'],blocks,hours,receipt,'E')
 # Full-period rankings are deliberately NOT read.
 od=definitions(c['catalog']);nd=pd.DataFrame(catalog()).rename(columns={'conditions':'definition','overlap_and_limit':'limitations'})
 defs=pd.concat([od,nd],ignore_index=True);require(len(defs)==118 and defs.feature.is_unique,'定義118不一致')
 kinds=defs.set_index('feature').kind.to_dict()
 evidence=dict(exploration_games=len(target),low_games=3467,high_games=652,input_receipt=receipt,extension_signature=signature,
  paths={k:str(c[k]) for k in ('extensions','extension_analysis','previous','model_e')},
  hashes={str(p):sha(p) for p in (full/'counters.csv',analysis/'all_window_values.csv',analysis/'protocol.json',Path(c['model_e'])/'protocol.json')},
  final_period_used=False,source_reparse=False,order_verified=False,full_history_confirmed=False)
 return newblocks,base,list(IDS),kinds,defs,hours,pd.concat([old_scores,e_scores],ignore_index=True),pd.concat([old_pred,e_pred],ignore_index=True),evidence,pd.DataFrame(components)
