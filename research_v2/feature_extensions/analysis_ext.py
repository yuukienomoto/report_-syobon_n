"""Reuse frozen windows, pool event moments, and compare 118 descriptive features."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pipeline_ext import inputs
from data import read,require,sha
from extract_ext import value,new_counter
from definitions_ext import IDS,DIFF,KINDS,catalog
from selection import rank_features,definitions
from mahjong_research.inputs import new_run,write_json,write_csv

def pool(rows,f):
 c=new_counter(f)
 for part,g in rows.groupby('component'):
  if part not in c['components']:raise ValueError('unexpected component')
  c['components'][part]={k:float(g[k].sum()) for k in ('sum','sum_sq','n','other')}
 c['unknown']=int(rows.drop_duplicates('game_id').unknown.sum())
 # Strict unknown across either condition; never silently use partial sums.
 v=value(f,c);ns={k:q['n'] for k,q in c['components'].items()}
 return v,min(ns.values()) if not c['unknown'] else np.nan,ns,c['unknown']

def validate_counters(c,ids):
 require(set(c.game_id)==set(ids),'追加計数の対象対局集合不一致')
 require(not c.duplicated(['game_id','feature','component']).any(),'追加計数重複')
 require(set(c.feature)==set((*IDS,'M01')),'18項目/M01不一致')
 for f in (*IDS,'M01'):
  z=c[c.feature.eq(f)];parts={'a','b'} if f in DIFF else {'main'}
  require(set(z.component)==parts and len(z)==len(ids)*len(parts),'条件別計数不足 '+f)
  require(z[['sum','sum_sq','n','other','unknown','excluded','censored','no_opportunity']].notna().all().all(),'計数欠損')
  require((z[['sum','sum_sq','n','other','unknown','excluded','censored']].to_numpy()>=0).all(),'負の計数')
  require(np.isfinite(z[['sum','sum_sq','n']]).all().all(),'非有限計数')
  require(np.allclose(z.n,np.round(z.n)),'機会数が整数でない')
  require((z['sum_sq']*z.n+1e-8>=z['sum']**2).all(),'二乗和の整合性不一致')
  if KINDS.get(f,'ratio') in ('ratio','difference'):require((z['sum']<=z.n+1e-10).all(),'割合分子>分母')
  p=z.pivot(index='game_id',columns='component',values=['sum','sum_sq','n','unknown','value'])
  if f in DIFF:
   expected=p['sum']['a']/p['n']['a'].where(p['n']['a']>0)-p['sum']['b']/p['n']['b'].where(p['n']['b']>0)
  else:
   mean=p['sum']['main']/p['n']['main'].where(p['n']['main']>0)
   expected=np.sqrt((p['sum_sq']['main']/p['n']['main'].where(p['n']['main']>0)-mean**2).clip(lower=0)) if f=='N04' else mean
  expected=expected.where(p['unknown'].eq(0).all(axis=1))
  for part in parts:require(np.allclose(p['value'][part],expected,equal_nan=True,atol=1e-12,rtol=1e-12),'対局値と合算計数不一致 '+f)

def analyze(c,folder):
 blocks,old_features,hours,receipt,target,old,_,sig=inputs(c);folder=Path(folder)
 marker=json.loads((folder/'complete.json').read_text(encoding='utf8'));require(marker['mode']=='full' and marker['games']==4119 and marker['signature']==sig and marker['counters_sha256']==sha(folder/'counters.csv'),'追加全件完了/署名不一致')
 raw=read(folder/'counters.csv');validate_counters(raw,target.game_id)
 out=new_run(Path(c['output'])/'analysis');old_defs=definitions(c['catalog']);new_defs=pd.DataFrame(catalog());write_csv(out/'new_definitions.csv',new_defs)
 write_csv(out/'existing_definitions.csv',old_defs)
 kinds=old_defs.set_index('feature').kind.to_dict();kinds.update(KINDS)
 names=old_defs.set_index('feature').japanese_name.to_dict();names.update(new_defs.set_index('feature').japanese_name)
 write_csv(out/'overlap_review.csv',new_defs[['feature','related_existing','overlap_and_limit']])
 ranks=[];hist=[];values=[];periods=[];cor=[];population=[];all_values=[]
 by={f:raw[raw.feature.eq(f)].set_index('game_id',drop=False) for f in IDS}
 for width,(meta,x,den) in blocks.items():
  x=x.copy();den=den.copy();print(f'{width}対局: 既存窓{len(meta)}、新規18項目を合算',flush=True)
  for f in IDS:
   vv=[];dd=[]
   for r in meta.itertuples():
    z=by[f].loc[r.ids];v,n,ns,unknown=pool(z,f);vv.append(np.nan if v is None else v);dd.append(n)
    values.append(dict(width=width,window_id=r.window_id,label=r.label,hour=str(r.end),feature=f,value=v,opportunities=n,component_a=ns.get('a'),component_b=ns.get('b'),unknown=unknown,status='unknown' if unknown else 'zero' if v is None else 'ok'))
   x[f]=vv;den[f]=dd
  table,h=rank_features(x,den,meta.label,kinds)
  for f in x:
   for i,r in enumerate(meta.itertuples()):all_values.append(dict(width=width,window_id=r.window_id,label=r.label,hour=str(r.end),feature=f,value=x.iloc[i][f],opportunities=den.iloc[i][f]))
  for f in x:
   good=x[f].notna();y=meta.loc[good,'label'];auc=roc_auc_score(y,x.loc[good,f]) if y.nunique()==2 else np.nan
   idx=table.feature.eq(f);table.loc[idx,'auc_high_value']=auc;table.loc[idx,'auc_reversed']=1-auc;table.loc[idx,'mean_direction']=np.sign(table.loc[idx,'mean_difference']);table.loc[idx,'new_feature']=f in IDS
   for label in (0,1):
    z=den.loc[meta.label.eq(label),f];idx2=table.feature.eq(f);prefix='low_' if label==0 else 'high_'
    for suffix,val in [('opportunities_q25',z.quantile(.25)),('opportunities_q75',z.quantile(.75)),('opportunities_min',z.min()),('opportunities_max',z.max())]:table.loc[idx2,prefix+suffix]=val
  ranks.append(table.assign(width=width));hist.append(h.assign(width=width))
  population.append(dict(width=width,low_windows=int(meta.label.eq(0).sum()),high_windows=int(meta.label.eq(1).sum()),source_games=len(set(sum(meta.ids.tolist(),[])))))
  # Common time thirds; do not split each rank group into unrelated calendar periods.
  chunks=np.array_split(np.array(hours,dtype=object),3)
  for i,chunk in enumerate(chunks):
   use=meta.start.ge(pd.Timestamp(chunk[0]))&meta.end.le(pd.Timestamp(chunk[-1]))
   if not use.any():continue
   t,_=rank_features(x.loc[use],den.loc[use],meta.loc[use,'label'],kinds)
   periods.append(t.assign(width=width,period=i+1,start=str(chunk[0]),end=str(chunk[-1]),boundary_windows_excluded=int((meta.start.le(chunk[-1])&meta.end.ge(chunk[0])&~use).sum())))
  for label in (0,1):
   z=x.loc[meta.label.eq(label)];r=z.corr(method='spearman');valid=z.notna().astype(int);n=valid.T@valid
   for f in IDS:
    for g in x:
     if f!=g:cor.append(dict(width=width,label=label,feature=f,other_feature=g,n=int(n.loc[f,g]),spearman=r.loc[f,g]))
  from plots_ext import distributions
  distributions(out,width,meta,x,names)
  print(f'{width}対局: 順位・分布・時期別・相関完了',flush=True)
 for name,frame in [('rankings_all.csv',pd.concat(ranks,ignore_index=True)),('histogram_bins.csv',pd.concat(hist,ignore_index=True)),('all_window_values.csv',pd.DataFrame(all_values)),('new_window_values.csv',pd.DataFrame(values)),('temporal_stability.csv',pd.concat(periods,ignore_index=True)),('correlations.csv',pd.DataFrame(cor)),('population.csv',pd.DataFrame(population))]:write_csv(out/name,frame)
 all_rank=pd.concat(ranks,ignore_index=True);write_csv(out/'rankings_eligible.csv',all_rank[all_rank.selection_rank.notna()])
 temporal=pd.concat(periods,ignore_index=True);stability=[]
 for (w,f),g in temporal.groupby(['width','feature']):
  q=g.mean_difference.dropna()
  stability.append(dict(width=w,feature=f,comparable_periods=len(q),positive_periods=int(q.gt(0).sum()),negative_periods=int(q.lt(0).sum()),difference_min=q.min(),difference_max=q.max(),direction_agrees=bool((q>0).all() or (q<0).all()) if len(q)>=2 else None))
 write_csv(out/'temporal_summary.csv',pd.DataFrame(stability))
 from plots_ext import temporal_plot
 temporal_plot(out,temporal,names)
 # M01 missingness source audit, exploration only; failures are not zero opportunities.
 m=raw[raw.feature.eq('M01')].merge(target[['game_id','target_label']],on='game_id',validate='many_to_one')
 m['no_opportunity_only']=m.n.eq(0)&m.unknown.eq(0);m['has_unknown']=m.unknown.gt(0);m['has_censoring']=m.censored.gt(0)
 write_csv(out/'M01_missingness_by_game.csv',m)
 write_csv(out/'M01_missingness_summary.csv',m.groupby('target_label').agg(games=('game_id','size'),zero_opportunity_games=('no_opportunity_only','sum'),unknown_games=('has_unknown','sum'),censored_games=('has_censoring','sum'),opportunities=('n','sum')).reset_index())
 write_json(out/'protocol.json',dict(inputs=receipt,extension_signature=sig,extension_counter_sha=marker['counters_sha256'],final_period_used=False,order_verified=False,full_history_confirmed=False,opportunities_for_difference='min(n_a,n_b); both saved',sd_N04_ddof=0))
 from plots_ext import report
 report(out,all_rank,temporal)
 write_json(out/'complete.json',dict(files={p.name:sha(p) for p in out.glob('*.csv')}));print('保存先:',out,flush=True);return out
