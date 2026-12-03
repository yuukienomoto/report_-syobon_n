import json,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from importlib.metadata import version
from data import split,sha
from models import PARAMS,metrics
from selection_fg import select_statistics,choose_g,usable_columns
from input_fg import load_fg
from mahjong_research.inputs import new_run,write_json,write_csv

def configurations(stats,old,new):
 out=[]
 for family,columns in [('F100',old),('F18',new),('F118',[*old,*new])]:
  for weighted in (False,True):out.append(dict(family=family,k=0,weighted=weighted,columns=list(columns),eligible_count=len(columns)))
 for family in ('G1','G2','G3'):
  for k in (5,10,20):
   columns=choose_g(stats,family,k)
   for weighted in (False,True):out.append(dict(family=family,k=k,weighted=weighted,columns=columns,eligible_count=int(stats[family.lower()+'_eligible'].sum())))
 return out

def execute(blocks,old,new,kinds,defs,hours,prior_scores,prior_pred,out,explain=True):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
 scores=prior_scores.to_dict('records');pred=prior_pred.to_dict('records');selected=[];removed=[];stats_rows=[];period_rows=[];period_audits=[];hist=[];imports=[];folds=[];members=[];timings=[];started=time.perf_counter();names=defs.set_index('feature').japanese_name.to_dict()
 write_csv(out/'feature_definitions.csv',defs)
 def save():
  for name,rows in [('model_metrics.csv',scores),('predictions.csv',pred),('selected_features.csv',selected),('removed_training_columns.csv',removed),('selection_statistics.csv',stats_rows),('training_period_statistics.csv',period_rows),('training_period_audit.csv',period_audits),('training_histograms.csv',hist),('feature_importance.csv',imports),('fold_audit.csv',folds),('fold_membership.csv',members),('timings.csv',timings)]:write_csv(out/name,pd.DataFrame(rows))
 for w,(meta,x,den) in blocks.items():
  for tr,va,a in split(meta,hours=hours):
   key=dict(width=w,fold=a['fold']);folds.append(dict(width=w,**a));print(f"{w}対局 Fold{a['fold']} 学習低/高 {a['train_low']}/{a['train_high']} 評価 {a['validation_low']}/{a['validation_high']}",flush=True)
   for role,idx in [('train',tr),('validation',va)]:
    for r in meta.iloc[idx].itertuples():members.append(dict(key,role=role,window_id=r.window_id,label=r.label,start=str(r.start),end=str(r.end),ids=json.dumps(r.ids)))
   tm=meta.iloc[tr].reset_index(drop=True);vm=meta.iloc[va].reset_index(drop=True);tx=x.iloc[tr].reset_index(drop=True);td=den.iloc[tr].reset_index(drop=True);vx=x.iloc[va].reset_index(drop=True);y=tm.label.to_numpy();yv=vm.label.to_numpy()
   stats,period,pa,hh=select_statistics(tm,tx,td,kinds)
   stats_rows+=stats.assign(**key).to_dict('records');period_rows+=period.assign(**key).to_dict('records');period_audits+=pa.assign(**key).to_dict('records');hist+=hh.assign(**key).to_dict('records')
   if len(va):
    scores.append(dict(key,model='AllLow',family='baseline',status='ok',**metrics(yv,np.zeros(len(yv)))))
    for r in vm.itertuples():pred.append(dict(key,model='AllLow',window_id=r.window_id,label=r.label,probability=0.,prediction=0))
   cache={}
   for config in configurations(stats,old,new):
    family=config['family'];k=config['k'];weighted=config['weighted'];label=family+(f'_top{k}' if k else '')+('_balanced' if weighted else '_none');context=dict(key,model=label,family=family,k=k,weighted=weighted,eligible_count=config['eligible_count'],selected_count=len(config['columns']),main_setting=w==10 and (k==10 or family=='F118'))
    columns,dropped=usable_columns(tx,config['columns']);removed.extend(dict(context,**v) for v in dropped)
    context.update(actual_features=len(columns),usable_features=len(columns));reason=''
    if not a['fit_possible']:reason='学習側が単一クラス'
    elif not len(va):reason='評価窓なし'
    elif not config['columns']:reason='適格特徴量なし（G2/G3は2期間の方向判定が必要）'
    elif not columns:reason='選定項目がすべて学習側全欠損/定数'
    if reason:context['actual_features']=0
    for f in config['columns']:
     s=stats.set_index('feature').loc[f].to_dict()
     why='全特徴量候補。選別なし' if family.startswith('F') else '学習側の'+family+'適格条件・スコア順位'
     selected.append(dict(context,feature=f,used=not reason and f in columns,selection_reason=why,**s))
    if reason:
     scores.append(dict(context,status='skip',reason=reason));print(' ',label,'skip:',reason,flush=True);save();continue
    print(f'  {label}: {len(columns)}項目 学習・解釈開始',flush=True);t=time.perf_counter();cachekey=(tuple(columns),weighted);reuse=cachekey in cache
    if not reuse:
     model=lgb.LGBMClassifier(**PARAMS,class_weight='balanced' if weighted else None).fit(tx[columns],y);booster=model.booster_;p=booster.predict(vx[columns],num_threads=1)
     if explain:
      from explain_fg import calculate
      contributions,importance=calculate(booster,vx[columns],yv)
     else:contributions=None;importance=[]
     cache[cachekey]=(booster,p,contributions,importance)
    booster,p,contributions,importance=cache[cachekey]
    scores.append(dict(context,status='ok',reason='候補不足時は補充なし' if k and len(columns)<k else '',**metrics(yv,p)))
    for r,prob in zip(vm.itertuples(),p):pred.append(dict(key,model=label,window_id=r.window_id,label=r.label,probability=float(prob),prediction=int(prob>=.5)))
    stem=f'w{w}_fold{a["fold"]}_{label}';(out/'models'/(stem+'.txt')).write_text(booster.model_to_string(),encoding='utf8');write_json(out/'models'/(stem+'.json'),dict(features=columns,params=PARAMS,class_weight='balanced' if weighted else None,threshold=.5,train_windows=tm.window_id.tolist(),missing='native NaN',removed=dropped))
    imports.extend(dict(context,**r) for r in importance)
    if explain:
     from explain_fg import save as save_explanation
     save_explanation(out,stem,vx[columns],vm,contributions,importance,names)
    timings.append(dict(context,seconds=time.perf_counter()-t,reused_identical_fold_model=reuse));save();print(f'  完了 {time.perf_counter()-t:.1f}s',flush=True)
 save();frame=pd.DataFrame(scores);chosen=pd.DataFrame(selected)
 if len(chosen):
  write_csv(out/'selected_feature_definitions.csv',chosen.merge(defs,on='feature',how='left',suffixes=('','_definition'),validate='many_to_one'))
  frequency=[]
  for (w,family,k,weighted),models_all in frame[frame.model.str.startswith(('F','G'))].groupby(['width','family','k','weighted']):
   group=chosen[(chosen.width==w)&chosen.family.eq(family)&chosen.k.eq(k)&chosen.weighted.eq(weighted)]
   models=models_all[models_all.status.eq('ok')];valid=set(models.fold)
   for f in defs.feature:
    hit=group[group.feature.eq(f)&group.used&group.fold.isin(valid)].fold.nunique()
    frequency.append(dict(width=w,family=family,k=k,weighted=weighted,feature=f,fitted_folds=len(valid),used_folds=hit,frequency=hit/len(valid) if valid else np.nan))
  write_csv(out/'selection_frequency.csv',pd.DataFrame(frequency))
 from report_fg import deliver
 deliver(out,frame,pd.DataFrame(pred),pd.DataFrame(period_audits))
 write_json(out/'complete.json',dict(seconds=time.perf_counter()-started,files={p.name:sha(p) for p in out.glob('*.csv')}));print('保存先:',out,flush=True);return out

def run(c):
 blocks,old,new,kinds,defs,hours,prior_scores,prior_pred,evidence,components=load_fg(c)
 out=new_run(c['output']);write_json(out/'input_audit.json',evidence);write_csv(out/'component_opportunities.csv',components)
 write_json(out/'protocol.json',dict(params=PARAMS,threshold=.5,selection='outer training only',periods=3,minimum_per_class_period=5,minimum_evaluable_periods=2,g2='S * agreement_rate * evaluable/3',zero_direction='zero whole/period difference is not direction-evaluable',all_missing_constant='drop on training only, record, no refill',difference_opportunities='min(n_a,n_b)',versions={n:version(n) for n in ('lightgbm','numpy','pandas','scikit-learn')},code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},order_verified=False,full_history_confirmed=False,final_period_used=False))
 return execute(blocks,old,new,kinds,defs,hours,prior_scores,prior_pred,out)

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))
