import json,time,uuid,sys
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
import lightgbm as lgb
from data import load,split,read,sha,require
from models import PARAMS,metrics
from runner import saved_protocol
from selection import rank_features,choose,definitions

def execute(blocks,features,kinds,defs,hours,previous,old_metrics,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    scores=[];predictions=[];ranks=[];hist=[];chosen=[];audit=[];full=[];full_hist=[];pop=[];start=time.perf_counter()
    defs.to_csv(out/'feature_definitions.csv',index=False,encoding='utf-8-sig')
    for width,(meta,x,den) in blocks.items():
        # Description only. Not passed to CV selection or fitting.
        table,h=rank_features(x[features],den[features],meta.label,kinds)
        full.extend(table.assign(width=width).to_dict('records'));full_hist.extend(h.assign(width=width).to_dict('records'))
        pop.append(dict(width=width,exploration_population=4119,windows=len(meta),included_games=len(set(sum(meta.ids.tolist(),[]))),low_windows=int(meta.label.eq(0).sum()),high_windows=int(meta.label.eq(1).sum())))
        for tr,va,a in split(meta,hours=hours):
            key=dict(width=width,fold=a['fold']);audit.append(dict(width=width,**a))
            train=x.iloc[tr][features];y=meta.iloc[tr].label.to_numpy();test=x.iloc[va][features];yv=meta.iloc[va].label.to_numpy()
            # Rank once using entire outer training fold, without subdivision.
            ranking,hh=rank_features(train,den.iloc[tr][features],y,kinds)
            ranks.extend(ranking.assign(**key).to_dict('records'));hist.extend(hh.assign(**key).to_dict('records'))
            print(f"{width}対局 Fold {a['fold']}: 学習低/高={a['train_low']}/{a['train_high']}、選定基準適合={int(ranking.eligible.sum())}",flush=True)
            for name in ('A','B','C','D'):
                old=old_metrics[(old_metrics.width==width)&(old_metrics.fold==a['fold'])&(old_metrics.model==name)]
                require(len(old)==1,'旧モデル結果が不明: '+name)
                if old.iloc[0].status!='ok':scores.append(dict(key,model=name,status='skip',reason=str(old.iloc[0].get('reason','旧モデル未学習'))));continue
                p=previous[(previous.width==width)&(previous.fold==a['fold'])&(previous.model==name)].set_index('window_id')
                require(p.index.is_unique and set(p.index)==set(meta.iloc[va].window_id),'旧A〜Dと評価窓不一致')
                p=p.loc[meta.iloc[va].window_id];require(np.array_equal(p.label,yv),'旧A〜Dと群不一致')
                result=metrics(yv,p.probability.to_numpy())
                for field in ('accuracy','roc_auc','pr_auc_ap','balanced_accuracy','f1'):
                    require(np.isclose(result[field],old.iloc[0][field],equal_nan=True,atol=1e-12),'旧スコアと保存予測不一致')
                scores.append(dict(key,model=name,status='ok',**result))
            for k in (5,10,20):
                cols=choose(ranking,k)
                for f in cols:
                    r=ranking.set_index('feature').loc[f].to_dict();chosen.append(dict(key,requested_k=k,actual_k=len(cols),feature=f,**r))
                for weighted in (False,True):
                    name=f'E_top{k}_'+('balanced' if weighted else 'none');row=dict(key,model=name,requested_k=k,actual_k=len(cols),weighted=weighted,main_setting=k==10)
                    if not a['fit_possible'] or not len(va) or not cols:
                        scores.append(dict(row,status='skip',reason='単一クラス学習/評価窓なし/適合特徴量なし'));continue
                    print(f'  {name}: {len(cols)}項目（要求{k}）',flush=True)
                    model=lgb.LGBMClassifier(**PARAMS,class_weight='balanced' if weighted else None).fit(train[cols],y)
                    p=model.predict_proba(test[cols])[:,1];scores.append(dict(row,status='ok',reason='' if len(cols)==k else '適合数不足のため補充せず全適合項目',**metrics(yv,p)))
                    for wid,label,prob in zip(meta.iloc[va].window_id,yv,p):predictions.append(dict(key,model=name,window_id=wid,label=int(label),probability=float(prob),prediction=int(prob>=.5)))
                    stem=f'w{width}_fold{a["fold"]}_{name}'
                    (out/'models'/(stem+'.txt')).write_text(model.booster_.model_to_string(),encoding='utf8')
                    (out/'models'/(stem+'.json')).write_text(json.dumps(dict(features=cols,parameters=PARAMS,class_weight='balanced' if weighted else None,threshold=.5,train_windows=meta.iloc[tr].window_id.tolist()),ensure_ascii=False,indent=2),encoding='utf8')
            for filename,rows in [('model_metrics.csv',scores),('predictions.csv',predictions),('fold_rankings.csv',ranks),('selected_features.csv',chosen),('fold_audit.csv',audit)]:pd.DataFrame(rows).to_csv(out/filename,index=False,encoding='utf-8-sig')
    for filename,rows in [('full_exploration_rankings.csv',full),('full_histograms.csv',full_hist),('fold_histograms.csv',hist),('population_coverage.csv',pop)]:pd.DataFrame(rows).to_csv(out/filename,index=False,encoding='utf-8-sig')
    selected=pd.DataFrame(chosen) if chosen else pd.DataFrame(columns=['feature'])
    selected.merge(defs,on='feature',how='left',suffixes=('','_definition'),validate='many_to_one').to_csv(out/'selected_feature_definitions.csv',index=False,encoding='utf-8-sig')
    frame=pd.DataFrame(scores);contrasts=[]
    for (w,f),group in frame[frame.status.eq('ok')].groupby(['width','fold']):
        old=group[group.model.isin(list('ABCD'))].set_index('model')
        for r in group[group.model.str.startswith('E_')].to_dict('records'):
            for name in old.index:
                for metric in ('accuracy','roc_auc','pr_auc_ap','balanced_accuracy','f1','recall_low','recall_high'):
                    contrasts.append(dict(width=w,fold=f,model=r['model'],reference=name,metric=metric,new=r[metric],previous=old.loc[name,metric],difference=r[metric]-old.loc[name,metric]))
    pd.DataFrame(contrasts).to_csv(out/'comparison_to_ABCD.csv',index=False,encoding='utf-8-sig')
    from figures_e import deliver
    deliver(out,frame,pd.DataFrame(full),pd.DataFrame(full_hist),defs)
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2),encoding='utf8')
    print('保存先:',out,flush=True);return out

def run(c):
    blocks,base,features,_,hours,receipt=load(c)
    previous=saved_protocol(c['previous'],blocks,hours,receipt)
    old=read(Path(c['previous'])/'model_metrics.csv');defs=definitions(c['catalog']);kinds=defs.set_index('feature').kind.to_dict()
    out=Path(c['output'])/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
    protocol=dict(inputs=receipt,previous=str(c['previous']),params=PARAMS,threshold=.5,quality=dict(min_valid_each=10,max_missing_each=.3,min_median_opportunities_each=5),
        separation='abs(mean_high-mean_low)/max(sd_low,sd_high)',variance_ddof=1,top_k=[5,10,20],main_k=10,
        hist='20 equal bins: rates [0,1], quantities pooled min/max within supplied analysis rows',
        zero_sd='both constant: identical means -> score0/SMD0; distinct means -> score+inf/signed SMD inf; flag retained',
        selection_scope='entire outer training fold only; no inner time split, no correlation/p/importance filtering',
        full_ranking='description only; never used for CV selection',order_verified=False,full_history_confirmed=False,
        versions={n:version(n) for n in ('numpy','pandas','scikit-learn','lightgbm')},code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    return execute(blocks,features,kinds,defs,hours,previous,old,out)

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))
