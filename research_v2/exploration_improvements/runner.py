import json,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
from data import load,read,sha,split,require
from models import PARAMS
from experiment import GRID,THRESHOLDS,metrics,fit,predict,materialize,aggregate,search,tune_threshold,diagnostic_rows

def saved_protocol(folder,blocks,hours,receipt):
    p=Path(folder);marker=json.loads((p/'complete.json').read_text(encoding='utf8'))
    protocol=json.loads((p/'protocol.json').read_text(encoding='utf8'))
    require(sorted(receipt['hashes'].values())==sorted(protocol['inputs']['hashes'].values()),'前回と今回の入力ハッシュが異なる')
    for name in ('fold_membership.csv','fold_audit.csv','predictions.csv','model_metrics.csv'):
        require(sha(p/name)==marker['files'][name],'前回保存結果ハッシュ不一致: '+name)
    members=read(p/'fold_membership.csv');old=read(p/'fold_audit.csv');pred=read(p/'predictions.csv')
    require(not members.duplicated(['width','fold','role','window_id']).any(),'前回窓重複')
    for w,(m,_,_) in blocks.items():
        for tr,va,a in split(m,hours=hours):
            row=old[(old.width==w)&(old.fold==a['fold'])];require(len(row)==1,'前回fold不明')
            for field in ('train_end','validation_end'):require(pd.Timestamp(row.iloc[0][field])==pd.Timestamp(a[field]),'時刻境界不一致')
            for role,idx in [('train',tr),('validation',va)]:
                z=members[(members.width==w)&(members.fold==a['fold'])&(members.role==role)].set_index('window_id');mm=m.iloc[idx].set_index('window_id')
                require(set(z.index)==set(mm.index),'外側窓不一致')
                for wid,r in mm.iterrows():
                    require(z.loc[wid,'label']==r.label and json.loads(z.loc[wid,'ids'])==r.ids,'元対局/段位不一致')
                    require(pd.Timestamp(z.loc[wid,'start'])==r.start and pd.Timestamp(z.loc[wid,'end'])==r.end,'窓時刻不一致')
            for name in ('A','B'):
                z=pred[(pred.width==w)&(pred.fold==a['fold'])&(pred.model==name)]
                if a['fit_possible']:
                    require(z.window_id.is_unique and set(z.window_id)==set(m.iloc[va].window_id),'旧予測窓不一致')
                    require(np.array_equal(z.set_index('window_id').loc[m.iloc[va].window_id].label,m.iloc[va].label),'旧予測ラベル不一致')
    return pred

def load_single(quality,features):
    p=Path(quality);v=read(p/'values.csv');m=read(p/'membership.csv');v=v[v.width==1];m=m[m.width==1].copy();m['game_id']=m.ids.map(lambda s:json.loads(s)[0])
    z=v.merge(m[['window_id','game_id']],on='window_id',validate='many_to_one')
    calculated=(z.numerator/z.denominator.where(z.denominator.gt(0))).where(z.status.eq('ok'))
    require(np.allclose(z.value,calculated,equal_nan=True,atol=1e-12,rtol=1e-12),'1対局率と計数不一致')
    x=z.pivot(index='game_id',columns='feature',values='value').reindex(columns=features)
    x['label']=m.set_index('game_id').label;x['hour']=pd.to_datetime(m.set_index('game_id').hour)
    require(len(x)==4119 and x.label.value_counts().to_dict()=={0:3467,1:652},'1対局探索範囲不一致')
    return x

def execute(blocks,single,base,features,hours,previous,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    scores=[];preds=[];tuning=[];thresholds=[];audits=[];shifts=[];time_rows=[];missing=[];game_audit=[];inner_predictions=[];outer_audit=[];start=time.perf_counter()
    tables=lambda:[('metrics_comparison.csv',scores),('predictions.csv',preds),('parameter_search.csv',tuning),('threshold_search.csv',thresholds),('inner_audit.csv',audits),('fold_audit.csv',outer_audit),('distribution_missing_shift.csv',shifts),('temporal_diagnostics.csv',time_rows),('missing_only_diagnostics.csv',missing),('game_membership_audit.csv',game_audit),('inner_predictions.csv',inner_predictions)]
    def save():
        for name,rows in tables():pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')
    for width,(meta,x,_) in blocks.items():
        for tr,va,a in split(meta,hours=hours):
            outer_audit.append(dict(width=width,**a))
            print(f"{width}対局 Fold {a['fold']}: 学習{a['train_low']}/{a['train_high']} 検証{a['validation_low']}/{a['validation_high']}",flush=True)
            key=dict(width=width,fold=a['fold']);tm=meta.iloc[tr].reset_index(drop=True);vm=meta.iloc[va].reset_index(drop=True)
            if not a['fit_possible']:
                scores.append(dict(key,status='skip',reason='学習単一クラス。旧実験と同じ',variant='all'));continue
            xtw=x.iloc[tr].reset_index(drop=True);xvw=x.iloc[va].reset_index(drop=True);yt=tm.label.to_numpy();yv=vm.label.to_numpy()
            for name in ('A','B'):
                old=previous[(previous.width==width)&(previous.fold==a['fold'])&(previous.model==name)].set_index('window_id').loc[vm.window_id]
                scores.append(dict(key,features=len(base) if name=='A' else len(features),unit='window',family='previous',weighted=False,setting='fixed',threshold_mode='fixed',variant='previous_'+name,status='ok',**metrics(yv,old.probability)))
            for cols in (base,features):
                count=len(cols)
                for r in diagnostic_rows(xtw[cols],xvw[cols],yt,yv):shifts.append(dict(key,features=count,**r))
                for unit in ('window','game'):
                    ctx=dict(key,features=count,unit=unit);train,ytrain,_=materialize(tm,xtw,single,unit,cols);test,_,lengths=materialize(vm,xvw,single,unit,cols)
                    if unit=='game':
                        require(not set(train.index)&set(test.index),'1対局学習・評価重複')
                        require(single.loc[train.index,'hour'].max()<single.loc[test.index,'hour'].min(),'1対局時刻混入')
                        game_audit.append(dict(ctx,train_games=len(train),validation_games=len(test),overlap=0,train_last=str(single.loc[train.index,'hour'].max()),validation_first=str(single.loc[test.index,'hour'].min())))
                    # Diagnostic classifier: missingness only; never used to choose main models.
                    mask=train.isna().astype(float);vary=mask.columns[mask.nunique()>1].tolist()
                    if vary:
                        model=fit(mask[vary],ytrain,'logistic',False,0);pp=aggregate(predict(model,test[vary].isna().astype(float)),lengths)
                        missing.append(dict(ctx,status='diagnostic_only',**metrics(yv,pp)))
                    else:missing.append(dict(ctx,status='no_varying_missing_pattern'))
                    for family in ('lgbm','logistic'):
                        for weighted in (False,True):
                            kk=dict(ctx,family=family,weighted=weighted)
                            print(f"  {count}特徴量 {unit} {family} weight={weighted}: 内側2分割×2設定",flush=True)
                            chosen,oof,search_table,inner,reason=search(tm,xtw,single,unit,cols,family,weighted)
                            for config,part in oof.items():
                                for r in part.to_dict('records'):inner_predictions.append(dict(kk,config=config,**r))
                            for r in search_table.to_dict('records'):tuning.append(dict(kk,**r))
                            for r in inner.to_dict('records'):audits.append(dict(kk,inner_fold=r.pop('fold'),**r))
                            fits={};probs={};cuts={}
                            for setting,config in [('fixed',0),('inner_selected',chosen)]:
                                if config not in fits:
                                    fits[config]=fit(train,ytrain,family,weighted,config);probs[config]=aggregate(predict(fits[config],test),lengths)
                                    cut,curve,note=tune_threshold(oof[config]);cuts[config]=(cut,note)
                                    for r in curve.to_dict('records'):thresholds.append(dict(kk,config=config,**r))
                                    stem=f'w{width}_f{a["fold"]}_{count}_{unit}_{family}_weight{int(weighted)}_c{config}'
                                    joblib.dump(fits[config],out/'models'/(stem+'.joblib'))
                                    (out/'models'/(stem+'.json')).write_text(json.dumps(dict(kk,config=config,parameters=(PARAMS|GRID[family][config]) if family=='lgbm' else (dict(solver='lbfgs',max_iter=2000,penalty='l2')|GRID[family][config]),class_weight='balanced' if weighted else None,threshold=cut,threshold_note=note,selection_reason=reason,dropped_all_missing=fits[config]['dropped_all_missing'],training_windows=tm.window_id.tolist()),ensure_ascii=False,indent=2),encoding='utf8')
                                p=probs[config]
                                for threshold_mode,t in [('fixed',.5),('inner_selected',cuts[config][0])]:
                                    variant=f'{count}_{unit}_{family}_w{int(weighted)}_{setting}_{threshold_mode}'
                                    row=dict(kk,setting=setting,threshold_mode=threshold_mode,variant=variant,config=config,inner_valid_folds=oof[config].inner_fold.nunique() if len(oof[config]) else 0,status='ok',selection_note=reason,threshold_note=cuts[config][1])
                                    scores.append(dict(row,**metrics(yv,p,t)))
                                    for wid,label,prob in zip(vm.window_id,yv,p):preds.append(dict(key,variant=variant,window_id=wid,label=int(label),probability=float(prob),threshold=t,prediction=int(prob>=t)))
                                    for period,idx in enumerate(np.array_split(np.arange(len(vm)),3),1):
                                        if len(idx):time_rows.append(dict(key,variant=variant,period=period,first=str(vm.iloc[idx].start.min()),last=str(vm.iloc[idx].end.max()),missing_fraction=xvw[cols].iloc[idx].isna().mean(axis=1).mean(),**metrics(yv[idx],p[idx],t)))
                            save()
            save()
    save();df=pd.DataFrame(scores)
    comparisons=[]
    for r in df[df.status.eq('ok')&df.family.ne('previous')].to_dict('records'):
        old=df[(df.width==r['width'])&(df.fold==r['fold'])&(df.family=='previous')&(df.features==r['features'])]
        if len(old)==1:
            for metric in ('accuracy','roc_auc','pr_auc_ap','balanced_accuracy','precision','recall_low','recall_high','f1'):
                comparisons.append(dict(width=r['width'],fold=r['fold'],variant=r['variant'],metric=metric,previous=old.iloc[0][metric],new=r[metric],difference=r[metric]-old.iloc[0][metric]))
    pd.DataFrame(comparisons).to_csv(out/'comparison_to_previous.csv',index=False,encoding='utf-8-sig')
    from delivery import deliver
    deliver(out,df)
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2),encoding='utf8')
    print('保存先:',out,flush=True);return out

def run(c):
    blocks,base,features,_,hours,receipt=load(c);single=load_single(c['quality'],features)
    previous=saved_protocol(c['previous'],blocks,hours,receipt)
    out=Path(c['output'])/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
    protocol=dict(inputs=receipt,previous=str(c['previous']),previous_complete_sha256=sha(Path(c['previous'])/'complete.json'),base_lightgbm_parameters=PARAMS,grid=GRID,thresholds=THRESHOLDS,
        primary_selection='inner mean ROC-AUC; threshold inner mean Balanced Accuracy',game_training='same training-window game union; no extra prefix games',
        versions={n:version(n) for n in ('lightgbm','numpy','pandas','scikit-learn')},code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        order_verified=False,full_history_confirmed=False,exploratory=True)
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    return execute(blocks,single,base,features,hours,previous,out)

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))
