"""Exploratory count regression with joint observed-hour moving-block bootstrap."""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
END=pd.Timestamp('2024-07-01 02:00:00')

def load(folder):
    p=Path(folder)
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            return {f:pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/'+f))),float_precision='round_trip') for f in ('values.csv','membership.csv','comparison.csv','groups.csv')}
    return {f:pd.read_csv(p/f,float_precision='round_trip') for f in ('values.csv','membership.csv','comparison.csv','groups.csv')}

def audit(data):
    print('A6整合性監査を開始（元対局・窓・群統計）',flush=True)
    v=data['values.csv'];m=data['membership.csv'];single=v[v.width.eq(1)].copy()
    if v.duplicated(['width','window_id','feature']).any() or m.duplicated(['width','window_id']).any():raise ValueError('重複')
    m1=m[m.width.eq(1)].copy();m1['game_id']=m1.ids.map(lambda s:json.loads(s)[0] if len(json.loads(s))==1 else None)
    if m1.game_id.isna().any() or not m1.game_id.is_unique:raise ValueError('元対局ID不正')
    if m1.groupby('label').size().to_dict()!={0:3467,1:652}:raise ValueError('探索3467/652と不一致')
    if (pd.to_datetime(m.hour)>END).any() or (pd.to_datetime(v.hour)>END).any():raise ValueError('評価期間混入')
    single=single.merge(m1[['window_id','game_id']],on='window_id',validate='many_to_one')
    fs=sorted(single.feature.unique())
    if len(fs)!=100 or single.groupby('game_id').size().ne(100).any():raise ValueError('100項目/対局不一致')
    idx=m1.sort_values(['hour','game_id']).game_id.tolist();m1=m1.set_index('game_id').loc[idx]
    n=single.pivot(index='game_id',columns='feature',values='numerator').loc[idx,fs].to_numpy(float)
    den=single.pivot(index='game_id',columns='feature',values='denominator').loc[idx,fs].to_numpy(float)
    status=single.pivot(index='game_id',columns='feature',values='status').loc[idx,fs].to_numpy()
    good=np.isin(status,['ok','zero']);kinds=single.groupby('feature').kind.first().loc[fs].to_numpy()
    if np.any(good&(~np.isfinite(n)|~np.isfinite(den)|(n<0)|(den<0)|(den%1!=0))):raise ValueError('分子分母不正')
    if np.any(good[:,kinds=='ratio']&(n[:,kinds=='ratio']>den[:,kinds=='ratio'])):raise ValueError('割合の分子>分母')
    ratio=np.divide(n,den,out=np.full_like(n,np.nan),where=good&(den>0))
    supplied=single.pivot(index='game_id',columns='feature',values='value').loc[idx,fs].to_numpy(float)
    if not np.allclose(ratio,supplied,equal_nan=True,rtol=1e-11,atol=1e-12):raise ValueError('対局値不一致')
    idpos={g:i for i,g in enumerate(idx)};audit_rows=[]
    for width in (10,20):
        seen=set()
        for counter,r in enumerate(m[m.width.eq(width)].itertuples(),1):
            ids=json.loads(r.ids)
            if len(ids)!=width or seen.intersection(ids):raise ValueError('窓幅/重複不正')
            seen.update(ids);pos=[idpos[g] for g in ids]
            if m1.iloc[pos].label.nunique()!=1 or int(m1.iloc[pos].label.iloc[0])!=r.label:raise ValueError('窓ラベル不一致')
            # Requires all games valid, same contract as A6.
            ok=good[pos].all(axis=0);nn=np.where(ok,n[pos].sum(axis=0),np.nan);dd=np.where(ok,den[pos].sum(axis=0),np.nan)
            vv=np.divide(nn,dd,out=np.full(len(fs),np.nan),where=dd>0)
            saved=v[(v.width==width)&(v.window_id==r.window_id)].set_index('feature').loc[fs]
            for col,calc in [('numerator',nn),('denominator',dd),('value',vv)]:
                if not np.allclose(saved[col],calc,equal_nan=True,rtol=1e-11,atol=1e-12):raise ValueError(f'A6窓不一致 {width}/{r.window_id}/{col}')
            if counter%50==0:print(f'A6 {width}対局窓: {counter}照合済み',flush=True)
        audit_rows.append(dict(width=width,windows=len(m[m.width.eq(width)]),counter_reaggregation='matched'))
    # Independently check group summaries and reported mean differences/SMD.
    for r in data['groups.csv'].itertuples():
        z=v[(v.width==r.width)&(v.feature==r.feature)&(v.label==r.label)].value
        for field,actual in [('mean',z.mean()),('median',z.median()),('variance',z.var()),('sd',z.std()),('valid_n',z.notna().sum()),('missing_rate',z.isna().mean())]:
            if not np.isclose(getattr(r,field),actual,equal_nan=True,rtol=1e-10,atol=1e-12):raise ValueError('A6群統計不一致')
    for r in data['comparison.csv'].itertuples():
        g=v[(v.width==r.width)&(v.feature==r.feature)];a=g[g.label==0].value.dropna();b=g[g.label==1].value.dropna()
        sd=np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(len(a)+len(b)-2)) if min(len(a),len(b))>=2 else np.nan
        for field,actual in [('difference',b.mean()-a.mean()),('smd',(b.mean()-a.mean())/sd if sd>0 else np.nan)]:
            if not np.isclose(getattr(r,field),actual,equal_nan=True,rtol=1e-10,atol=1e-12):raise ValueError('A6差/SMD不一致')
    return m1,fs,kinds,n,den,good,pd.DataFrame(audit_rows)

def by_adjust(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);valid=np.flatnonzero(np.isfinite(p));m=len(valid)
    if not m:return out
    order=valid[np.argsort(p[valid])];q=p[order]*m*np.sum(1/np.arange(1,m+1))/np.arange(1,m+1)
    out[order]=np.minimum(1,np.minimum.accumulate(q[::-1])[::-1]);return out

def estimates(n,d,y,weights=None):
    w=np.ones(len(y)) if weights is None else weights
    rates=[]
    for label in (0,1):
        ww=w*(y==label);a=ww@n;b=ww@d
        rates.append(np.divide(a,b,out=np.full(n.shape[1],np.nan),where=b>0))
    lo,hi=rates
    with np.errstate(divide='ignore',invalid='ignore'):logor=np.log(hi/(1-hi))-np.log(lo/(1-lo))
    logor[~np.isfinite(logor)]=np.nan
    return lo,hi,hi-lo,logor

def block_weights(hours,length,rng):
    # Complete observed-hour groups; no within-hour order assumed, no circular wrap.
    codes,unique=pd.factorize(hours,sort=False);h=len(unique);length=min(length,h)
    starts=rng.integers(0,h-length+1,size=int(np.ceil(h/length)))
    picked=np.concatenate([np.arange(s,s+length) for s in starts])[:h]
    return np.bincount(picked,minlength=h)[codes]

def run(folder,outroot,reps=999):
    from mahjong_research.inputs import new_run,write_csv,write_json
    start=time.perf_counter();data=load(folder);meta,fs,kinds,n,d,good,checks=audit(data)
    out=new_run(outroot);write_csv(out/'a6_consistency.csv',checks)
    print('A6対局→窓→群統計の整合性検査完了',flush=True)
    y=meta.label.to_numpy();valid=good&(d>0);nn=np.where(valid,n,0);dd=np.where(valid,d,0)
    low,high,delta,logor=estimates(nn,dd,y);point=[]
    for j,f in enumerate(fs):
        phi=np.nan;mu=np.where(y==0,low[j],high[j]);use=valid[:,j]&(mu>0)&(mu<1)
        if kinds[j]=='ratio' and use.sum()>2:
            phi=np.sum((n[use,j]-d[use,j]*mu[use])**2/(d[use,j]*mu[use]*(1-mu[use])))/(use.sum()-2)
        point.append(dict(feature=f,kind=kinds[j],low=low[j],high=high[j],difference=delta[j],
            log_odds_ratio=logor[j] if kinds[j]=='ratio' else np.nan,pearson_dispersion=phi,
            low_games=int(valid[y==0,j].sum()),high_games=int(valid[y==1,j].sum()),
            low_opportunities=dd[y==0,j].sum(),high_opportunities=dd[y==1,j].sum(),
            low_missing=1-valid[y==0,j].mean(),high_missing=1-valid[y==1,j].mean()))
    write_csv(out/'count_regression.csv',pd.DataFrame(point));intervals=[]
    rng=np.random.default_rng(20261129)
    for length in (20,50,100):
        diffs=np.full((reps,len(fs)),np.nan);logs=diffs.copy()
        for b in range(reps):
            _,_,diffs[b],logs[b]=estimates(nn,dd,y,block_weights(meta.hour.to_numpy(),length,rng))
            if (b+1)%50==0 or b==reps-1:print(f'観測時間帯{length}ブロック {b+1}/{reps}',flush=True)
        for j,f in enumerate(fs):
            values=diffs[:,j];v=values[np.isfinite(values)];lv=logs[:,j];lv=lv[np.isfinite(lv)]
            enough=len(v)>=max(100,int(.9*reps))
            ci=np.quantile(v,[.025,.975]) if enough else [np.nan,np.nan]
            li=np.quantile(lv,[.025,.975]) if len(lv)>=max(100,int(.9*reps)) and kinds[j]=='ratio' else [np.nan,np.nan]
            # Centered-bootstrap two-sided approximation, not an exact randomization test.
            p=(1+np.sum(np.abs(v-delta[j])>=abs(delta[j])))/(len(v)+1) if enough else np.nan
            intervals.append(dict(feature=f,block_hours_observed=length,valid_replicates=len(v),difference=delta[j],ci_low=ci[0],ci_high=ci[1],
                log_or_ci_low=li[0],log_or_ci_high=li[1],p_centered_bootstrap=p,positive_fraction=np.mean(v>0) if len(v) else np.nan))
        write_csv(out/'block_intervals.csv',pd.DataFrame(intervals))
    inter=pd.DataFrame(intervals);primary=inter[inter.block_hours_observed.eq(50)].copy();primary['q_BY']=by_adjust(primary.p_centered_bootstrap)
    write_csv(out/'multiplicity.csv',primary)
    # Calendar-year stratification is a support/confounding diagnostic, not causal adjustment.
    temporal=[];years=pd.to_datetime(meta.hour).dt.year.to_numpy()
    for year in sorted(set(years)):
        take=years==year;lo,hi,diff,_=estimates(nn[take],dd[take],y[take])
        for j,f in enumerate(fs):temporal.append(dict(year=int(year),feature=f,low_games=int((valid[take,j]&(y[take]==0)).sum()),high_games=int((valid[take,j]&(y[take]==1)).sum()),low=lo[j],high=hi[j],difference=diff[j]))
    write_csv(out/'calendar_overlap.csv',pd.DataFrame(temporal))
    decisions=[];comp=data['comparison.csv']
    for j,f in enumerate(fs):
        p=point[j];z=comp[(comp.feature==f)&comp.width.isin([1,10,20])];ci=inter[inter.feature==f]
        supported=p['low_games']>=30 and p['high_games']>=30 and max(p['low_missing'],p['high_missing'])<=.5
        same=(np.sign(z.difference).nunique()==1 and len(z)==3 and np.isfinite(z.difference).all())
        stable=ci.valid_replicates.ge(.9*reps).all() and ((ci.positive_fraction>.9).all() or (ci.positive_fraction<.1).all())
        no_info=(p['low_opportunities']==0 or p['high_opportunities']==0)
        label='除外候補（今回の比較から）' if no_info else '採用候補（要測定監査）' if supported and same and stable else '保留'
        reason='片群の観測機会ゼロ' if no_info else f'被覆基準={supported},1/10/20方向一致={same},ブロック方向安定={stable}。効果量・p値だけでは採否を決めない'
        decisions.append(dict(feature=f,decision=label,reason=reason,measurement_review_required=True))
    write_csv(out/'feature_decisions.csv',pd.DataFrame(decisions));write_csv(out/'window_comparison.csv',comp)
    write_json(out/'analysis_settings.json',dict(replicates=reps,seed=20261129,end=str(END),blocks=[20,50,100],primary=50,source=str(folder),elapsed_seconds=time.perf_counter()-start,raw_cache_audit='requires Colab raw_check step',order_verified=False,full_history_confirmed=False))
    counts=pd.DataFrame(decisions).decision.value_counts().to_dict()
    (out/'report_ja.md').write_text('# 分子・分母による探索的統計分析\n\n'+str(counts)+'\n\n割合は群指標のみの集計二項ロジットのMLE（群内分子合計/分母合計）。対局ごとの率の等重み平均とは異なる。ロジット差と絶対率差を出力。境界0/1の有限ロジットは推定せず欠損。Pearson分散係数は独立二項を基準とする診断値で、依存性を完全に補正しない。量的2項目は機会数重み付き平均差で二項尤度を使わない。\n\n95%CIは対局を分割しない観測時間帯の移動ブロック・パーセンタイル法。20/50/100時間帯を比較し50を事前の主設定とする。暦時間の連続20/50/100時間ではない。間隔の長い観測間や長期変動を完全に扱えず、非定常性のある成長データでは近似。群を別々に独立抽出しない。CIは点ごとで多重同時区間ではない。中心化ブートストラップpは近似値、100項目のBYを併記。少数の反復ではp分解能が低い。\n\ncalendar_overlap.csvで同年に両群があるかと差の方向を確認。これは時間調整済み因果効果ではない。段位と時間・卓条件を分離できない。非公開の交絡変数は補完しない。採用候補は独立検証と解釈確認が必要。30対局・欠損50%・方向確率90%は探索的スクリーニングの事前基準であり科学的な採用閾値ではない。冗長性は既存群別相関表も合わせて人が判断する。\n\nA6の1対局値から10/20窓と群平均/分散/SMDを再計算して一致確認。元キャッシュ照合はColab raw_checkで別に行う。4.01分という速度はユーザー報告で再測定していない。評価期間・モデル学習・再抽出は使用しない。\n',encoding='utf8')
    print('保存先:',out,flush=True);return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--reps',type=int,default=999);a=p.parse_args()
    if a.reps<100:raise ValueError('反復数は100以上')
    run(a.input,a.output,a.reps)
