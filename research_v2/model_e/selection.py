"""User-specified group separation score; no temporal subgroups or performance selection."""
import numpy as np
import pandas as pd

def histograms(a,b,kind):
    a=np.asarray(a,float);b=np.asarray(b,float);z=np.r_[a,b]
    if not len(z):return np.linspace(0,1,21),np.zeros(20),np.zeros(20),np.nan
    if kind=='ratio':
        if z.min()<0 or z.max()>1:raise ValueError('割合が0〜1外')
        edges=np.linspace(0,1,21)
    else:
        lo,hi=z.min(),z.max()
        if lo==hi:lo-=max(.5,abs(lo)*.01);hi+=max(.5,abs(hi)*.01)
        edges=np.linspace(lo,hi,21)
    pa=np.histogram(a,edges)[0]/len(a) if len(a) else np.zeros(20)
    pb=np.histogram(b,edges)[0]/len(b) if len(b) else np.zeros(20)
    return edges,pa,pb,float(np.minimum(pa,pb).sum()) if len(a) and len(b) else np.nan

def rank_features(x,den,y,kinds):
    """All supplied rows are used at once. Caller supplies training rows for CV."""
    y=np.asarray(y);rows=[];hist=[]
    if len(x)!=len(y) or len(den)!=len(y):raise ValueError('行数不一致')
    if not np.isin(y,[0,1]).all():raise ValueError('群ラベル不正')
    if np.isinf(x.to_numpy()).any():raise ValueError('特徴量に無限大')
    for f in x:
        row=dict(feature=f,kind=kinds[f]);groups=[];reasons=[]
        for label,prefix in [(0,'low'),(1,'high')]:
            raw=x.loc[y==label,f];v=raw.dropna();d=den.loc[y==label,f];groups.append(v)
            variance=0. if len(v)>=2 and v.nunique()==1 else v.var(ddof=1)
            sd=np.sqrt(variance);missing=raw.isna().mean() if len(raw) else 1.;opp=d.dropna().median() if d.notna().any() else np.nan
            row.update({prefix+'_'+k:val for k,val in dict(total_n=len(raw),valid_n=len(v),mean=v.mean(),median=v.median(),variance=variance,sd=sd,iqr=v.quantile(.75)-v.quantile(.25),missing_rate=missing,median_opportunities=opp,unknown_window_rate=d.isna().mean() if len(d) else np.nan,zero_opportunity_rate=d.eq(0).mean() if len(d) else np.nan).items()})
            if len(v)<10:reasons.append(prefix+':有効窓10未満')
            if missing>.3:reasons.append(prefix+':欠損率30%超')
            if pd.isna(opp) or opp<5:reasons.append(prefix+':機会中央値5未満/不明')
        a,b=groups;diff=row['high_mean']-row['low_mean'];maxsd=max(row['low_sd'],row['high_sd']) if min(len(a),len(b))>=2 else np.nan
        score=np.nan;smd=np.nan;flag=''
        if np.isfinite(maxsd):
            if maxsd>0:score=abs(diff)/maxsd
            else:score=0. if diff==0 else np.inf;flag='両群定数・同値' if diff==0 else '両群定数・異値（無限大、要確認）'
            pooled=np.sqrt(((len(a)-1)*row['low_variance']+(len(b)-1)*row['high_variance'])/(len(a)+len(b)-2))
            smd=diff/pooled if pooled>0 else 0. if diff==0 else np.sign(diff)*np.inf
        edges,pa,pb,ov=histograms(a,b,kinds[f])
        row.update(mean_difference=diff,max_group_sd=maxsd,separation_score=score,smd=smd,overlap=ov,
                   eligible=not reasons,exclusion_reason=';'.join(reasons),zero_sd_flag=flag)
        rows.append(row)
        for i in range(len(pa)):hist.append(dict(feature=f,bin=i,left=edges[i],right=edges[i+1],low_fraction=pa[i],high_fraction=pb[i]))
    table=pd.DataFrame(rows).sort_values(['separation_score','feature'],ascending=[False,True],na_position='last').reset_index(drop=True)
    table['descriptive_rank']=np.arange(1,len(table)+1);table['selection_rank']=np.nan
    idx=table.index[table.eligible & table.separation_score.notna()];table.loc[idx,'selection_rank']=np.arange(1,len(idx)+1)
    return table,pd.DataFrame(hist)

def choose(table,k):
    return table[table.selection_rank.notna()].sort_values('selection_rank').head(k).feature.tolist()

def definitions(catalog):
    from core import DEFINITIONS
    from features_100.rules import IMPLEMENTED
    c=pd.read_csv(catalog).set_index('feature_id');rows=[]
    for f in IMPLEMENTED:
        r=c.loc[f];rows.append(dict(feature=f,kind='ratio',japanese_name=r.japanese_name,parent='',definition=r.situation+'; '+r.available_choices,numerator=r.numerator,denominator=r.denominator,limitations=r.limitations,source='固定feature_design_100/feature_candidates_100.csv'))
    for f,(kind,parent,condition) in DEFINITIONS.items():
        if parent:
            r=c.loc[parent];definition=r.situation+'; '+r.available_choices+'; 追加条件: '+condition
            numerator=r.numerator+'。追加条件も満たす機会のみ';denominator=r.denominator+'。追加条件も満たす機会のみ';limit=r.limitations
        else:
            definition=condition;denominator='定義を満たす該当自由打牌数'
            numerator='該当打牌における最大U−実打牌Uの合計' if f=='ukeire_loss_mean' else '現物を実際に選んだ該当打牌における実S−最小Sの合計'
            limit='悪手量ではない。選択条件に依存する機会平均。役・フリテン・将来情報による最適判断を表さない。'
        rows.append(dict(feature=f,kind=kind,japanese_name=condition,parent=parent,definition=definition,numerator=numerator,denominator=denominator,limitations=limit,source='固定exploration_additions/core.py DEFINITIONS + 親設計'))
    result=pd.DataFrame(rows)
    if len(result)!=100 or not result.feature.is_unique:raise ValueError('100定義不一致')
    return result
