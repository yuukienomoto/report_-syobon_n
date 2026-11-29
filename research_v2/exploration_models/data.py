"""Reuse frozen counters and A6 windows. No extraction or evaluation-period modelling."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
END=pd.Timestamp('2024-07-01 02:00:00')
def read(p):return pd.read_csv(p,float_precision='round_trip')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)

def audit_receipt(path):
    p=Path(path);s=json.loads((p/'summary.json').read_text(encoding='utf8'))
    require(s['games']>0 and s['independent_mismatches']==0 and s['saved_mismatches']==0,'R5監査不一致/未完了')
    checks=read(p/'independent_checks.csv');saved=read(p/'saved_counter_checks.csv')
    require(saved['match'].astype(str).str.lower().eq('true').all(),'R5保存値比較不一致')
    require(not checks.audit_status.eq('mismatch').any(),'R5独立比較不一致')
    good=checks[checks.audit_status.eq('match')&checks.recorded.notna()].copy()
    good['opportunity']=good.recorded.map(lambda v:json.loads(v).get('denominator',0))
    pool=set(good[good.opportunity.gt(0)].feature)
    return pool,dict(games=s['games'],unverified=s.get('unverified'),quality_pool=sorted(pool),
        note='R5は少数局面の測定証拠。全対局正確性・未知期間性能の保証ではない')

def build_windows(v,m,features):
    require(not v.duplicated(['width','window_id','feature']).any(),'値のキー重複')
    require(not m.duplicated(['width','window_id']).any(),'窓ID重複')
    require(set(v.feature)==set(features),'入力特徴量集合不一致')
    linked=v.merge(m[['width','window_id','label','hour']],on=['width','window_id'],suffixes=('','_meta'),validate='many_to_one')
    require(len(linked)==len(v) and linked.label.eq(linked.label_meta).all() and pd.to_datetime(linked.hour).eq(pd.to_datetime(linked.hour_meta)).all(),'特徴量行の群・時間・窓不一致')
    require(pd.to_datetime(m.hour).le(END).all() and pd.to_datetime(v.hour).le(END).all(),'評価期間混入')
    one=m[m.width.eq(1)].copy();one['game_id']=one.ids.map(lambda s:json.loads(s)[0])
    require(one.game_id.is_unique and one.ids.map(lambda s:len(json.loads(s))==1).all(),'1対局ID重複/不正');one=one.set_index('game_id')
    v1=v[v.width.eq(1)].merge(one.reset_index()[['game_id','window_id']],on='window_id',validate='many_to_one')
    ni=v1.pivot(index='game_id',columns='feature',values='numerator').reindex(columns=features)
    di=v1.pivot(index='game_id',columns='feature',values='denominator').reindex(columns=features)
    si=v1.pivot(index='game_id',columns='feature',values='status').reindex(columns=features)
    blocks={}
    for width in (10,20):
        rows=[];seen=set();table=m[m.width.eq(width)].copy()
        require(len(table)>0,'窓なし')
        for r in table.itertuples():
            ids=json.loads(r.ids);require(len(ids)==width and len(set(ids))==width and not seen.intersection(ids),'非重複窓のID不一致')
            seen.update(ids);part=one.loc[ids];require(part.label.eq(r.label).all(),'段位境界をまたぐ窓')
            hours=pd.to_datetime(part.hour);require(hours.is_monotonic_increasing,'時間帯逆順')
            require(pd.Timestamp(r.hour)==hours.max(),'窓終端不一致')
            rows.append(dict(window_id=r.window_id,label=int(r.label),start=hours.min(),end=hours.max(),ids=ids,hours=sorted(set(hours))))
        meta=pd.DataFrame(rows).sort_values(['end','window_id']).reset_index(drop=True)
        vv=v[v.width.eq(width)];x=vv.pivot(index='window_id',columns='feature',values='value').reindex(index=meta.window_id,columns=features)
        den=vv.pivot(index='window_id',columns='feature',values='denominator').reindex(index=meta.window_id,columns=features)
        require(len(vv)==len(meta)*len(features),'窓×特徴量の行不足')
        for r in meta.itertuples():
            ok=si.loc[r.ids].isin(['ok','zero']).all().to_numpy();n=ni.loc[r.ids].sum().to_numpy();d=di.loc[r.ids].sum().to_numpy()
            expected=np.divide(n,d,out=np.full(len(features),np.nan),where=ok&(d>0))
            require(np.allclose(x.loc[r.window_id],expected,equal_nan=True,rtol=1e-12,atol=1e-12),'窓値と元計数不一致')
            require(np.allclose(den.loc[r.window_id],np.where(ok,d,np.nan),equal_nan=True),'窓機会数不一致')
        require(not np.isinf(x.to_numpy()).any(),'無限大の特徴量')
        blocks[width]=(meta,x.reset_index(drop=True),den.reset_index(drop=True))
    return blocks,one,v1

def split(meta,n=3,hours=None):
    hours=sorted(set(hours if hours is not None else [h for hs in meta.hours for h in hs]))
    if len(hours)<n+1:return []
    chunks=np.array_split(np.array(hours,dtype=object),n+1);out=[]
    for fold in range(1,n+1):
        cut=pd.Timestamp(chunks[fold-1][-1]);end=pd.Timestamp(chunks[fold][-1])
        tr=np.flatnonzero(meta.end.le(cut));va=np.flatnonzero(meta.start.gt(cut)&meta.end.le(end))
        if len(tr) and len(va):
            a,b=meta.iloc[tr],meta.iloc[va]
            require(a.end.max()<b.start.min(),'時間境界混入')
            require(not set(sum(a.ids.tolist(),[]))&set(sum(b.ids.tolist(),[])),'元対局重複')
            require(not set(sum(a.hours.tolist(),[]))&set(sum(b.hours.tolist(),[])),'時間帯重複')
        row=dict(fold=fold,train_end=str(cut),validation_end=str(end),train_n=len(tr),validation_n=len(va),
                 train_low=int(meta.iloc[tr].label.eq(0).sum()),train_high=int(meta.iloc[tr].label.eq(1).sum()),
                 validation_low=int(meta.iloc[va].label.eq(0).sum()),validation_high=int(meta.iloc[va].label.eq(1).sum()),
                 boundary_purged=int(((meta.start.le(cut)&meta.end.gt(cut))|(meta.start.le(end)&meta.end.gt(end))).sum()),id_overlap=0,hour_overlap=0)
        row['fit_possible']=bool(row['train_low'] and row['train_high']);row['auc_possible']=bool(row['validation_low'] and row['validation_high'])
        out.append((tr,va,row))
    return out

def load(c):
    from workflow import prepare
    from core import DEFINITIONS
    from features_100.rules import IMPLEMENTED
    from study import make_blocks
    print('固定キャッシュ・探索IDの確認',flush=True)
    d,cutoff,shared,target,old,_,_=prepare(c['config'])
    p=Path(c['additions']);marker=json.loads((p/'complete.json').read_text(encoding='utf8'))
    require(marker['mode']=='full' and marker['rows']==4119 and sha(p/'counters.csv')==marker['sha256'],'追加キャッシュ不一致')
    new=read(p/'counters.csv').set_index('game_id');require(new.index.is_unique and set(new.index)==set(target.game_id),'追加対局不一致')
    quality=Path(c['quality']);v=read(quality/'values.csv');m=read(quality/'membership.csv')
    features=sorted([*IMPLEMENTED,*DEFINITIONS]);require(len(IMPLEMENTED)==90 and len(features)==100,'90/100定義不一致')
    blocks,one,v1=build_windows(v,m,features)
    require(set(one.index)==set(target.game_id) and one.label.value_counts().to_dict()=={0:3467,1:652},'探索4119対局不一致')
    aligned=target.set_index('game_id').loc[one.index]
    require(np.array_equal(one.label,aligned.target_label) and np.array_equal(pd.to_datetime(one.hour),aligned.hour),'探索群/時間不一致')
    allowed=make_blocks(d,cutoff,shared)['available']
    for width,(meta,_,_) in blocks.items():
        expected={tuple(d.game_id.iloc[s:s+width]) for s in allowed[width] if d.hour.iloc[s+width-1]<=END}
        require(set(map(tuple,meta.ids))==expected,'既存の時間帯・段位・1500対局除外窓と不一致')
    for j,f in enumerate(features):
        z=v1[v1.feature.eq(f)].set_index('game_id').loc[one.index];raw=(new if f in DEFINITIONS else old).loc[one.index]
        good=raw[f+'__status'].isin(['ok','no_opportunity'])
        for field in ('numerator','denominator'):
            require(np.allclose(z[field],raw[f+'__'+field].where(good),equal_nan=True,rtol=1e-12,atol=1e-12),'元計数不一致 '+f)
        require(np.array_equal(z.status.eq('unknown'),~good),'unknownの不一致')
    pool,receipt=audit_receipt(c['audit'])
    paths=[quality/'values.csv',quality/'membership.csv',p/'counters.csv',Path(c['audit'])/'summary.json',Path(c['audit'])/'independent_checks.csv',Path(c['audit'])/'saved_counter_checks.csv']
    hashes={str(p):sha(p) for p in paths}
    return blocks,sorted(IMPLEMENTED),features,pool,sorted(set(pd.to_datetime(one.hour))),dict(hashes=hashes,measurement=receipt)
