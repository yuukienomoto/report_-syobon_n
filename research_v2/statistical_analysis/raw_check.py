"""Verify A6 one-game values against immutable original counters before inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from workflow import prepare
from core import DEFINITIONS,PARENTS
from study_counts import load,audit,END
from mahjong_research.inputs import sha256,write_json

def check(config,additions,quality,receipt):
    d,cutoff,shared,target,old,plan,sig=prepare(config)
    p=Path(additions);m=json.loads((p/'complete.json').read_text(encoding='utf8'))
    if m['mode']!='full' or m['rows']!=4119 or pd.Timestamp(m['end'])!=END or sha256(p/'counters.csv')!=m['sha256']:raise ValueError('追加キャッシュ完了/ハッシュ不一致')
    new=pd.read_csv(p/'counters.csv',float_precision='round_trip')
    if not new.game_id.is_unique or set(new.game_id)!=set(target.game_id) or not new.status.eq('ok').all():raise ValueError('追加対象/失敗不一致')
    new=new.set_index('game_id').loc[target.game_id]
    if not np.array_equal(new.dan,target.dan) or not np.array_equal(pd.to_datetime(new.hour),target.hour):raise ValueError('追加段位/時間不一致')
    for f in PARENTS:
        for k in ('numerator','denominator','unknown','status','value'):
            a=new[f+'__'+k];b=old.loc[new.index,f+'__'+k]
            if not ((a==b)|(a.isna()&b.isna())).all():raise ValueError('親計数不一致')
    data=load(quality);meta,features,kinds,n,den,good,_=audit(data)
    if set(meta.index)!=set(target.game_id):raise ValueError('A6元対局不一致')
    if not np.array_equal(meta.label,target.set_index('game_id').loc[meta.index].target_label):raise ValueError('A6段位ラベル不一致')
    if not np.array_equal(pd.to_datetime(meta.hour),target.set_index('game_id').loc[meta.index].hour):raise ValueError('A6対局時間不一致')
    for j,f in enumerate(features):
        frame=(new if f in DEFINITIONS else old).loc[meta.index]
        ok=frame[f+'__status'].isin(['ok','no_opportunity']).to_numpy()
        for name,actual in [('numerator',n[:,j]),('denominator',den[:,j])]:
            expected=frame[f+'__'+name].where(ok).to_numpy(float)
            if not np.allclose(actual,expected,equal_nan=True,rtol=1e-12,atol=1e-12):raise ValueError('A6元カウンタ不一致 '+f+'/'+name)
    write_json(receipt,dict(raw_counter_match=True,additional_signature_recorded=m['signature'],additional_sha256=m['sha256'],quality=str(quality),end=str(END),rows=4119,
        note='追加抽出署名は保存記録として保持。変更されたA6コードで署名を書換えず、入力C5・旧署名・カウンタ内容を照合'))
    print('元カウンタ→A6一致: 4119対局×100項目',flush=True)
