"""G1/G2/G3: functions receive outer TRAINING rows only."""
import numpy as np
import pandas as pd
from selection import rank_features

def periods(meta):
 hours=sorted({h for hs in meta.hours for h in hs})
 if len(hours)<3:return [],dict(reason='学習内の時間帯が3未満',purged_windows=len(meta))
 chunks=np.array_split(np.array(hours,dtype=object),3);out=[];seen=set();seen_hours=set()
 for i,chunk in enumerate(chunks,1):
  lo,hi=pd.Timestamp(chunk[0]),pd.Timestamp(chunk[-1]);idx=np.flatnonzero(meta.start.ge(lo)&meta.end.le(hi))
  local_hours={h for hs in meta.iloc[idx].hours for h in hs}
  if seen.intersection(idx) or seen_hours.intersection(local_hours):raise ValueError('時期の窓/時間帯重複')
  seen.update(idx);seen_hours.update(local_hours)
  out.append((idx,dict(period=i,start=str(lo),end=str(hi),windows=len(idx),low=int(meta.iloc[idx].label.eq(0).sum()),high=int(meta.iloc[idx].label.eq(1).sum()))))
 return out,dict(reason='',purged_windows=len(meta)-len(seen))

def select_statistics(meta,x,den,kinds):
 if not (len(meta)==len(x)==len(den)):raise ValueError('学習行数不一致')
 overall,hist=rank_features(x,den,meta.label,kinds);full=overall.set_index('feature');records=[];audits=[]
 splits,summary=periods(meta)
 for idx,a in splits:
  audits.append(dict(a,**summary))
  p,_=rank_features(x.iloc[idx],den.iloc[idx],meta.iloc[idx].label,kinds)
  for r in p.to_dict('records'):
   delta=r['mean_difference'];total=full.loc[r['feature'],'mean_difference']
   enough=r['low_valid_n']>=5 and r['high_valid_n']>=5
   # A zero mean difference has no signed direction; do not credit agreement.
   evaluable=bool(enough and np.isfinite(delta) and np.isfinite(total) and delta!=0 and total!=0)
   reason='' if evaluable else '各群5有効窓未満' if not enough else '平均差が0/未定義で方向を判定不能'
   records.append(dict(r,**a,direction_evaluable=evaluable,direction_agrees=bool(np.sign(delta)==np.sign(total)) if evaluable else None,overall_difference=total,direction_reason=reason))
 t=pd.DataFrame(records);rows=[]
 for r in overall.to_dict('records'):
  z=t[t.feature.eq(r['feature'])] if len(t) else pd.DataFrame()
  ok=z[z.direction_evaluable] if len(z) else z;n=len(ok);agree=int(ok.direction_agrees.eq(True).sum()) if n else 0
  rate=agree/n if n else np.nan;s=r['separation_score']
  adjusted=(0. if agree==0 else s*rate*n/3) if n and pd.notna(s) else np.nan
  rows.append(dict(r,evaluable_periods=n,agreement_periods=agree,agreement_rate=rate,coverage=n/3,adjusted_score=adjusted,
    g1_eligible=bool(r['eligible'] and pd.notna(s)),g2_eligible=bool(r['eligible'] and n>=2 and pd.notna(adjusted)),g3_eligible=bool(r['eligible'] and n>=2 and agree==n),
    stability_reason='' if n>=2 else '方向評価可能な期間が2未満',purged_training_windows=summary['purged_windows']))
 return pd.DataFrame(rows),t,pd.DataFrame(audits),hist

def choose_g(table,method,k):
 if method not in ('G1','G2','G3'):raise ValueError(method)
 eligible=table[table[method.lower()+'_eligible']]
 score='adjusted_score' if method=='G2' else 'separation_score'
 return eligible.sort_values([score,'feature'],ascending=[False,True],na_position='last').head(k).feature.tolist()

def usable_columns(x,columns):
 used=[];removed=[]
 for f in columns:
  n=x[f].nunique(dropna=True)
  if n<=1:removed.append(dict(feature=f,reason='学習側全欠損' if n==0 else '学習側の非欠損値が一定（欠損の有無も利用しない）'))
  else:used.append(f)
 return used,removed
