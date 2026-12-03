import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from explain_fg import font
from mahjong_research.inputs import write_csv

FIELDS=['accuracy','roc_auc','pr_auc_ap','balanced_accuracy','precision','f1','recall_low','recall_high']

def comparisons(frame):
 rows=[]
 for (w,fold),g in frame[frame.status.eq('ok')].groupby(['width','fold']):
  z=g.set_index('model');prior=[n for n in z.index if n in 'ABCD' or n.startswith('E_')]
  for model in z.index:
   if not model.startswith(('F','G')):continue
   refs=list(prior)+['AllLow']
   suffix='_balanced' if model.endswith('_balanced') else '_none'
   if model.startswith('F118'):refs+=['F100'+suffix,'F18'+suffix]
   if model.startswith(('G2','G3')):refs+=['G1'+model[2:]]
   for ref in dict.fromkeys(refs):
    if ref not in z.index:continue
    for field in FIELDS:rows.append(dict(width=w,fold=fold,model=model,reference=ref,metric=field,value=z.loc[model,field],reference_value=z.loc[ref,field],difference=z.loc[model,field]-z.loc[ref,field]))
 return pd.DataFrame(rows)

def deliver(out,frame,pred,periods):
 font();folder=out/'figures';folder.mkdir(exist_ok=True)
 write_csv(out/'comparison_A_to_G.csv',frame);write_csv(out/'paired_differences.csv',comparisons(frame))
 confusion=[];prob=[];stability=[]
 for (w,model),g in frame.groupby(['width','model']):
  a=g[(g.fold==2)&g.status.eq('ok')];b=g[(g.fold==3)&g.status.eq('ok')]
  for field in FIELDS:stability.append(dict(width=w,model=model,metric=field,fold2=float(a.iloc[0][field]) if len(a) else np.nan,fold3=float(b.iloc[0][field]) if len(b) else np.nan,fold3_minus_fold2=float(b.iloc[0][field]-a.iloc[0][field]) if len(a) and len(b) else np.nan))
 write_csv(out/'fold2_fold3_comparison.csv',pd.DataFrame(stability))
 for (w,fold),g in frame[frame.status.eq('ok')].groupby(['width','fold']):
  g=g.sort_values('model');fig,ax=plt.subplots(figsize=(14,max(4,.35*len(g))))
  a=g[FIELDS].to_numpy(float);im=ax.imshow(a,vmin=0,vmax=1,cmap='viridis',aspect='auto')
  ax.set_xticks(range(len(FIELDS)),FIELDS,rotation=30,ha='right');ax.set_yticks(range(len(g)),g.model)
  for i in range(len(g)):
   for j in range(len(FIELDS)):ax.text(j,i,'—' if np.isnan(a[i,j]) else f'{a[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if np.isnan(a[i,j]) or a[i,j]<.5 else 'black')
  ax.set_title(f'{w}対局 Fold {fold}（各設定の評価窓は共通）');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(folder/f'metrics_w{w}_f{fold}.png',dpi=140);plt.close(fig)
  rr=g.to_dict('records')
  for start in range(0,len(rr),8):
   fig,axes=plt.subplots(4,2,figsize=(12,14));pfig,paxes=plt.subplots(4,2,figsize=(12,14))
   for ax,pax,r in zip(axes.flat,paxes.flat,rr[start:start+8]):
    mat=np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]],int);tot=mat.sum(axis=1,keepdims=True);rate=np.divide(mat,tot,out=np.full((2,2),np.nan),where=tot>0)
    ax.imshow(rate,vmin=0,vmax=1,cmap='Blues');ax.set(title=r['model'],xticks=[0,1],xticklabels=['低','高'],yticks=[0,1],yticklabels=['低','高'],xlabel='予測',ylabel='実際')
    for i in range(2):
     for j in range(2):
      ax.text(j,i,f'{mat[i,j]}\n{rate[i,j]:.1%}',ha='center',va='center',color='red');confusion.append(dict(width=w,fold=fold,model=r['model'],actual=i,predicted=j,count=mat[i,j],fraction_within_actual=rate[i,j]))
    z=pred[(pred.width==w)&pred.fold.eq(fold)&pred.model.eq(r['model'])]
    for label in (0,1):
     v=z.loc[z.label.eq(label),'probability'];pax.hist(v,bins=np.linspace(0,1,21),alpha=.45,label='低' if label==0 else '高')
     prob.append(dict(width=w,fold=fold,model=r['model'],label=label,n=len(v),mean=v.mean(),median=v.median(),sd=v.std(),min=v.min(),max=v.max()))
    pax.axvline(.5,color='gray',ls='--');pax.set_title(r['model']);pax.set_xlabel('高段位の予測確率');pax.legend()
   n=min(8,len(rr)-start)
   for ax in list(axes.flat)[n:]+list(paxes.flat)[n:]:ax.set_axis_off()
   for f,prefix in [(fig,'confusion'),(pfig,'probabilities')]:f.tight_layout();f.savefig(folder/f'{prefix}_w{w}_f{fold}_{start//8+1}.png',dpi=130);plt.close(f)
 write_csv(out/'confusion_matrices.csv',pd.DataFrame(confusion));write_csv(out/'probability_diagnostics.csv',pd.DataFrame(prob))
 lines=['# モデルF・G：探索期間内の時系列評価','## 方法',
 '旧100、新18、全118を固定LightGBMで比較（F100/F18/F118）。G1はモデルEと同じ基本適格条件・分離スコア、G2は方向一致率×評価可能期間数/3を掛け、G3は全評価可能期間の一致を要求。G2/G3は2期間以上を必須とする。上位5/10/20、主設定10。重みなし/balanced、閾値0.5固定。',
 '選定・期間分割は外側学習側だけ。学習内の観測時間帯を3等分し、境界を跨ぐ窓は方向判定から除外するが、全体分離スコアとモデル学習には残す。各期間の群別有効窓5未満、全体/期間の平均差0・未定義は方向判定不能。G2の∞×0は0として扱い、0スコアを理由に追加除外しない。',
 '差分項目の機会数は両条件のminで、両方の件数もcomponent_opportunities.csvに保存。学習側の全欠損・非欠損値一定の列は全方式で除外し記録。残りはNaNのまま。選定後に除外しても下位候補で補充しない。従来B/Eはこの列除外規則が同一とは限らず、追加効果の主比較は同じ規則のF118−F100。',
 '最終評価1883対局、他プレイヤー、牌譜再解析、ハイパーパラメータ探索、閾値調整は使用しない。旧A〜Eは保存予測・指標を照合して再利用。AllLowは全件低段位予測。APは高段位陽性Average Precision。',
 '## Fold別結果（主設定とF）','|幅|Fold|モデル|状態|項目数|AUC|AP|BA|低Recall|高Recall|','|---|---|---|---|---|---|---|---|---|---|']
 for r in frame.to_dict('records'):
  if r['model'].startswith('G') and '_top10_' not in r['model']:continue
  if r['model'].startswith('E') and '_top10_' not in r['model']:continue
  vals=[f'{r[f]:.4f}' if pd.notna(r.get(f)) else '未定義' for f in ('roc_auc','pr_auc_ap','balanced_accuracy','recall_low','recall_high')]
  lines.append('|'+ '|'.join([str(r['width']),str(r['fold']),r['model'],r['status'],str(r.get('actual_features','旧保存値')),*vals])+'|')
 lines+=['## 選定不能の記録']
 for r in frame[frame.status.ne('ok')].to_dict('records'):lines.append(f"- {r['width']}対局 Fold{r['fold']} {r['model']}: {r.get('reason','未学習')}")
 lines+=['## 解釈と限界',
 'paired_differences.csvのF118−F100で追加18項目の効果を確認し、fold2_fold3_comparison.csvでFold2の改善がFold3でも維持されたか確認する。一部foldの最大値や平均だけで結論を出さない。選定不能を性能0や方向不一致として扱わない。',
 'SHAPはLightGBM内蔵TreeSHAPのraw log-odds寄与で加算性を検査。Summary/Dependenceは評価側の探索的説明、上位は評価側mean|SHAP|で表示するだけで選定には使わない。Permutationは既存の5窓ブロック・3反復のAUC低下。自己相関・相関特徴量・小標本の制約があり、p値や因果効果ではない。単一クラス評価ではPIは未定義。',
 '評価性能が低い場合、gain/SHAP/PIを強弱を分ける信頼できる一般的証拠としない。安定性の不足は測定機会・時期の群構成にも依存し、不安定な個人行動の証明ではない。',
 '同一人物の段位と時間・対戦環境の交絡は残る。全探索期間の結果を過去に確認しているため、本比較自体も探索的。事後的な最良設定を独立最終性能と呼ばない。時間帯内の厳密順序と全履歴の完全性は未確認。',
 '118項目の条件・量的損失・限定軸の劣位は、麻雀の完全な善悪や実力を測るものではない。低段位・高段位期の判断差という範囲で考察する。']
 (out/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
