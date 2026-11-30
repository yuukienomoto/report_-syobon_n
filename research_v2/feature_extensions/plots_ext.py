from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from definitions_ext import IDS

def distributions(out,width,meta,x,names):
 folder=Path(out)/'figures';folder.mkdir(exist_ok=True)
 fonts={f.name for f in font_manager.fontManager.ttflist}
 for name in ('Noto Sans CJK JP','Yu Gothic','Meiryo'):
  if name in fonts:plt.rcParams['font.family']=name;break
 for start in range(0,len(x.columns),12):
  cols=list(x.columns[start:start+12]);fig,axes=plt.subplots(4,3,figsize=(16,15));box,baxes=plt.subplots(4,3,figsize=(16,15))
  for ax,bax,f in zip(axes.flat,baxes.flat,cols):
   a=x.loc[meta.label.eq(0),f].dropna();b=x.loc[meta.label.eq(1),f].dropna();allv=np.r_[a,b]
   if len(allv):
    bins=np.histogram_bin_edges(allv,bins=20)
    for z,label in [(a,'低段位'),(b,'高段位')]:
     if len(z):ax.hist(z,bins=bins,weights=np.ones(len(z))/len(z),alpha=.4,label=label)
    bax.boxplot([a.to_numpy(),b.to_numpy()],tick_labels=['低段位','高段位'],showfliers=True)
   ax.set_title(f'{f} {names.get(f,f)[:25]}',fontsize=9);bax.set_title(f'{f} {names.get(f,f)[:25]}',fontsize=9)
   if len(allv):ax.legend(fontsize=8)
  for ax in list(axes.flat)[len(cols):]+list(baxes.flat)[len(cols):]:ax.set_axis_off()
  for fig,prefix in [(fig,'histogram'),(box,'boxplot')]:fig.tight_layout();fig.savefig(folder/f'{prefix}_{width}_{start//12+1}.png',dpi=130);plt.close(fig)

def temporal_plot(out,periods,names):
 folder=Path(out)/'figures';folder.mkdir(exist_ok=True)
 for width in periods.width.unique():
  fig,axes=plt.subplots(6,3,figsize=(16,20))
  for ax,f in zip(axes.flat,IDS):
   z=periods[(periods.width==width)&periods.feature.eq(f)].sort_values('period')
   ax.axhline(0,color='gray',linewidth=.7);ax.plot(z.period,z.mean_difference,'o-');ax.set_xticks([1,2,3]);ax.set_title(f'{f} {names.get(f,f)[:25]}',fontsize=9);ax.set_ylabel('高−低の平均差')
  fig.suptitle(f'{width}対局：共通時刻3期間。片群欠如は欠損');fig.tight_layout();fig.savefig(folder/f'temporal_difference_{width}.png',dpi=130);plt.close(fig)

def report(out,rank,periods):
 lines=['# 18追加特徴量の探索的品質分析','既存100項目と同じ探索対象・非重複10/20対局窓を使用。最終評価期間とモデル学習は使用しない。',
 'N04は打牌単位の合算二乗和から母標準偏差を計算。対応度は窓内の各条件の率の差。片方の機会が0なら欠損。対応度の選定用機会数はmin(n_a,n_b)で両側中央値5以上を保証する保守的定義。unknownを含む窓は欠損、打切りは別計数し分母に含めない。',
 'モデルEの適格条件と分離スコアを継承。条件適用前descriptive_rankと適用後selection_rankを別保存。SMDは標本分散のプールSD。単一特徴量AUCは探索全期間の記述的識別性で、未知データ性能ではない。逆方向AUCも保存。',
 '分布重複はモデルEと同じ20ビン相対頻度法（新規差分/量的指標は観測範囲）。図のヒストグラムは両群共通ビン。小分母、欠損、群構成に依存する。時期別は共通時刻境界の3期間、境界を跨ぐ窓を除く。片群しかない期間の差は未定義。',
 '## 新規項目の主設定（10対局）','|項目|低群n|高群n|平均差|分離スコア|SMD|重複|適格|','|---|---|---|---|---|---|---|---|']
 for r in rank[(rank.width==10)&rank.feature.isin(IDS)].sort_values('feature').itertuples():
  lines.append(f'|{r.feature}|{r.low_valid_n}|{r.high_valid_n}|{r.mean_difference:.4g}|{r.separation_score:.4g}|{r.smd:.4g}|{r.overlap:.4g}|{r.eligible}|')
 lines+=['## 監査と限界','独立計算はpilotのindependent_checks.csvを確認する。記録状態を条件とする照合で、全状態復元や対局時の全戦術的合理性の証明ではない。機会未観測/独立判定不能は未検証。M01の機会0、unknown、打切りは専用CSV。復元失敗は抽出audit.csvに記録して停止し、0補完しない。',
 '群は段位コード<=16（七段以下）と>=18（九段以上）。17除外、初期1500対局・時間帯条件も旧規則を維持。観測履歴の完全性と同時刻内順序は未確認。',
 '同一人物の段位と時期の交絡がある。過去の結果を見た追加設計である。群内分散の低さや探索スコアだけで採否・原因・一般化を決めない。対局・局内依存を独立な多数の試行と解釈しない。',
 '受入損失・限定軸の支配は完全な悪手判定ではない。待ち、役、フリテン、将来の手変わり、相手の非公開情報を含む最適性を表さない。N17の非現物間の安全性は比較不能。N16/N18は守備を考慮しないため合理的な守備選択も劣位となり得る。',
 '新18項目が既存100より優れるとは前提にしない。時期別方向の不一致・欠損・機会不足はそのまま報告。分類学習・最終選定は別工程。']
 (Path(out)/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
