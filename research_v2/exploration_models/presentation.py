from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def deliver(out,metrics,importance):
    out=Path(out);metrics=metrics.copy()
    for field in ('roc_auc','pr_auc_ap','balanced_accuracy','f1'):
        if field not in metrics:metrics[field]=np.nan
    ok=metrics[metrics.status.eq('ok')]
    fig,axes=plt.subplots(2,4,figsize=(18,8),squeeze=False)
    for i,width in enumerate((10,20)):
        for j,metric in enumerate(['roc_auc','pr_auc_ap','balanced_accuracy','f1']):
            ax=axes[i,j]
            for name,g in ok[ok.width.eq(width)].groupby('model'):
                ax.plot(g.fold,g[metric],marker='o',label=name)
            ax.set(title=f'{width} games / {metric}',xlabel='Fold',ylim=(0,1),xticks=[1,2,3]);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'performance.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(6,5,figsize=(15,18),squeeze=False)
    for i,(width,fold) in enumerate(( (w,f) for w in (10,20) for f in (1,2,3))):
        for j,name in enumerate(['A','B','C','D','Majority']):
            ax=axes[i,j];z=ok[(ok.width==width)&(ok.fold==fold)&(ok.model==name)]
            ax.set_title(f'{width}g F{fold} {name}')
            if z.empty:ax.text(.5,.5,'Not fitted',ha='center');ax.set_axis_off();continue
            r=z.iloc[0];mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int);ax.imshow(mat,cmap='Blues')
            for a in range(2):
                for b in range(2):ax.text(b,a,str(mat[a,b]),ha='center',va='center',color='red')
            ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=150);plt.close(fig)
    if not importance.empty:
        for field in ['gain','permutation_auc','mean_abs_shap']:
            fig,axes=plt.subplots(2,4,figsize=(20,10),squeeze=False)
            for i,w in enumerate((10,20)):
                for j,name in enumerate('ABCD'):
                    ax=axes[i,j];z=importance[(importance.width==w)&(importance.model==name)]
                    if len(z):
                        g=z.groupby('feature')[field].mean().dropna().nlargest(12).sort_values();ax.barh(g.index,g.values)
                    ax.set_title(f'{w}g {name}: {field}');ax.tick_params(axis='y',labelsize=7)
            fig.tight_layout();fig.savefig(out/(field+'.png'),dpi=150);plt.close(fig)
    lines=['# 探索期間内のLightGBM比較','## 方法と評価範囲',
      '探索4119対局のみ、既存の非重複10/20対局窓を保持。観測時間帯を4区間に分けた拡大型3fold。両窓幅の時刻境界は共通。境界をまたぐ窓を除外し、元対局・時間帯が両側にないことを検査。時間帯内順序と全履歴は未確認。',
      'Aは旧90、Bは100。CはR5で非ゼロ機会の独立照合がある定義を候補に、学習内の両群それぞれ有効10窓以上・欠損20%以下・機会中央値10以上・非定数で選択。Dは学習内2分割の検証側ブロックPermutation AUC低下量を平均し、正の上位最大20項目。内側評価が成立しなければDをスキップし、全項目や外側評価に切り替えない。',
      'パラメータは固定で探索しない。LightGBMはNaNを欠損として学習し、0を欠損に読み替えない。段位・日時・ID・機会数・監査statusは入力特徴量に含めない。閾値0.5固定。多数派ベースラインのクラスも学習側だけで決定する。',
      'PR-AUCは高段位を陽性とするAverage Precision。ROC-AUC/AP/BAは両クラスがある評価窓だけ計算。F1や再現率も定義不能時はNaN。単一クラス学習はLightGBMを学習しない。',
      '## 結果','|幅|Fold|モデル|状態|ROC-AUC|AP|BA|F1|','|---|---|---|---|---|---|---|---|']
    def fmt(v):return f'{v:.4f}' if pd.notna(v) else '算出不可'
    for r in metrics.to_dict('records'):lines.append('|'+ '|'.join([str(r['width']),str(r['fold']),r['model'],r['status']]+[fmt(r.get(k,np.nan)) for k in ('roc_auc','pr_auc_ap','balanced_accuracy','f1')])+'|')
    skipped=metrics[metrics.status.eq('skip')]
    for r in skipped.itertuples():lines.append(f'- {r.width}対局 Fold {r.fold} {r.model}: {r.reason}')
    lines+=['## 比較と解釈','model_comparison.csvは同じ検証窓の差。B−Aが追加10項目の効果、C−Aが測定品質による選択、D−A/D−Bが予測寄与による選択の比較。欠損行をモデル別に落とさない。Foldの平均値だけで改善を断定しない。クラス割合にAPが依存するためfold_audit.csvと合わせて読む。',
      'feature_importance.csvはgain、検証側での5窓ブロックPermutation、平均絶対SHAP。SHAPはLightGBMのTreeSHAP（raw log-odds）で期待値との和がraw予測に等しいことを検査。shap/配下に各窓の符号付き寄与と特徴量値を保存する。',
      'Permutationは時系列隣接性を部分的に保持する説明用の撹乱で、独立標本の検定ではない。相関特徴量では寄与が分散・代替される。重要度は強さの原因でも行動の善悪でもない。外側重要度を今回の特徴量選択へ戻していない。',
      '## 限界','探索期間の統計・群差はすでに確認済みで、R5監査対象もその後に選ばれた。fold内選択にしても研究全体の事後的設計は消えない。本結果は探索的CVであり未使用最終評価の代替ではない。外側評価期間は温存し、今回自動で読み込んで性能評価しない。',
      '段位期と時間・対戦環境が交絡する。一人の成長過程であり純粋な実力差や他者への一般化を主張しない。少数の高段位窓、欠損、時間帯境界除外、Dの内側評価可能性に注意。10/20幅で対象窓構成も変わる。Cの被覆閾値は運用上の事前固定基準で、測定正確性の統計的証明ではない。',
      '性能が低い場合も欠損を0にして隠さず、単一クラスや選択不能を記録する。重要度だけから強弱の要因を確定しない。',
      '## 参照','LightGBM pred_contrib: https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Booster.html 、Permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html']
    (out/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
