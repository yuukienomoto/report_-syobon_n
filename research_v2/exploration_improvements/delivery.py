from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['accuracy','roc_auc','pr_auc_ap','balanced_accuracy','precision','recall_low','recall_high','f1']
def deliver(out,frame):
    out=Path(out);plots=out/'figures';plots.mkdir(exist_ok=True)
    ok=frame[frame.status.eq('ok')].copy();rows=[]
    for r in ok.to_dict('records'):
        for truth,pred,count,frac in [(0,0,'tn','tn_row_fraction'),(0,1,'fp','fp_row_fraction'),(1,0,'fn','fn_row_fraction'),(1,1,'tp','tp_row_fraction')]:
            rows.append(dict(width=r['width'],fold=r['fold'],variant=r['variant'],actual=truth,predicted=pred,count=r[count],row_fraction=r[frac],total_fraction=r[count]/r['n']))
    pd.DataFrame(rows).to_csv(out/'confusion_matrices.csv',index=False,encoding='utf-8-sig')
    for (width,fold),g in ok.groupby(['width','fold']):
        table=g.set_index('variant')[METRICS]
        table.to_csv(out/f'metric_table_w{width}_fold{fold}.csv',encoding='utf-8-sig')
        fig,ax=plt.subplots(figsize=(15,max(8,len(table)*.24)));im=ax.imshow(table.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set(yticks=range(len(table)),yticklabels=table.index,xticks=range(len(METRICS)),xticklabels=METRICS,title=f'{width} games / Fold {fold}')
        ax.tick_params(axis='y',labelsize=6);plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
        for i in range(len(table)):
            for j in range(len(METRICS)):
                v=table.iloc[i,j];ax.text(j,i,f'{v:.3f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=6,color='white' if not np.isfinite(v) or v<.6 else 'black')
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(plots/f'metrics_w{width}_f{fold}.png',dpi=160);plt.close(fig)
        for (count,unit),z in g[g.family.ne('previous')].groupby(['features','unit']):
            fig,axes=plt.subplots(4,4,figsize=(17,15));
            for ax,(_,r) in zip(axes.flat,z.iterrows()):
                mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int);ratio=np.array([[r.tn_row_fraction,r.fp_row_fraction],[r.fn_row_fraction,r.tp_row_fraction]])
                ax.imshow(ratio,cmap='Blues',vmin=0,vmax=1)
                for i in range(2):
                    for j in range(2):ax.text(j,i,f'{mat[i,j]}\n{100*ratio[i,j]:.1f}%',ha='center',va='center',color='red',fontsize=11)
                ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',title=f'{r.family} weight={int(r.weighted)}\n{r.setting} / threshold {r.threshold_mode}={r.threshold:.2f}')
                ax.title.set_fontsize(8)
            for ax in axes.flat[len(z):]:ax.set_axis_off()
            fig.suptitle(f'{width} games Fold {fold} / {count:g} features / {unit}\nCounts and within-actual-class percentages');fig.tight_layout();fig.savefig(plots/f'confusion_w{width}_f{fold}_{count:g}_{unit}.png',dpi=140);plt.close(fig)
    # Matched contrasts isolate weighting, thresholds and training unit where possible.
    contrasts=[];experiments=ok[ok.family.ne('previous')]
    for factor,group_keys,low,high in [
        ('weighted',['width','fold','features','unit','family','setting','threshold_mode'],False,True),
        ('threshold_mode',['width','fold','features','unit','family','setting','weighted'],'fixed','inner_selected'),
        ('unit',['width','fold','features','family','setting','weighted','threshold_mode'],'window','game'),
        ('features',['width','fold','unit','family','setting','weighted','threshold_mode'],90,100)]:
        for _,g in experiments.groupby(group_keys):
            a=g[g[factor]==low];b=g[g[factor]==high]
            if len(a)==1 and len(b)==1:
                for metric in METRICS:contrasts.append(dict(**{k:a.iloc[0][k] for k in group_keys},factor=factor,from_variant=a.iloc[0].variant,to_variant=b.iloc[0].variant,metric=metric,difference=b.iloc[0][metric]-a.iloc[0][metric]))
    pd.DataFrame(contrasts).to_csv(out/'matched_contrasts.csv',index=False,encoding='utf-8-sig')
    lines=['# 探索期間内の改善実験','## 方法',
      '既存の外側学習・検証窓、対局ID、ラベル、時刻境界、入力ハッシュを照合して固定。探索4119対局の外にある最終評価期間を使用しない。10対局主設定、20対局比較設定。時刻境界をまたぐ窓は旧実験どおり除外。',
      '90/100特徴量 × 窓学習/1対局学習 × LightGBM/正則化ロジスティック × 重みなし/balancedを比較。1対局モデルの学習対象は窓モデルと同じ学習窓の元対局の和集合。余分な過去対局を追加せず、検証窓の全対局を予測して確率を等重み平均する。平均後に閾値を適用する。',
      '各family・重み・学習単位・特徴量集合につき2設定だけを学習内の拡大型2分割で比較。パラメータは内側平均ROC-AUC、閾値は0.2/0.3/0.4/0.5/0.6/0.7/0.8の内側平均BAで選択。同点はパラメータの事前順、閾値は0.5に近いものを優先。学習データへの直接当てはまりで閾値を選ばない。',
      '固定設定/内側選択設定と、閾値0.5/内側調整閾値を別々に出力。同じ設定が選ばれた場合はモデル・確率計算を再利用。内側が成立しなければ固定設定・0.5へ戻した旨を明記。ハイパーパラメータと閾値は同じ内側予測を用いるため、内側スコアを独立性能として報告しない。',
      'balanced重みは各学習部分のラベルから推定。ロジスティックは各学習部分の中央値補完→標準化→L2正則化。学習側が全欠損の列だけ技術的に除き記録し、検証値を見て復活させない。LightGBMはNaNを使用する。0補完・相関やp値による特徴量除外なし。',
      '## 出力の読み方',
      'metrics_comparison.csvは全指標、comparison_to_previous.csvは保存済みA/Bとの差、matched_contrasts.csvは同じ条件で重み・閾値・単位・特徴量数を変えた差。重みの単独効果はsetting=fixedかつthreshold_mode=fixedで確認する。inner_selected間ではパラメータや閾値の選択も変わり得る。',
      'PR-AUCは高段位を陽性とするAverage Precision。Recallは低/高を併記。単一クラス評価でROC/AP/BAはNaN、定義不能Precision/F1等もNaN。混同行列は件数・実際のクラス内割合・全体割合をCSV保存し、図には件数とクラス内割合を併記。',
      '## 結果概要']
    for (w,f),g in ok.groupby(['width','fold']):
        prev=g[g.family.eq('previous')];lines.append(f'- {w}対局 Fold {f}: 検証 {int(g.iloc[0].low)}低/{int(g.iloc[0].high)}高。既存A/BのROC-AUC: '+', '.join(f'{r.variant}={r.roc_auc:.4f}' for r in prev.itertuples()))
        z=g[g.family.ne('previous')&g.setting.eq('inner_selected')&g.threshold_mode.eq('inner_selected')]
        if len(z):lines.append('  内側で設定した全方式のROC-AUC範囲 '+f'{z.roc_auc.min():.4f}〜{z.roc_auc.max():.4f}、BA範囲 {z.balanced_accuracy.min():.4f}〜{z.balanced_accuracy.max():.4f}。外側で最良方式を確定しない。')
    lines+=['## 欠損・時期の診断',
      'distribution_missing_shift.csvは各特徴量の欠損率・平均の学習→検証変化、群差反転。missing_only_diagnostics.csvは欠損有無だけを説明変数とする固定ロジスティックの補助診断。これは本モデルの選択基準には使わず、欠損が時期・群の代理になり得るか確認する。時間は本モデルの入力に入れない。',
      'temporal_diagnostics.csvは検証窓を時間順に三分した確率・性能・欠損率。小標本や単一クラス区間は不確実。分布変化との関連があっても原因を断定しない。',
      '## 限界',
      '過去の探索結果を見た後の追加実験であり、完全に独立した新規評価ではない。内側有効foldは多くの場合1回で、設定・閾値が不安定になり得る。20対局窓の高群は5/6窓で性能差を過大評価しない。多数の比較で偶然良い結果を選ぶ危険があり、最高スコアだけで採用しない。',
      '閾値変更はROC-AUC/APを変えず、Precision・Recall等を交換する。クラス重みは確率の較正も変え得る。時期と段位の交絡、一人のデータ、時間帯内順序と全履歴の未確認は継続。分類を純粋な実力差として解釈しない。',
      '今回の試行を見て閾値・候補を追加するとさらに探索的になる。未使用評価期間での最終確認は別途プロトコルを固定してから行う。',
      '方法参照: https://scikit-learn.org/stable/modules/classification_threshold.html 、https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html']
    (out/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
