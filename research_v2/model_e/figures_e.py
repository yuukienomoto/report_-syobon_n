from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

def deliver(out,metrics,rank,hist,defs):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK JP','Yu Gothic','Meiryo'):
        if name in fonts:plt.rcParams['font.family']=name;break
    names=defs.set_index('feature').japanese_name.to_dict()
    # Whole-exploration descriptive histograms, never model-selection inputs.
    for width in sorted(hist.width.unique()):
        features=rank[rank.width.eq(width)].sort_values('descriptive_rank').feature.tolist()
        for start in range(0,len(features),20):
            fs=features[start:start+20];fig,axes=plt.subplots(5,4,figsize=(18,20))
            for ax,f in zip(axes.flat,fs):
                z=hist[(hist.width==width)&(hist.feature==f)];mid=(z.left+z.right)/2
                ax.bar(mid,z.low_fraction,width=z.right-z.left,alpha=.45,label='低段位')
                ax.bar(mid,z.high_fraction,width=z.right-z.left,alpha=.45,label='高段位')
                ax.set_title(f'{f}: {names.get(f,f)[:28]}',fontsize=8);ax.set_ylabel('群内相対度数');ax.legend(fontsize=7)
            for ax in list(axes.flat)[len(fs):]:ax.set_axis_off()
            fig.suptitle(f'{width}対局窓：探索全期間の記述分布（選定/評価の独立性能ではない）');fig.tight_layout();fig.savefig(figdir/f'histograms_w{width}_{start//20+1}.png',dpi=140);plt.close(fig)
    ok=metrics[metrics.status.eq('ok')]
    fields=['accuracy','roc_auc','pr_auc_ap','balanced_accuracy','f1','recall_low','recall_high']
    matrices=[]
    for (width,fold),g in ok.groupby(['width','fold']):
        fig,axes=plt.subplots(1,7,figsize=(24,6))
        for ax,field in zip(axes,fields):
            ax.barh(g.model,g[field]);ax.set_title(field);ax.set_xlim(0,1);ax.tick_params(axis='y',labelsize=7)
        fig.suptitle(f'{width}対局 Fold {fold}（閾値0.5固定）');fig.tight_layout();fig.savefig(figdir/f'metrics_w{width}_f{fold}.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(2,5,figsize=(17,8))
        for ax,(_,r) in zip(axes.flat,g.iterrows()):
            mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int);total=mat.sum(axis=1,keepdims=True);ratio=np.divide(mat,total,out=np.full((2,2),np.nan),where=total>0)
            ax.imshow(ratio,vmin=0,vmax=1,cmap='Blues')
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,f'{mat[i,j]}\n{ratio[i,j]:.1%}',ha='center',va='center',color='red')
                    matrices.append(dict(width=width,fold=fold,model=r.model,actual=i,predicted=j,count=mat[i,j],row_fraction=ratio[i,j]))
            ax.set(title=r.model,xticks=[0,1],yticks=[0,1],xlabel='予測',ylabel='実際')
        for ax in list(axes.flat)[len(g):]:ax.set_axis_off()
        fig.suptitle(f'{width}対局 Fold {fold}：件数と実際の群内割合');fig.tight_layout();fig.savefig(figdir/f'confusion_w{width}_f{fold}.png',dpi=140);plt.close(fig)
    pd.DataFrame(matrices).to_csv(out/'confusion_matrices.csv',index=False,encoding='utf-8-sig')
    lines=['# モデルE：群内変動と群間差による選定','## 方法',
      '探索4119対局を対象母集団とし、既存の適格な非重複10/20対局窓を使用。時間帯や段位境界の制約で窓に入らない対局は無理に詰め直さない。population_coverage.csvに窓数と使用元対局数を保存。',
      '探索全期間の100項目順位表は期間分割なしの記述分析。各外側foldのモデル選定は学習側全体だけで再計算し、この全期間順位表は使わない。学習期間をさらに分割して分散を測らない。',
      '各群の有効窓数>=10、欠損率<=30%、機会数中央値>=5。分散は標本分散（ddof=1）、分離スコア=|高群平均−低群平均|/max(低群SD,高群SD)。SMDは符号付き平均差/プール標準偏差。上位5/10/20、主設定10。相関・p値・Permutationによる除外なし。',
      '機会数中央値は群内全窓の分母から算出し、真の0機会も含める。判定不能NaNは中央値計算では除き、欠損率には含める。特徴量値は有効窓を等重みで比較。率は既存の窓内分子合計/分母合計、量的2種は損失等の合計/該当判断数で、定義を変えない。',
      '両群SD=0の特例：群平均同値ならスコア/SMD=0、異値ならスコア+∞・SMD符号付き∞としてフラグ。一定値集中を安定した一般的行動と自動解釈しない。同点は特徴量ID順。適合数がk未満なら全適合数で学習しactual_kに記録、0ならスキップ。',
      '分布重複は共通20ビンの相対度数の小さい方の合計。割合は[0,1]、量的指標はその分析対象行の両群範囲。0は非重複、1は同一ビン分布。ビン依存の記述指標であり選定条件にはしない。fold用ビンも学習側だけで作る。',
      'LightGBMは従来固定設定・閾値0.5、NaNのまま。重みなし/balancedを比較。重みは学習側のクラス数から計算。ハイパーパラメータ探索・閾値調整は行わない。',
      '## 結果','|幅|Fold|モデル|状態|正解率|ROC-AUC|AP|BA|F1|低Recall|高Recall|','|---|---|---|---|---|---|---|---|---|---|---|']
    for r in metrics.to_dict('records'):
        vals=[f'{r[f]:.4f}' if pd.notna(r.get(f)) else '算出不可' for f in fields]
        lines.append('|'+ '|'.join([str(r['width']),str(r['fold']),r['model'],r['status'],*vals])+'|')
    lines+=['## 確認する出力',
      'full_exploration_rankings.csvは全期間の記述順位、fold_rankings.csvはモデル選定に実際に用いた学習側順位。selected_feature_definitions.csvは選定項目の式・分母・制約。full_histograms.csv/fold_histograms.csvは図の元になる全分布。',
      'comparison_to_ABCD.csvは保存済みA〜Dと同じ評価窓での差。A〜Dは再学習せず保存予測を再採点し元指標との一致を検査。C/Dが未学習ならその理由を残す。分散の小ささだけ、全期間順位の高さだけで分類への寄与を断定しない。',
      '## 制約',
      'Fold 1は学習側単一クラスで学習不能。20窓の検証高群は少ない。APは高段位を陽性とするAverage Precision。単一クラス評価のROC/AP/BA、定義不能の再現率等はNaN。',
      '探索全期間は過去にも分析済みであり、この設計自体も探索的。学習側選定でも完全に独立した最終性能とは呼べない。最終評価期間は使っていない。',
      '同一人の段位期と時期が交絡。特徴量の小分母・局内依存・欠損パターンによりSDが変化し得る。適合基準を満たしても測定妥当性や因果効果は保証されない。',
      '同一時間帯内順序と全履歴は未確認。窓内元対局の重複は避けても時系列依存は残る。10と20で対象窓構成が異なることに注意。全期間で最も良い特徴量/設定を事後的に最適と断定しない。']
    (out/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
