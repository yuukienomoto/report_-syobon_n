# 八段の扱いによる F/G の感度分析

[Colab で開く](https://colab.research.google.com/github/yuukienomoto/report_-syobon_n/blob/sensitivity-fg-eight-dan/research_v2/sensitivity_fg/sensitivity_fg.ipynb)。正例は各条件の高段位群。全条件とも予測確率0.5以上を高段位とする。

| 条件 | 低段位群 | 高段位群 |
|---|---|---|
| baseline | 七段以下（コード16以下） | 九段以上（18以上）。八段を除外 |
| eight_low | 八段以下（17以下） | 九段以上（18以上） |
| eight_high | 七段以下（16以下） | 八段以上（17以上） |

**対象と境界**　モデルAの[八段感度分析](https://github.com/yuukienomoto/report_-syobon_n/blob/cfcc35be5c24af7d783646a869d88f22848d716e/research_v2/rank_threshold_sensitivity/rank_threshold_sensitivity.ipynb)を踏まえ、[外部評価で固定した F100・F118・G2 top10](https://github.com/yuukienomoto/report_-syobon_n/tree/616e7c8054e18da25996180f0d56930b850cc035/research_v2/external_fg)を主比較に使う。補助比較は既存E top10（重みなし）。Eは基礎100列を学習側全体で順位付けし、保存済みのEブースター、採用列、検証予測と照合する。しょぼんｎだけで学習し、探索末尾は2024年7月1日02時とする。公開ZIPの目録を時刻順に並べ、先頭1,500対局の境界までと探索末尾より後は、しょぼんｎの対局本文を一切展開しない。元の探索登録と同様、ウルトラ立直の有効配布エントリとの共通IDを除外する。内部では従来の卓種構成を維持する。

**外部の選定**　四人打ち天鳳位のあまあん（n27）と☆孫燕姿☆（n28）を、先行17人との照合と、GO=169で両群が残ることに基づき評価前に固定した。あまあんは前回と同じ対象であり、今回は探索的な再分析である。両人とも鳳凰卓四人打ち東南・喰あり赤ありに限定する。32公開ZIPに重複掲載された対局は外部から除き、しょぼんｎと両外部プレイヤーの窓の間に同一IDがないことを検査する。[天鳳公式一覧](https://cdn.tenhou.net/ranking.html)

**再計算**　元の時系列上で、同じ群に属する連続10対局の非重複窓を固定版の関数で作り直す。除外対局の両側は接続せず、同じ時間帯を窓境界で分断しない。元の窓に完全一致する内部入力は過去の値・機会数を再利用する。新しい窓は本人の牌譜から90＋10＋18項目を抽出し、計数・モーメントを合算する。元の各群1窓でも再抽出値を照合する。未知や機会なしは既定の欠損規則に従う。元のFoldの学習末尾・検証末尾を固定し、学習側の両群がある場合だけ、元の無重みLightGBMを学習する。使用列、G2の適格条件と順位、定数・全欠損列の処理は各Foldの学習データだけから決まる。

**比較単位**　`all` は各条件で新しく組んだ全評価窓。`common_three` は3条件にわたり10個の元対局IDの集合と正解ラベルが両方一致する窓。`common_base_eight_low` と `common_base_eight_high` は従来条件との2条件共通集合である。予測は同じ条件・Foldで学習したモデルをそのまま使う。空集合、評価側単一クラス、学習側単一クラス、使用可能な特徴量がない場合は状態と件数を出し、性能値は欠測とする。APは正例の割合にも依存する。同じ被験者を複数Foldで評価している点、段位と時期の関連、外部と内部の卓種構成差を考慮する。

## 実行

1. [前回と同じ6 ZIPの配置表](../external_fg/README.md)に従い、展開せずにDriveの `MyDrive/卒論/FG外部評価/inputs` に置く。前回の外部予測ファイルは入力に使わない。
2. ノートブックを上から実行する。公開ZIPは自動取得する。すでに手元にある公開ZIPは同じ親の `public/` に天鳳の公式ファイル名または `n番号.zip` の形で置ける。既定の非公開作業先は `MyDrive/卒論/八段感度分析/work`。再開時は同じ場所を指定する。
3. `population.csv` は条件別群別の適格対局数・窓数、`metrics.csv` は全評価行、`composition.csv` は卓種別の対局数と群別の八段のみ・混合窓数、`dates.csv` は群別の期間・対局数・学習末尾との位置関係、`fitted_columns.csv` は学習件数・使用列・スキップ理由を含む。個別の検算用予測・対局キャッシュは私有の作業先にだけ保存する。各指標行の `all_selected_missing` は、選択列がすべて欠損だった評価窓数。列と計数の存在を検査した後、元のLightGBMの欠損分岐を適用する。個々の抽出結果、対象別行列、完了済みFoldの指標・予測を再利用できる。Foldの再開時には入力・コードの署名と各CSVのチェックサムを検査する。composition.csvの群別窓数は同じ群の卓種ごとに繰り返されるため、卓種間で合計しない。

端末でもPython 3.12、LightGBM 4.6.0、NumPy 2.2.6、pandas 2.2.3、scikit-learn 1.6.1を使い、リポジトリ直下で実行できる。

```bash
python -m unittest discover -s research_v2/sensitivity_fg -p test_sensitivity.py -v
python research_v2/sensitivity_fg/run_sensitivity.py \
  --inputs /private/inputs --archives /private/public --work /private/work --workers 2
```
