# 探索期間だけの90/100特徴量・LightGBM比較

`exploration_models.ipynb` のM1→M2→M3→M4→M5を実行。実牌譜再抽出なし。A6と旧・追加カウンタ、窓構成、R5完了監査を照合してから開始する。全CSVはfloat_precision='round_trip'で読む。既存ソース・キャッシュ・Notebookは変更しない。

## 入力と出力

M3に既定パスを設定済み：

- C5：`卒論/research_v2_runs/20261105T071722Z_5da6c9ad`
- 旧90全件：`卒論/research_v2_features_100_fast/20261126T100602Z_994332bc`
- 追加10：`卒論/research_v2_exploration_additions/full/20261127T020204Z_44a6bd74`
- A6：`卒論/research_v2_exploration_additions/quality/20261129T023210Z_de1f4d78`
- R5：`卒論/research_v2_final_measurement_audit/20261129T073045Z_c477219d`
- 新規出力：`卒論/research_v2_exploration_models/<日時_UUID>/`

model_metrics.csv、fold_audit.csv、fold_membership.csv、inner_fold_audit.csv、feature_selection.csv、selected_features.csv、predictions.csv、model_comparison.csv、feature_importance.csv、shap/、models/、図PNG、report_ja.md。各外側foldの終了時に保存。中断後は保存済みfoldの結果を確認できるが、自動再開は今回未実装で再実行は新しい出力先になる。元キャッシュは不変。

## 比較条件

|モデル|候補と選択|
|---|---|
|A|既存90特徴量すべて|
|B|既存90＋追加10（割合98・量的2）|
|C|R5で非ゼロ機会を独立照合できた項目を候補とし、外側学習内の両群それぞれ有効>=10窓、欠損<=20%、機会数中央値>=10、全学習側で非定数|
|D|外側学習期間を内側拡大型2分割。内側検証での5窓ブロックPermutation AUC低下量の平均が正の項目から上位最大20|
|Majority|学習側多数派を常に予測。引き分けは低段位|

Cは過去のSMD・p値・全期間の採用候補一覧を選択に使わない。R5による候補制限は測定証拠の有無を示すだけで、実牌譜全件の正しさを保証しない。Cの被覆閾値は今回固定した運用基準で、普遍的な品質境界ではない。Dの内側有効foldが1つだけの場合も記録し、不安定な選択と解釈する。選択不能時はスキップする。

パラメータは全モデル共通・固定（200木、深さ3、葉7、min_child_samples20、学習率.03、L2=5）。探索・早期停止・閾値最適化は行わない。欠損はLightGBMのNaN処理を使い、0補完しない。元の計数・機会数・段位・時刻・ID・statusは予測入力にしない。相関・有意差に基づく除外なし。

## 時系列評価

探索4119対局の観測時間帯を4区間へ等分割し、前方へ学習を拡大する3fold。時刻境界を10/20窓で共通化し、境界をまたぐ窓を除外。既存窓そのものは再構成しない。これは今回の探索期間用の分割であり、以前の全期間評価foldと同一ではない。

学習内選択・モデル学習に外側検証を渡さない。Dは内側検証で選択するが、同じ内側性能は最終性能として使わない。外側Permutation/SHAPは事後の説明のみで選択へ戻さない。

保存済みA6の台帳だけを用いた成立条件の確認（実データモデル学習は未実施）：

|幅|Fold|学習 低/高|検証 低/高|備考|
|---|---|---|---|---|
|10|1|100/0|56/38|学習不能|
|10|2|157/38|85/10|評価可能|
|10|3|242/48|81/12|評価可能|
|20|1|50/0|28/17|学習不能|
|20|2|79/17|42/5|高群5窓に注意|
|20|3|122/22|39/6|高群6窓に注意|

既定境界は2014-02-21 01:00、2017-08-03 22:00、2022-03-29 00:00。終端は探索対象最終観測時刻2024-06-30 21:00（探索上限2024-07-01 02:00以下）。同一時間帯内の順序と全履歴は未確認。

## 指標と説明

ROC-AUC、PR-AUC（Average Precision、高段位陽性）、BA、Accuracy、F1、Precision、両クラスRecall、混同行列、予測確率・ほぼ定数予測を保存する。単一クラス評価のROC/AP/BAはNaN。多数派ベースラインも同じ評価窓。学習単一クラスはLightGBMを学習しない。

gain、5窓ブロックPermutation、LightGBMネイティブTreeSHAPを使用。SHAPはraw log-odds尺度で、期待値込みの加算性をテストする。特別なshapパッケージや新しいモデルは不要。符号付き寄与はshap/、対応する特徴量値は同名_values.csv。重要度の図はfold平均を示すが、モデルごとの選択集合・有効fold数が異なることに注意。

参照： [LightGBM pred_contrib](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Booster.html)、[Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)。

## 解釈上の制約

探索期間は以前から分析しており、今回のCVも独立した最終評価ではない。R5監査対象自体が過去の探索結果に影響されている。段位期と時期・対戦環境の交絡、一人だけのデータ、少ない高群窓を考慮する。純粋な実力差・因果効果や他プレイヤーへの一般化を主張しない。性能が低い場合も重要度のみを強弱の根拠にしない。評価期間は今回スコア算出せず温存する。

## 確認状況

合成データで学習、内側選択、同一評価窓、SHAP加算性、図表/CSV/モデル保存をテスト。実データではA6の窓と元計数の整合性・時系列分割のクラス数だけを読取確認。R5最新成果物はDrive上のためColabで確認する。未実施のモデル性能は記載していない。
