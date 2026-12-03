# モデルF・G：探索期間内の時系列分類

新規フォルダだけに実装。既存ソース、100＋18計数、モデルA〜E、過去の出力は変更しない。最終評価1883対局や他プレイヤーは分析せず、元牌譜を再解析しない。

## モデル

F100（既存100）、F18（追加18）、F118（全118）をそれぞれ重みなし/balancedで比較。追加効果の主比較は同じfold・同じ列除外規則のF118−F100。

G1/G2/G3は118項目から学習側だけで上位5/10/20を選定（主設定10）。各群有効10窓以上、欠損<=30%、機会中央値>=5。差分項目の機会数はmin(n_a,n_b)とし、両分母も保存。分離スコアは絶対平均差/max(群別SD)。群別SDがともに0なら同値は0、異値は∞というモデルE仕様を維持する。

- G1：基本分離スコア順。
- G2：基本スコア×方向一致率×評価可能期間数/3。評価可能2期間以上。
- G3：評価可能2期間以上かつ全評価可能期間が全体差の方向と一致。基本スコア順。

学習内の観測時間帯を3等分し、境界を跨ぐ窓は時期別判定からだけ除外する。外側学習・評価窓は変更しない。各時期で各群5有効窓未満は判定不能。期間差または学習全体差が0/未定義の場合も、方向がないため判定不能とする。方向一致率の分母は評価可能期間数。G2の一致0のときは∞×0も0と定義し、0を理由に追加除外はしない。期間を都合よく組み直したり基準を緩めたりしない。

全方式で学習側全欠損/非欠損値一定の列を除く（欠損の有無もその列から利用しない）。Gでは上位k選定後に行い下位候補で補充しない。eligible_count、selected_count、usable_features、actual_featuresと除外理由を記録する。学習不能時のactual_featuresは0。

LightGBMは旧版固定：200本、num_leaves=7、max_depth=3、min_child_samples=20、learning_rate=.03、reg_lambda=5、seed=20261129、1 CPU。NaNはネイティブ処理。balanced重みは学習データのみから計算。閾値は0.5、チューニングなし。相関・p値・重要度による除外なし。

## 入力監査

旧 `data.load` / `pipeline_ext.inputs` によりC5・90計数・追加10計数・A6窓・R5の整合性を維持する。18の固定抽出署名、対局別モーメント・条件別計数、分析出力のハッシュを確認し、元計数から118窓値を再集計して保存済みCSVと比較する。N04を対局SD平均、差分を対局差平均に置き換えない。

旧A〜Dの元対局ID・窓ID・群・時間境界、Eの時間境界・各群窓数・予測窓、双方の入力ハッシュ・モデル固定設定・保存予測と指標を検査する。全期間ランキングは読み込まず選定に使用しない。元キャッシュの全台帳を整合性確認で参照するが、計算対象窓・モデル・統計は探索4119対局だけである。

現在の保存済み窓台帳で確認したクラス構成は `existing_training_period_counts.csv`。10/20対局ともFold2/3は2期間で各群5窓以上を満たせる。ただし20対局・Fold3の最後の期間の高群は5窓だけで、欠損があれば判定不能になる。これは特徴量別の成立やモデル性能の確認ではない。

## Colab FG1〜FG5

1. FG1：Drive・固定高速版、既存回帰テスト。
2. FG2：固定の入力処理・モデルE選定・18集計・新F/Gコードを取得、依存ライブラリと合成テスト。合成モデルの値は研究結果ではない。
3. FG3：入力パスを確認。指定された18抽出、118分析、E結果は設定済み。旧A〜Dの保存先とbaseline_dirも確認する。ZIPは不要。
4. FG4：入力整合性監査→全設定のfold別比較→gain/PI/SHAP→比較表・図・日本語レポート。モデルごとの進捗・秒数を表示。同一foldで特徴量セットと重みが同じなら学習・解釈計算を再利用。
5. FG5：モデル指標、選定不能理由、時期別窓数、比較図、レポートを確認。

出力：`卒論/research_v2_models_fg/<UTC日時_UUID>/`。各モデル完了時に途中CSVを保存する。中断後の自動再開は実装していない。再実行は別フォルダを作り、既存結果を上書きしない。SHAP/図を含む実データ処理時間は未測定。

## 出力

- `input_audit.json`：元データ/署名/保存予測の整合性、`component_opportunities.csv`：新18の条件別機会。
- `fold_audit.csv`, `fold_membership.csv`：外側時刻境界・群数・元対局。
- `model_metrics.csv`, `comparison_A_to_G.csv`, `paired_differences.csv`, `fold2_fold3_comparison.csv`：個別foldの全指標と対照差。平均値のみで判定しない。
- `predictions.csv`, `probability_diagnostics.csv`, `confusion_matrices.csv`, `figures/`：予測分布、件数/群内割合の混同行列、性能一覧。
- `selection_statistics.csv`, `training_period_statistics.csv`, `training_period_audit.csv`, `training_histograms.csv`：学習側の群別平均/分散/SD/重複、分離スコア、各時期の差と評価可能性。
- `selected_features.csv`, `selected_feature_definitions.csv`, `removed_training_columns.csv`, `selection_frequency.csv`：選定理由・日本語定義・実利用。頻度の分母は学習成立fold数。全fold不成立は未定義。
- `feature_importance.csv`, `shap/`, `models/`：gain、評価側の5窓ブロックPermutation Importance（3反復）、LightGBM内蔵TreeSHAP、Summary/上位3項目Dependence Plot、保存モデルと列順。
- `timings.csv`, `protocol.json`, `report_ja.md`, `complete.json`。

## 解釈

SHAPはraw log-odds寄与で加算性を検査。PIは評価AUCが定義可能な場合のみ計算する。説明図の上位項目は評価側mean|SHAP|順で、選定には戻さない。単一クラス評価のAUC/AP/BA等はNaN。Fold1の学習単一クラスはスキップするが、全件低群予測AllLowは別途採点する。

低性能モデルの重要度を強弱の違いの一般的証拠としない。Gの成立不足は、群構成・機会不足の影響も受ける。時期/段位/対戦環境の交絡、同一人の成長過程、少数fold、局内/時間依存、履歴完全性・同時刻内順序の未確認は残る。過去に探索結果を見ているため、本比較も探索的。事後的に最良設定を選んでも独立した最終性能ではない。
