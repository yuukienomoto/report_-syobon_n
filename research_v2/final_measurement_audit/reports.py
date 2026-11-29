"""Re-read saved statistics; no fitting, extraction, or label selection."""
import json,zipfile,hashlib
from pathlib import Path
import pandas as pd
from oracle import TARGETS

NOTES={
 'M01':('採用候補（副露実牌譜照合待ち）','役牌が純手牌にちょうど2枚、ポン後の最良Sが見送りより改善。M04と対象が異なり完全な包含ではない。20窓の高段位有効数17に注意。'),
 'M03':('採用候補（副露実牌譜照合待ち）','直後合法打牌のいずれかで純手牌・固定副露がすべて中張牌。テンパイやS改善は不要。断么の和了保証ではない。'),
 'M04':('保留（M01との代表選択待ち）','門前から役牌ポン。S改善不要、同種3枚でも機会になりカンは第三選択。M01より広い場面だが門前限定。相関だけで削除しない。'),
 'M05':('保留（実牌譜・不確実性）','チー/ポン直後最良Sが見送りと等しく、その候補中の最大Uが見送りUより増加。95%CIは0を含み、副露照合も未了。'),
 'P02':('採用候補（条件付き記述指標）','単独他家成立リーチ、最良S=1、最良S非現物と現物を選べる打牌。実打牌前の手全体のS=1と混同しない。CIは0を含む。'),
 'P17':('保留（P02等との重複・不確実性）','現物は牌種数ではなく物理牌1枚。非現物最良Sと現物の選択。S=1は条件でない。CIは0を含む。'),
 'Q03':('参照のみ（門前版との代表選択）','無他家成立リーチ、Smin>=1、同S最良候補のU最大と表ドラ保持最大が競合。赤ドラ・裏ドラ・役点はVに含めない。'),
 'Q03_closed':('保留（親Q03と代表選択）','Q03に門前（暗槓可）の条件を追加。親子相関が高く、両方を独立根拠として採用しない。CIは0を含む。'),
 'Q04':('採用候補（資源指標として限定）','同Sの受入最大と公開河現物資源B最大が競合。Bは残存物理牌×他家河被覆の合計で、将来安全性やベタオリ能力ではない。CIは0を含む。'),
 'Q13':('保留（Q14と併記する感度指標）','同S最良候補の孤立字牌を切るか孤立数牌を切るか。Q14の役牌限定とは分母が異なる。強い負相関でも完全な補数ではない。'),
 'Q14':('採用候補（役牌保持の記述）','同S最良候補に孤立数牌と孤立役牌あり、数牌を切る率。第三候補を切る機会も分母に残るため二択の選好確率ではない。'),
 'Q15':('保留（Q13/14との重複・不確実性）','孤立非役牌風牌対孤立数牌。役牌・三元牌は対象外。分母は十分でも群差CIが0を含む。'),
 'Q22':('採用候補（色集中代理指標）','純手牌の最多色が一意で、同S他色枚数最少とU最大が競合。固定副露の色と字牌を最多色判定に入れない。混一色狙い・期待打点と同一視しない。'),
 'P01_late':('保留（機会構成と不確実性）','残り通常ツモ24以下。自己巡目の終盤ではない。テンパイ非現物と現物が選べる場面。CIは0を含む。'),
 'ukeire_loss_mean':('保留（量的補助指標）','無他家成立リーチ、実打牌が最良S候補でUに差があるときの最大U−実U。該当打牌数で除算。S悪化打牌を除く条件付き損失であり悪手量ではない。'),
 'safe_shape_cost_mean':('保留（量的補助指標）','単独他家リーチ、現物と非現物あり、実際に現物を選んだときの実S−最良S。現物選択に条件付けた量で全防御判断のコストではない。')}

def read(root,name):
    root=Path(root)
    if root.is_dir():return pd.read_csv(root/name)
    with zipfile.ZipFile(root) as z:
        names=[n for n in z.namelist() if n.endswith('/'+name) or n==name]
        if len(names)!=1:raise ValueError('CSV名不一意: '+name)
        return pd.read_csv(z.open(names[0]))

def summarize(stats,quality,out,catalog=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    decisions=read(stats,'feature_decisions.csv');chosen=decisions[decisions.decision.str.startswith('採用候補')].feature.tolist()
    expected={'M01','M03','M04','M05','P02','P17','Q03_closed','Q04','Q14','Q22'}
    if set(chosen)!=expected:raise ValueError('採用候補が想定と変化。対象を確認してください: '+str(chosen))
    member=read(quality,'membership.csv');one=member[member.width.eq(1)]
    if len(one)!=4119 or one.label.value_counts().to_dict()!={0:3467,1:652} or pd.to_datetime(member.hour).max()>pd.Timestamp('2024-07-01 02:00:00'):raise ValueError('探索範囲不一致')
    a=read(stats,'count_regression.csv');ci=read(stats,'multiplicity.csv')
    table=a.merge(ci,on='feature',validate='one_to_one',suffixes=('','_bootstrap'));table=table[table.feature.isin(TARGETS)].copy()
    table=table.merge(decisions,on='feature',validate='one_to_one');table['recommendation']=table.feature.map(lambda f:NOTES[f][0]);table['measurement_limit']=table.feature.map(lambda f:NOTES[f][1])
    table.to_csv(out/'recommendations.csv',index=False,encoding='utf-8-sig')
    for f in ['groups.csv','comparison.csv','periods.csv']:
        d=read(quality,f);d[d.feature.isin(TARGETS)&d.width.isin([10,20])].to_csv(out/f,index=False,encoding='utf-8-sig')
    cor=read(quality,'correlations.csv');pairs={frozenset(x) for x in [('M01','M04'),('Q13','Q14'),('Q03','Q03_closed')]}
    cor=cor[cor.width.isin([10,20])&cor.apply(lambda r:frozenset([r.a,r.b]) in pairs,axis=1)]
    cor.to_csv(out/'priority_correlations.csv',index=False,encoding='utf-8-sig')
    allcor=read(quality,'correlations.csv');allcor[allcor.width.isin([10,20])&allcor.a.isin(TARGETS)&allcor.b.isin(TARGETS)].to_csv(out/'candidate_correlations.csv',index=False,encoding='utf-8-sig')
    # Compare saved A6 summaries to the statistics stage's copied summaries; do not regenerate windows.
    x=read(stats,'window_comparison.csv');y=read(quality,'comparison.csv')
    pd.testing.assert_frame_equal(x.sort_values(['width','feature']).reset_index(drop=True),y.sort_values(['width','feature']).reset_index(drop=True),check_exact=False,rtol=1e-12,atol=1e-12)
    if catalog:
        c=pd.read_csv(catalog);c[c.feature_id.isin(TARGETS)].to_csv(out/'original_design_definitions.csv',index=False,encoding='utf-8-sig')
    lines=['# 最終選定に向けた監査（探索的・暫定）','保存済みCSVの探索4119対局（低3467・高652）のみ。新たな検定・モデル学習なし。統計段階とA6の窓比較CSVは一致。',
           '## 推奨案','採用候補は最終確定ではない。副露4項目は旧トレースの固定副露等が不足し、少数XMLの独立照合待ち。既存結果を削除する除外は提案しない。代表指標セットへの同時投入からの除外候補はQ03とQ03門前のいずれかだが、研究対象を門前に限定するかで選ぶ。',
           '|項目|機会数（低/高）|機会数重み付き群差 [95%CI]|BY q|推奨|','|---|---:|---:|---:|---|']
    for r in table.itertuples():lines.append(f'|{r.feature}|{r.low_opportunities:.0f}/{r.high_opportunities:.0f}|{r.difference:+.6f} [{r.ci_low:+.6f}, {r.ci_high:+.6f}]|{r.q_BY:.4f}|{r.recommendation}|')
    lines+=['','これらのCIは機会数重み付き対局カウンタの時間ブロック再標本化。10/20窓等重み平均のCIではない。全対象でBY補正後qは0.05を超える。差がない証明ではなく、確証的採用根拠にはできない。',
            '## 冗長性','|組|窓幅|群（0低/1高）|対数|Spearman|','|---|---:|---:|---:|---:|']
    for r in cor.itertuples():lines.append(f'|{r.a} / {r.b}|{r.width}|{r.label}|{r.n}|{r.spearman:+.4f}|')
    lines+=['M01/M04は「改善する役牌対子ポン」と「門前を開く役牌ポン」であり代替不能な場面もある。Q13/Q14は対象字牌と第三選択の違いから厳密な反転ではない。Q03/門前版は条件追加であり重複証拠に数えない。',
            '## 定義・解釈の留意点']
    for f in TARGETS:lines.append(f'- {f}: {NOTES[f][1]}')
    lines+=['## 測定と採否の未解決事項',
      '共通：自由打牌のみ。自己成立リーチ後・鳴き直後・カン介在等は固定抽出器の除外を継承。他家成立リーチなしはF0、単独はF1。現物は対象者自身の河。Sは形状で役・フリテンを保証しない。Uは本人手牌と既公開牌からの残りで他家私有牌や未来山を使わない。',
      '分母0はNaN。unknownを含む対局/窓は値を欠損とする固定仕様を保持するため、10窓より20窓でunknownの影響が増える。副露競合は見送りとせずcensored。第三選択は分母に残しotherで記録。',
      'M01/M05の高段位有効窓は10幅47、20幅17。機会総数だけで精度を判断しない。時期別表periods.csvの各群内前中後は同じ暦期間ではなく、段位と時間の効果分離には使えない。',
      'M01/M05の10窓欠損率は低13.89%・高21.67%で、保存表ではすべてunknown由来。分母不足ではない。M03/M04は10窓で両群欠損0%。M01だけを残してM04を落とすと測定可能な対象構成が変わる。',
      '時期別の実測例：Q04の群内前中後平均は低0.2791→0.3000→0.3394、高0.2555→0.2852→0.3166。全体群差約−0.0205に対し各群内の時期変化は約+0.06。時期効果を無視して固定した段位差と呼べない。P01終盤の高群は0.4980→0.4857→0.6879で期間構成への感度が大きい。',
      '全期間履歴の完全性・同一時間帯内順序は未確認。探索境界と評価期間温存を維持。群内分散が小さいだけ、SMDが大きいだけ、有意であるだけでは採用しない。',
      '照合不一致が見つかった場合は当該特徴量・対局・イベントを特定し、定義/実装/独立検証側のどれかを切り分ける。自動修正や再集計は行わない。']
    (out/'report_ja.md').write_text('\n\n'.join(lines),encoding='utf8')
    (out/'sources.json').write_text(json.dumps(dict(statistics=str(stats),quality=str(quality),exploration_end='2024-07-01 02:00:00',order_verified=False,full_history_confirmed=False),ensure_ascii=False,indent=2),encoding='utf8')
    return out
