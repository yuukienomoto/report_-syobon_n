"""Read-only, exploration-only measurement audit; never writes extraction caches."""
import json,types,copy,zipfile,time
from pathlib import Path
import pandas as pd
from oracle import TARGETS,DISCARDS,CALLS,discard,calls
from core import SelectedOptions,DEFINITIONS,measure as additional_measure
from features_100 import extract as replay
from features_100.rules import measure as base_measure
from features_100.calls import measure_call
from mahjong_research.tenhou import Meld

def serial(v):
    if isinstance(v,Meld):return dict(kind=v.kind,tiles=list(v.tiles),called=v.called,from_seat=v.from_seat,added=v.added)
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(set,tuple,list)):return [serial(x) for x in v]
    return v

def measure(f,o):return additional_measure(f,o) if f in DEFINITIONS else base_measure(f,o)

def compare(observed,expected,context):
    rows=[]
    for f,v in expected.items():
        b=observed.get(f)
        if b is None:continue
        status='unverified' if b.get('status') in ('unknown','censored') else 'match'
        if status=='match' and any(b.get(k)!=v[k] for k in ('numerator','denominator','other')):status='mismatch'
        rows.append(dict(**context,feature=f,audit_status=status,recorded_status=b.get('status'),
                         expected=json.dumps(v),recorded=json.dumps(b,ensure_ascii=False)))
    return rows

def selected_extract(xml,player,seat,dan,game_id):
    """Private replay globals; retain the exact original production replay and definitions."""
    captured=[]
    def call(s,t,g,response,m=None):
        result,detail=measure_call(s,t,g,response,m)
        captured.append(dict(state=serial(copy.deepcopy(s)),offered=t,giver=g,response=response,
                             actual_meld=serial(m),observed={f:result[f] for f in CALLS}))
        return {f:result[f] for f in CALLS},detail
    g=dict(replay.extract.__globals__)
    g.update(Options=SelectedOptions,CATALOG=dict.fromkeys(TARGETS),IMPLEMENTED=TARGETS,DEFERRED={},PARENTS=(),measure=measure,measure_call=call)
    fn=types.FunctionType(replay.extract.__code__,g,'audit_extract',replay.extract.__defaults__,replay.extract.__closure__)
    result=fn(xml,player,seat,dan,game_id,True)
    if len(captured)!=len(result['call_observations']):raise ValueError('副露状態と記録の件数不一致')
    for s,r in zip(captured,result['call_observations']):
        s.update(round=r['round'],event=r['event'])
    return result,captured

def audit_trace(result,game_id,call_states=(),cap=2):
    """All own discard records, sampled independent call calculations, bounded review cards."""
    rows=[];cards=[];counts={};coverage=[]
    for tr in result['trace']:
        context=dict(game_id=game_id,round=tr['round'],event=tr['event'],source='discard')
        try:
            expected,detail=discard(tr['state'])
            rows.extend(compare(tr['features'],expected,context))
            selected=[f for f,v in expected.items() if v['denominator'] and counts.get(f,0)<cap and f in tr['features']]
            if selected:
                cards.append(dict(**context,features=selected,state=tr['state'],independent=detail,expected={f:expected[f] for f in selected},recorded={f:tr['features'][f] for f in selected}))
                for f in selected:counts[f]=counts.get(f,0)+1
        except ValueError as e:
            rows.append(dict(**context,feature='ALL_DISCARD',audit_status='unverified',reason=str(e)))
    call_seen={}
    for j,tr in enumerate(call_states):
        # Include opportunities, third choices, zero-denominator and censored examples.
        chosen=[]
        for f,v in tr['observed'].items():
            key=(f,v['status'],bool(v.get('denominator')),bool(v.get('other')))
            if call_seen.get(key,0)<cap:chosen.append(f);call_seen[key]=call_seen.get(key,0)+1
        if not chosen:continue
        context=dict(game_id=game_id,round=tr['round'],event=tr['event'],source='call')
        try:
            expected,detail=calls(tr['state'],tr['offered'],tr['giver'],tr['response'],tr['actual_meld'])
            rows.extend(compare({f:tr['observed'][f] for f in chosen},expected,context))
            cards.append(dict(context|tr,features=chosen,independent=detail,expected={f:expected[f] for f in chosen}))
        except ValueError as e:rows.append(dict(**context,feature='ALL_CALL',audit_status='unverified',reason=str(e)))
    for f in TARGETS:
        v=result['features'].get(f,{})
        coverage.append(dict(game_id=game_id,feature=f,**{k:v.get(k) for k in ('numerator','denominator','unknown','censored','other','status','value')}))
    return rows,cards,coverage

def guard_ids(ids,allowed):
    if not ids or len(ids)>20 or len(ids)!=len(set(ids)) or not set(ids)<=set(allowed):raise ValueError('探索外・重複ID・対象0または20件超。処理を停止')

def run(c,additions,quality,output,ids=None):
    from workflow import prepare
    from decision_features.pipeline import checked_xml
    from mahjong_research.inputs import new_run,sha256
    d,cutoff,shared,target,old,plan,sig=prepare(c)
    member=pd.read_csv(Path(quality)/'membership.csv');one=member[member.width.eq(1)]
    allowed=[json.loads(x)[0] for x in one.ids]
    if len(allowed)!=4119 or len(set(allowed))!=4119 or set(allowed)!=set(target.game_id):raise ValueError('探索ID台帳不一致')
    new=pd.read_csv(Path(additions)/'counters.csv').set_index('game_id')
    marker=json.loads((Path(additions)/'complete.json').read_text(encoding='utf8'))
    if marker['sha256']!=sha256(Path(additions)/'counters.csv') or set(new.index)!=set(allowed) or not new.index.is_unique:raise ValueError('追加CSVのハッシュ/ID不一致')
    if ids is None:
        ids=[]
        for _,g in target.sort_values(['hour','game_id']).groupby('target_label'):
            ids.extend(g.iloc[[0,len(g)//2,len(g)-1]].game_id)
    guard_ids(ids,allowed);rows=[];cards=[];coverage=[];matches=[]
    out=new_run(Path(output));Path(out/'selected_games.csv').write_text(target[target.game_id.isin(ids)].to_csv(index=False),encoding='utf-8-sig')
    with zipfile.ZipFile(c.get('zip_override') or plan['zip_path']) as z:
        for i,r in enumerate(target.set_index('game_id').loc[ids].reset_index().itertuples(),1):
            t=time.perf_counter();result,captured=selected_extract(checked_xml(z,r),c['player'],r.seat,r.dan,r.game_id)
            rr,cc,vv=audit_trace(result,r.game_id,captured);rows+=rr;cards+=cc;coverage+=vv
            for f in TARGETS:
                saved=(new if f in DEFINITIONS else old).loc[r.game_id]
                for k in ('numerator','denominator','other','unknown','censored','status','value'):
                    a=result['features'][f][k];b=saved[f+'__'+k]
                    ok=(pd.isna(a) and pd.isna(b)) or a==b
                    matches.append(dict(game_id=r.game_id,feature=f,field=k,match=bool(ok),replay=a,saved=b))
            for name,items in [('independent_checks.csv',rows),('coverage.csv',coverage),('saved_counter_checks.csv',matches)]:pd.DataFrame(items).to_csv(out/name,index=False,encoding='utf-8-sig')
            (out/'review_cards.json').write_text(json.dumps(cards,ensure_ascii=False,indent=2),encoding='utf8')
            print(f'{i}/{len(ids)} {r.game_id} {time.perf_counter()-t:.1f}s',flush=True)
    summary=dict(games=len(ids),independent_mismatches=sum(r.get('audit_status')=='mismatch' for r in rows),saved_mismatches=sum(not r['match'] for r in matches),unverified=sum(r.get('audit_status')=='unverified' for r in rows),limitations='独立計算は記録された本人・公開状態を前提。状態復元全体の独立証明ではない。未観測・unknown・打切りは未検証。全履歴と時間帯内順序は未確認。')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print('保存先:',out,summary,flush=True)
    if summary['independent_mismatches'] or summary['saved_mismatches']:raise ValueError('不一致あり。結果を保持し採用確定を停止。定義やキャッシュを自動修正しません。')
    return out
