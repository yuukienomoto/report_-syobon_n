"""Separate resume cache; exploration IDs and XML hashes must match frozen ledger."""
import json,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from workflow import prepare
from data import load,read,require,sha
from mahjong_research.inputs import digest,write_json,write_csv,new_run
from decision_features.pipeline import checked_xml
from extract_ext import extract
from definitions_ext import catalog,IDS

def inputs(c):
 blocks,_,features,_,hours,receipt=load(c)
 d,cut,shared,target,old,plan,fixed=prepare(c['config'])
 require(len(target)==4119 and target.target_label.value_counts().to_dict()=={0.:3467,1.:652},'exploration population mismatch')
 require(not target.game_id.duplicated().any(),'duplicate game ID')
 code={n:sha(Path(__file__).parent/n) for n in ('definitions_ext.py','measure_ext.py','extract_ext.py')}
 signature=digest(dict(code=code,fixed=fixed,targets=target[['game_id','xml_sha256','seat','dan']].to_dict('records')))
 return blocks,features,hours,receipt,target,old,plan,signature

def check_parent(result,row):
 m=result['features']['M01'];a=m['components']['main']
 for key,v in [('numerator',a['sum']),('denominator',a['n']),('other',a['other']),('unknown',m['unknown']),('censored',m['censored'])]:
  if v!=row['M01__'+key]:raise ValueError('M01 parent counter mismatch '+key)

def signature(c):return inputs(c)[-1]

def run(c,mode='pilot'):
 *_,target,old,plan,sig=inputs(c)
 if mode not in ('pilot','full'):raise ValueError('mode must be pilot/full')
 if mode=='full':
  pilot=Path(c.get('pilot_output','__missing_pilot__'));marker=json.loads((pilot/'complete.json').read_text(encoding='utf8'))
  require(marker['mode']=='pilot' and marker['signature']==sig and marker['checks_mismatch']==0,'同じ仕様のpilot監査が未完了/不一致。先に小規模検証を実行')
 if mode=='pilot':
  n=int(c.get('pilot_per_group',3));require(n>0,'pilot size must be positive')
  target=pd.concat([g.iloc[np.unique(np.linspace(0,len(g)-1,min(n,len(g)),dtype=int))] for _,g in target.groupby('target_label')]).sort_values(['hour','game_id'])
 out=new_run(Path(c['output'])/mode);cache=Path(c['output'])/'cache'/sig;cache.mkdir(parents=True,exist_ok=True)
 write_json(out/'settings.json',c);write_csv(out/'selected_games.csv',target[['game_id','file_id','hour','dan','seat','target_label']]);write_csv(out/'definitions.csv',pd.DataFrame(catalog()))
 archive=c.get('zip_override') or plan['zip_path']
 if not Path(archive).is_file():raise FileNotFoundError('必要な既存牌譜ZIP: '+str(archive)+'。zip_overrideで保存先を指定')
 audit=[];counters=[];independent=[];started=time.perf_counter()
 print(f'{mode}: {len(target)}対局。既存100項目は再抽出しない。キャッシュ: {cache}',flush=True)
 with zipfile.ZipFile(archive) as z:
  require(len(z.namelist())==len(set(z.namelist())),'duplicate ZIP member')
  for i,r in enumerate(target.itertuples(),1):
   identity=dict(game_id=r.game_id,xml_sha256=r.xml_sha256,seat=int(r.seat),dan=int(r.dan),player=c['config']['player'],file_id=r.file_id)
   key=digest(identity);p=cache/key[:2]/(key+'.json');t=time.perf_counter();reused=False
   try:
    if p.exists():
     packet=json.loads(p.read_text(encoding='utf8'));require(packet['signature']==sig and packet['checksum']==digest(packet['payload']) and packet['payload']['identity']==identity,'cache signature/identity failure')
     result=packet['payload']['result'];reused=True
    # Pilot regenerates only selected games if detailed state was not cached.
    if not reused or mode=='pilot':result=extract(checked_xml(z,r),c['config']['player'],r.seat,r.dan,r.game_id,mode=='pilot')
    check_parent(result,old.loc[r.game_id])
    compact={k:v for k,v in result.items() if k not in ('trace','call_observations')}
    if reused:require(packet['payload']['result']==compact,'recomputed pilot disagrees with immutable cache')
    if not reused:
     p.parent.mkdir(parents=True,exist_ok=True);lock=p.with_suffix('.lock');lock.mkdir()
     try:
      require(not p.exists(),'concurrent cache write');payload=dict(identity=identity,result=compact);write_json(p,dict(signature=sig,checksum=digest(payload),payload=payload))
     finally:lock.rmdir()
    if mode=='pilot':
     write_json(out/'traces'/(key+'.json'),dict(identity=identity,result=result))
     from audit_ext import compare_trace
     checks=compare_trace(result)
     for v in checks:v['game_id']=r.game_id
     independent+=checks
     write_csv(out/'independent_checks.csv',pd.DataFrame(independent))
     require(not any(v['status']=='mismatch' for v in checks),'独立照合不一致。全件に進まず確認')
    for f,v in result['features'].items():
     for part,q in v['components'].items():counters.append(dict(game_id=r.game_id,feature=f,component=part,**q,unknown=v['unknown'],excluded=v['excluded'],censored=v['censored'],no_opportunity=v['no_opportunity'],status=v['status'],value=v['value'],reasons=json.dumps(v['reasons'],ensure_ascii=False)))
    audit.append(dict(game_id=r.game_id,status='ok',reused=reused,trace_replayed=mode=='pilot',seconds=time.perf_counter()-t,parent_M01_match=True))
   except Exception as e:
    audit.append(dict(game_id=r.game_id,status='error',error=str(e),seconds=time.perf_counter()-t));write_csv(out/'audit.csv',pd.DataFrame(audit));raise
   if i%50==0:write_csv(out/'audit.csv',pd.DataFrame(audit))
   print(f'{i}/{len(target)} cache={reused} {time.perf_counter()-t:.2f}s',flush=True)
 write_csv(out/'audit.csv',pd.DataFrame(audit));write_csv(out/'counters.csv',pd.DataFrame(counters))
 checks=pd.DataFrame(independent);summary=[]
 for f in IDS:
  z=pd.DataFrame(counters);z=z[z.feature.eq(f)]
  for part,g in z.groupby('component'):
   matched=int(((checks.feature==f)&checks.status.eq('match')&checks.get('observed_components',pd.Series('',index=checks.index)).fillna('').map(lambda s:part in s.split(','))).sum()) if len(checks) else 0
   summary.append(dict(feature=f,component=part,total_sum=g['sum'].sum(),opportunities=g.n.sum(),zero_games=int(g.n.eq(0).sum()),unknown_games=int(g.unknown.gt(0).sum()),censored_events=g.censored.sum(),independently_matched_opportunities=matched,verification='pilotで非ゼロ機会照合' if matched else '未検証（独立非ゼロ照合なし）'))
 write_csv(out/'feature_audit.csv',pd.DataFrame(summary))
 fresh=[v['seconds'] for v in audit if not v['reused']]
 write_json(out/'complete.json',dict(signature=sig,mode=mode,games=len(target),counters_sha256=sha(out/'counters.csv'),elapsed=time.perf_counter()-started,extrapolated_hours=float(np.mean(fresh)*4119/3600) if fresh else None,timing_note='pilotは詳細トレースと独立計算を含む上側目安。未実測速度を保証しない。',checks_mismatch=sum(v['status']=='mismatch' for v in independent),checks_unverified=sum(v['status']=='unverified' for v in independent)))
 print('保存先:',out,flush=True);return out
