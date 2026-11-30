"""Wrap immutable replay with private callbacks; never patch shared module globals."""
import types,gzip,xml.etree.ElementTree as ET
from urllib.parse import unquote
from dataclasses import asdict,is_dataclass
from collections import Counter
from features_100 import extract as original
from features_100.options import Options,Unknown
from features_100.calls import key
from definitions_ext import IDS,DIFF,VERSION
from measure_ext import measure,call_measure,after_call,zero

def serial(v):
 if is_dataclass(v):return serial(asdict(v))
 if isinstance(v,dict):return {k:serial(x) for k,x in v.items() if k!='previous'}
 if isinstance(v,set):return sorted(v)
 if isinstance(v,(list,tuple)):return [serial(x) for x in v]
 return v

def empty():return dict(sum=0.,sum_sq=0.,n=0,other=0)
def new_counter(f):return dict(components={k:empty() for k in (('a','b') if f in DIFF else ('main',))},unknown=0,excluded=0,censored=0,no_opportunity=0,reasons={})
def add(counter,row):
 status=row['status']
 if status!='ok':
  counter[status]+=1;reason=row.get('reason',status);counter['reasons'][reason]=counter['reasons'].get(reason,0)+1
 for c,data in row['components'].items():
  for k,v in data.items():counter['components'][c][k]+=v

def value(f,c):
 import math
 if c['unknown']:return None
 v=c['components']
 if f in DIFF:
  return v['a']['sum']/v['a']['n']-v['b']['sum']/v['b']['n'] if v['a']['n'] and v['b']['n'] else None
 z=v['main'];n=z['n']
 if not n:return None
 return math.sqrt(max(0.,z['sum_sq']/n-(z['sum']/n)**2)) if f=='N04' else z['sum']/n

def extract(xml,player,seat=None,dan=None,game_id='',trace=False):
 if xml[:2]==b'\x1f\x8b':xml=gzip.decompress(xml)
 root=ET.fromstring(xml);un=next(e for e in root if e.tag=='UN' and 'dan' in e.attrib)
 names=[unquote(un.get(f'n{i}','')) for i in range(4)]
 if names.count(player)!=1:raise ValueError('target absent/ambiguous')
 who=names.index(player);metadata=[];draws=0;round_no=0
 # Public event positions only. No hidden tile suffix or terminal data is read.
 for idx,e in enumerate(root):
  if e.tag=='INIT':draws=0;round_no+=1
  if len(e.tag)>1 and e.tag[0].upper()=='TUVW'[who] and e.tag[1:].isdigit():draws+=1
  if len(e.tag)>1 and e.tag[0].upper()=='DEFG'[who] and e.tag[1:].isdigit():metadata.append(dict(event=idx,round=round_no,own_draws=draws))
 counters={f:new_counter(f) for f in (*IDS,'M01')};records=[];call_records=[];pending=None;own_index=0
 class HookOptions(Options):
  def history(self):return None
  def details(self):return {} # Detailed extension trace emitted below, not all legacy/Z calculations.
  def __init__(self,s):
   nonlocal own_index,pending
   super().__init__(s);info=metadata[own_index];own_index+=1
   results={f:measure(f,self,info['own_draws']) for f in IDS if f not in ('N13','N14','N15')}
   post_detail=None
   if pending is not None:
    state,legal=pending;pending=None
    if sorted(s['hand'])!=sorted(state['hand']) or s['drawn'] is not None or 'kan_since_previous_own_discard' in s['excluded']:
     results['N15']=zero('excluded','post_call_intervening_kan_or_action')
    else:
     o=Options(dict(s));o.D=legal;results['N15']=after_call(o)
     if trace:post_detail=dict(legal=sorted(legal),S=o.__dict__.get('S'),U=o.__dict__.get('U'))
   else:results['N15']=zero('excluded','not_immediate_chi_pon_discard')
   for f,v in results.items():add(counters[f],v)
   if trace:
    detail={}
    for k in ('S','U','V','_ext_dom_False','_ext_dom_True'):
     if k in self.__dict__:detail[k]=serial(self.__dict__[k])
    records.append(dict(**info,state=serial(s),legal=sorted(self.D),candidate_values=detail,post_call=serial(post_detail),features=results))
 def call(s,t,giver,response,meld=None):
  nonlocal pending
  results,choices=call_measure(s,t,giver,response,meld)
  for f,v in results.items():add(counters[f],v)
  if meld is not None and meld.kind in ('chi','pon'):
   # Use actual physical tiles (red/non-red copy choices), not representative form copies.
   if key(meld) not in choices:
    add(counters['N15'],zero('unknown','actual_call_legality_unverified'))
   else:
    h=list(s['hand'])
    for tile in meld.tiles:
     if tile!=t:h.remove(tile)
    forbidden=choices[key(meld)]['forbidden'];legal={v for v in h if v//4 not in forbidden}
    if not legal:raise ValueError('actual call has no legal immediate discard')
    pending=(dict(s,hand=h,melds=(*s['melds'],meld)),legal)
  if trace:call_records.append(dict(state=serial(s),offered=t,giver=giver,response=response,actual_meld=serial(meld),features=results,legal_forms={k:dict(kind=v['meld'].kind,legal=sorted(v['options'].D) if v['options'] else [],best_shanten=v['options'].Smin if v['options'] and 'S' in v['options'].__dict__ else None) for k,v in choices.items()}))
  return {},{}
 g=dict(original.extract.__globals__);g.update(Options=HookOptions,CATALOG={},IMPLEMENTED=(),DEFERRED={},PARENTS=(),measure_call=call)
 fn=types.FunctionType(original.extract.__code__,g,'extensions_replay',original.extract.__defaults__,original.extract.__closure__)
 r=fn(xml,player,seat,dan,game_id,trace)
 if trace:
  if len(call_records)!=len(r['call_observations']):raise ValueError('call trace alignment failure')
  for a,b in zip(call_records,r['call_observations']):a.update(event=b['event'],round=b['round'],response_event=b['response_event'])
 if own_index!=len(metadata):raise ValueError('discard metadata alignment failure')
 if pending is not None:add(counters['N15'],zero('censored','round_end_before_post_call_discard'))
 for f,c in counters.items():
  c['value']=value(f,c);c['status']='unknown' if c['unknown'] else 'ok' if c['value'] is not None else 'no_opportunity'
 return dict(version=VERSION,game_id=game_id,player=player,seat=r['seat'],dan=r['dan'],audit=r['audit'],features=counters,trace=records,call_observations=call_records,order_verified=False,full_history_confirmed=False)
