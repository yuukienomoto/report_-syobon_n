"""Independent shape library + separately expressed event counting.

Conditional on recorded own/public state. Does not independently prove replay,
Tenhou rule profile, or use unobserved counterfactual choices as actual events.
"""
import math
from oracle import shape,dora,calls as independent_calls
from definitions_ext import IDS

def compare_trace(result):
 rows=[]
 def check(event,f,recorded,expected,details='independent recorded-state calculation'):
  actual={c:(v['sum'],v['n'],v['sum_sq'],v['other']) for c,v in recorded['components'].items()}
  expected={c:(v[0],v[1],v[0]**2,v[2] if len(v)>2 else 0) for c,v in expected.items()}
  if recorded['status'] in ('unknown','censored'):
   rows.append(dict(event=event,feature=f,status='unverified',reason=recorded['reason']));return
  ok=set(actual)==set(expected) and all(all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10) for a,b in zip(actual[c],v)) for c,v in expected.items())
  rows.append(dict(event=event,feature=f,status='match' if ok else 'mismatch',observed_opportunity=any(v[1]>0 for v in expected.values()),observed_components=','.join(c for c,v in expected.items() if v[1]>0),recorded=str(actual),expected=str(expected),reason=details))
 for row in result['trace']:
  s=row['state'];h=s['hand'];actual=s['discard'];d=set(h);opp=set(s['active'])-{s['seat']};r=s['rivers'];ex={f:{} for f in row['features']}
  try:
   vals={}
   if s['free'] or row.get('post_call'):
    for t in d:
     rest=h.copy();rest.remove(t);vals[t]=shape(rest,s['melds'],s['known'])
   if s['free']:
    sm=min(v[0] for v in vals.values());dm={t for t,v in vals.items() if v[0]==sm};safe={t for t in d if len(opp)==1 and t//4 in r[next(iter(opp))]}
    if not opp and actual in dm and len({vals[t][1] for t in dm})>1:
     mx=max(vals[t][1] for t in dm);loss=mx-vals[actual][1]
     for f,v in [('N01',loss/mx if mx else 0),('N02',int(loss>=3)),('N03',int(loss>=5)),('N04',loss)]:
      if f!='N01' or mx:ex[f]={'main':(v,1)}
     if sm in (1,2):ex['N06' if sm==1 else 'N07']={'main':(loss,1)}
    if not opp and len({v[0] for v in vals.values()})>1:ex['N05']={'main':(int(vals[actual][0]>sm),1)}
    if len(opp)==1:
     push=dm-safe
     if push and safe:
      comps={'N08':'a' if sm==0 else 'b' if sm>=2 else None,'N09':'b' if s['dealer'] in opp else 'a','N10':'a' if row['own_draws']<=6 else 'b' if row['own_draws']>=13 else None}
      p=s['points'];q=p[s['seat']];comps['N11']='a' if q==min(p) and p.count(q)==1 else 'b' if q==max(p) and p.count(q)==1 else None
      for f,c in comps.items():
       if c:ex[f]={c:(int(actual in push),1,int(actual not in push|safe))}
     ten={t for t,v in vals.items() if v[0]==0}-safe
     if ten and safe:
      w=max(vals[t][1] for t in ten);c='a' if w>=4 else 'b' if 1<=w<=2 else None
      if c:ex['N12']={c:(int(actual in ten),1,int(actual not in ten|safe))}
    if s['rules_verified'] and any(sum(v[0]==ss for v in vals.values())>=2 for ss in {v[0] for v in vals.values()}):
     axes={}
     for t in d:
      kept=[v for v in h if v!=t]+[v for m in s['melds'] for v in m['tiles']]
      axes[t]=[vals[t][1],sum(dora(v,s['indicators']) for v in kept),sum(v in (16,52,88) for v in kept) if s['red_enabled'] else 0]
     for f in ('N16','N17'):
      if f=='N17' and not opp:continue
      a={t:list(v) for t,v in axes.items()}
      if f=='N17':
       for t in d:
        for p in sorted(opp):a[t]+=[int(t//4 in r[p]),len({v//4 for v in h if v!=t and v//4 in r[p]})]
      dom=[t for t in d if t!=actual and vals[t][0]==vals[actual][0] and all(a[t][i]>=a[actual][i] for i in range(len(a[t]))) and a[t]!=a[actual]]
      ex[f]={'main':(int(bool(dom)),1)}
      if f=='N16' and dom:ex['N18']={'main':(max(vals[t][1] for t in dom)-vals[actual][1],1)}
   if row.get('post_call'):
    prior=[r for r in result['call_observations'] if r.get('actual_meld') and r.get('round')==row.get('round') and r.get('response_event',10**9)<row['event']]
    if not prior:raise ValueError('no preceding call record for independent N15 legality')
    call=max(prior,key=lambda r:r['response_event']);m=call['actual_meld'];called=call['offered'];before=call['state']['hand'].copy()
    for t in m['tiles']:
     if t!=called:before.remove(t)
    forbidden={called//4};ks=sorted(t//4 for t in m['tiles'])
    if m['kind']=='chi':
     if called//4==ks[0] and ks[-1]%9<8:forbidden.add(ks[-1]+1)
     if called//4==ks[-1] and ks[0]%9>0:forbidden.add(ks[0]-1)
    legal=[t for t in before if t//4 not in forbidden]
    if sorted(before)!=sorted(h) or set(legal)!=set(row['post_call']['legal']):rows.append(dict(event=row['event'],feature='N15',status='mismatch',reason='independent post-call hand/legal discards differ'))
    sm=min(vals[t][0] for t in legal);best=[t for t in legal if vals[t][0]==sm];u=[vals[t][1] for t in best]
    if actual in best and len(set(u))>1 and max(u)>0:ex['N15']={'main':((max(u)-vals[actual][1])/max(u),1)}
   for f,v in row['features'].items():check(row['event'],f,v,ex[f])
  except ValueError as e:
   for f in row['features']:rows.append(dict(event=row['event'],feature=f,status='unverified',reason='independent shape unavailable: '+str(e)))
 for row in result['call_observations']:
  s=row['state'];response=row['response'];rec=row['features'];expected={f:{} for f in rec}
  try:
   if not response.startswith('censored'):
    parent,detail=independent_calls(s,row['offered'],row['giver'],response,row['actual_meld'])
    if parent['M01']['denominator']:
     val=parent['M01']['numerator'];expected['M01']={'main':(val,1)};expected['N14']={'b' if all(m['kind']=='ankan' for m in s['melds']) else 'a':(val,1)}
    k=row['offered']//4;role={31,32,33,27+s['round_index']//4,27+(s['seat']-s['dealer'])%4};forms=detail.get('forms',{});pon={k:v for k,v in forms.items() if v['kind']=='pon'}
    if k in role and sum(t//4==k for t in s['hand'])==2 and pon:
     sm=min(v['S'] for v in pon.values());expected['N13']={'a' if sm==0 else 'b':(int(detail['actual'] in pon),1)}
   for f,v in rec.items():check(row['event'],f,v,expected[f])
  except ValueError as e:
   for f in rec:rows.append(dict(event=row['event'],feature=f,status='unverified',reason=str(e)))
 return rows
