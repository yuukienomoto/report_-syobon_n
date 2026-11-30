"""Pure decision functions; only own/public pre-choice Options state."""
from features_100.options import Unknown
from mahjong_research.tenhou import dora_count
from definitions_ext import IDS,DIFF

def zero(status='no_opportunity',reason='scene_or_choices_absent'):
 return dict(status=status,reason=reason,components={})
def obs(value,component='main',other=0):
 return dict(status='ok',reason='included',components={component:dict(sum=float(value),sum_sq=float(value)**2,n=1,other=int(other))})
def which(a,b):return 'a' if a else 'b' if b else None
def outcome(component,x,y,actual):
 return obs(actual in x,component,actual not in x|y) if component and x and y else zero()

def dominate(o,defense=False):
 # Exact S equality is a prerequisite; U across S never enters comparisons.
 if not o.s['rules_verified']:raise Unknown('red_rule_profile_unverified')
 axes={}
 for d in o.D:
  kept=[t for t in o.s['hand'] if t!=d]+[t for m in o.melds for t in m.tiles]
  v=[o.U[d],dora_count(kept,o.s['indicators']),sum(t in (16,52,88) for t in kept) if o.s['red_enabled'] else 0]
  if defense:
   for p in sorted(o.opp):v.extend([int(d//4 in o.rivers[p]),len({t//4 for t in o.D-{d} if t//4 in o.rivers[p]})])
  axes[d]=v
 return {a:{b for b in o.D if b!=a and o.S[b]==o.S[a] and all(x>=y for x,y in zip(axes[b],axes[a])) and any(x>y for x,y in zip(axes[b],axes[a]))} for a in o.D},axes

def measure(f,o,own_draws):
 if not o.s['free']:return zero('excluded',','.join(o.s['excluded']))
 a=o.s['discard']
 if a not in o.D:raise ValueError('actual discard is not legal')
 try:
  if f in ('N01','N02','N03','N04','N06','N07'):
   if o.opp or a not in o.Dm or len({o.U[d] for d in o.Dm})<=1:return zero()
   mx=max(o.U[d] for d in o.Dm);loss=mx-o.U[a]
   if f=='N01':return obs(loss/mx) if mx>0 else zero()
   if f=='N02':return obs(loss>=3)
   if f=='N03':return obs(loss>=5)
   if f=='N06' and o.Smin!=1 or f=='N07' and o.Smin!=2:return zero()
   return obs(loss)
  if f=='N05':
   return obs(o.S[a]>o.Smin) if not o.opp and len(set(o.S.values()))>1 else zero()
  if f in ('N08','N09','N10','N11','N12'):
   if len(o.opp)!=1:return zero()
   x=o.Dm-o.G;y=o.G
   if f=='N12':
    x=o.T-o.G
    if not x or not y:return zero()
    w=max(o.U[d] for d in x);component=which(w>=4,1<=w<=2)
   else:
    if not x or not y:return zero()
    if f=='N08':component=which(o.Smin==0,o.Smin>=2)
    elif f=='N09':component=which(o.s['dealer'] not in o.opp,o.s['dealer'] in o.opp)
    elif f=='N10':component=which(own_draws<=6,own_draws>=13)
    else:
     points=o.s['points'];v=points[o.s['seat']]
     if points.count(v)>1:raise Unknown('tied_own_public_points')
     component=which(v==min(points),v==max(points))
   return outcome(component,x,y,a)
  if f in ('N16','N17','N18'):
   if f=='N17' and not o.opp:return zero()
   if not any(list(o.S.values()).count(v)>=2 for v in o.S.values()):return zero()
   key='_ext_dom_'+str(f=='N17')
   if key not in o.__dict__:o.__dict__[key]=dominate(o,f=='N17')
   dom,axes=o.__dict__[key];better=dom[a]
   if f=='N18':return obs(max(o.U[b] for b in better)-o.U[a]) if better else zero()
   return obs(bool(better))
  raise AssertionError(f)
 except Unknown as e:return zero('unknown',str(e))

def after_call(o):
 try:
  a=o.s['discard']
  if a not in o.D:raise ValueError('post-call discard violates legal choices')
  if a not in o.Dm or len({o.U[d] for d in o.Dm})<=1:return zero()
  mx=max(o.U[d] for d in o.Dm)
  return obs((mx-o.U[a])/mx) if mx>0 else zero()
 except Unknown as e:return zero('unknown',str(e))

def call_measure(s,tile,giver,response,meld=None):
 from features_100.calls import forms,key,decision_sets
 if response.startswith('censored'):return {f:zero('censored',response) for f in ('N13','N14','M01')},{}
 try:
  choices=forms(s,tile,giver);actual=key(meld) if meld else 'pass'
  if actual!='pass' and actual not in choices:raise ValueError('call not in legal options')
  if not choices:return {f:zero(reason='no_legal_call') for f in ('N13','N14','M01')},{}
  cond,x,y=decision_sets('M01',s,tile,giver,choices,actual)
  parent=outcome('main',x,y,actual) if cond else zero()
  closed=all(m.kind=='ankan' for m in s['melds'])
  n14=outcome('b' if closed else 'a',x,y,actual) if cond else zero()
  role={31,32,33,27+s['round_index']//4,27+(s['seat']-s['dealer'])%4}
  pon={k for k,v in choices.items() if v['meld'].kind=='pon'}
  n13=zero()
  if tile//4 in role and sum(t//4==tile//4 for t in s['hand'])==2 and pon:
   best=min(choices[k]['options'].Smin for k in pon)
   n13=outcome('a' if best==0 else 'b',pon,{'pass'},actual)
  return dict(N13=n13,N14=n14,M01=parent),choices
 except Unknown as e:return {f:zero('unknown',str(e)) for f in ('N13','N14','M01')},{}
