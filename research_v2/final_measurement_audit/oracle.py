"""Independent calculations conditional on the recorded own/public state.

Uses mahjong==1.4.0 shanten, not the production shape/Options/rule functions.
Not an independent proof of XML state reconstruction or Tenhou call legality.
"""
from functools import lru_cache
from mahjong.shanten import Shanten
CALLS=('M01','M03','M04','M05')
DISCARDS=('P02','P17','Q03','Q04','Q13','Q14','Q15','Q22','Q03_closed','P01_late','ukeire_loss_mean','safe_shape_cost_mean')
TARGETS=CALLS+DISCARDS
def counts(h):
    c=[0]*34
    for t in h:c[t//4]+=1
    return tuple(c)
@lru_cache(maxsize=30000)
def sh(c,fixed):
    q=Shanten();a=list(c)
    values=[q.calculate_shanten_for_regular_hand(a)]
    if not fixed:values.extend([q.calculate_shanten_for_chiitoitsu_hand(a),q.calculate_shanten_for_kokushi_hand(a)])
    return min(values)
def meld_value(m,k):return m[k] if isinstance(m,dict) else getattr(m,k)
def shape(h,melds,known):
    c=counts(h);fixed=len(melds);s=sh(c,fixed);owned=counts([t for m in melds for t in meld_value(m,'tiles')]);kc=counts(known);wait=[];u=0
    for t in range(34):
        if c[t]+owned[t]>=4:continue
        a=list(c);a[t]+=1
        if sh(tuple(a),fixed)<s:
            if s==0:wait.append(t)
            u+=max(0,4-kc[t])
    if s==0 and not wait:raise ValueError('formal exhausted shape; manual review required')
    return s,u
def dora(t,indicators):
    def next_kind(k):
        if k<27:return k//9*9+(k%9+1)%9
        if k<31:return 27+(k-27+1)%4
        return 31+(k-31+1)%3
    return sum(t//4==next_kind(i//4) for i in indicators)
def outcome(scene,x,y,actual):
    den=int(bool(scene and x and y))
    return dict(numerator=int(den and actual in x),denominator=den,other=int(den and actual not in x|y))
def discard(s):
    d=set(s['hand']);melds=s['melds'];active=set(s['active'])-{s['seat']};a=s['discard'];r=[set(v) for v in s['rivers']]
    if not s['free']:return {f:dict(numerator=0,denominator=0,other=0) for f in DISCARDS},{}
    values={}
    for t in d:
        h=list(s['hand']);h.remove(t);values[t]=shape(h,melds,s['known'])
    sm=min(v[0] for v in values.values());dm={t for t,v in values.items() if v[0]==sm}
    g={t for t in d if len(active)==1 and t//4 in r[next(iter(active))]};ten={t for t,v in values.items() if v[0]==0}
    u={t:v[1] for t,v in values.items()};um={t for t in dm if u[t]==max(u[q] for q in dm)}
    closed=all(meld_value(m,'kind')=='ankan' for m in melds)
    hcounts=counts(s['hand']);role={31,32,33,27+s['round_index']//4,27+(s['seat']-s['dealer'])%4}
    def isolated(k):return hcounts[k]==1 and (k>=27 or all(hcounts[q]==0 for q in range(max(k//9*9,k-2),min(k//9*9+8,k+2)+1) if q!=k))
    iso={t for t in dm if isolated(t//4)};suited={t for t in iso if t<108};honors=iso-suited
    v={t:sum(dora(q,s['indicators']) for q in s['hand'] if q!=t) for t in dm};vm={t for t in dm if v[t]==max(v.values())}
    b={t:sum(q//4 in r[p] for q in d-{t} for p in range(4) if p!=s['seat']) for t in dm};bm={t for t in dm if b[t]==max(b.values())}
    color=[sum(hcounts[i*9:i*9+9]) for i in range(3)];main=color.index(max(color));off={t:sum(q<108 and q//36!=main for q in d-{t}) for t in dm};cm={t for t in dm if off[t]==min(off.values())}
    specs={
      'P02':(len(active)==1 and sm==1,dm-g,g),'P17':(len(active)==1 and len(g)==1,dm-g,g),
      'Q03':(not active and sm>=1 and not um&vm,vm,um),'Q03_closed':(not active and sm>=1 and not um&vm and closed,vm,um),
      'Q04':(not active and not um&bm,bm,um),'Q13':(not active,honors,suited),
      'Q14':(not active,suited,{t for t in honors if t//4 in role}),
      'Q15':(not active,suited,{t for t in honors if 27<=t//4<31 and t//4 not in role}),
      'Q22':(not active and color.count(max(color))==1 and not cm&um,cm,um),
      'P01_late':(len(active)==1 and s['wall']<=24,ten-g,g)}
    result={f:outcome(*spec,a) for f,spec in specs.items()}
    den=int(not active and a in dm and len({u[t] for t in dm})>1)
    result['ukeire_loss_mean']=dict(numerator=(max(u[t] for t in dm)-u[a]) if den else 0,denominator=den,other=0)
    den=int(len(active)==1 and bool(g) and bool(d-g) and a in g)
    result['safe_shape_cost_mean']=dict(numerator=values[a][0]-sm if den else 0,denominator=den,other=0)
    return result,dict(candidates={t:dict(shanten=v[0],ukeire=v[1]) for t,v in values.items()},Dm=sorted(dm),G=sorted(g),role=sorted(role),X_Y={f:dict(scene=bool(v[0]),X=sorted(v[1]),Y=sorted(v[2])) for f,v in specs.items()})

def calls(s,offered,giver,response,actual_meld=None):
    zero={f:dict(numerator=0,denominator=0,other=0) for f in CALLS}
    if response.startswith('censored'):return zero,dict(censored=response)
    if not s['rules_verified']:raise ValueError('unverified rule profile')
    if s['seat'] in s['active'] or s['wall']<=0:return zero,{}
    h=s['hand'];k=offered//4;melds=s['melds'];same=[t for t in h if t//4==k];forms=[]
    if len(same)>=2:forms.append(('pon',same[:2]+[offered]))
    if giver==(s['seat']-1)%4 and k<27:
        for start in range(k//9*9,k//9*9+7):
            seq=list(range(start,start+3))
            if k in seq and all(any(t//4==q for t in h) for q in seq if q!=k):forms.append(('chi',[next(t for t in h if t//4==q) if q!=k else offered for q in seq]))
    role={31,32,33,27+s['round_index']//4,27+(s['seat']-s['dealer'])%4};ps,pu=shape(h,melds,s['known']);data={}
    for kind,tiles in forms:
        after=list(h)
        for t in tiles:
            if t!=offered:after.remove(t)
        forbidden={k};ks=sorted(t//4 for t in tiles)
        if kind=='chi':
            if k==ks[0] and ks[-1]%9<8:forbidden.add(ks[-1]+1)
            if k==ks[-1] and ks[0]%9>0:forbidden.add(ks[0]-1)
        discards=[t for t in after if t//4 not in forbidden]
        if not discards:continue
        m=dict(kind=kind,tiles=tiles);v={}
        for t in discards:
            rest=after.copy();rest.remove(t);v[t]=shape(rest,[*melds,m],s['known'])
        best=min(x[0] for x in v.values());key=kind+':'+','.join(map(str,ks))
        middle=lambda t:t<108 and 1<=t//4%9<=7
        simple=all(middle(t) for mm in [*melds,m] for t in meld_value(mm,'tiles')) and any(all(middle(t) for t in after if t!=a) for a in discards)
        data[key]=dict(kind=kind,S=best,U=max(u for ss,u in v.values() if ss==best),simple=simple,candidates=v)
    actual='pass' if actual_meld is None else meld_value(actual_meld,'kind')+':'+','.join(map(str,sorted(t//4 for t in meld_value(actual_meld,'tiles'))))
    x={
      'M01':{key for key,v in data.items() if v['kind']=='pon' and v['S']<ps and k in role and len(same)==2},
      'M03':{key for key,v in data.items() if v['simple']},
      'M04':{key for key,v in data.items() if v['kind']=='pon' and k in role and all(meld_value(m,'kind')=='ankan' for m in melds)},
      'M05':{key for key,v in data.items() if v['S']==ps and v['U']>pu}}
    return {f:outcome(True,v,{'pass'},actual) for f,v in x.items()},dict(pass_S=ps,pass_U=pu,forms=data,actual=actual,choices={f:sorted(v) for f,v in x.items()})
