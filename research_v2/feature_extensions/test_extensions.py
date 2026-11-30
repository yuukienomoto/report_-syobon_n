import copy,json,tempfile,hashlib,zipfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from definitions_ext import IDS,DIFF,catalog
from measure_ext import measure,after_call,call_measure,dominate,obs
from extract_ext import extract,value,new_counter,add
from analysis_ext import pool,validate_counters
from features_100.tests.test_core import state,tiles,synthetic_xml
from features_100.tests.test_integration import xml_for
from features_100.options import Options
from features_100.calls import forms
from mahjong_research.tenhou import Meld

def fake(S=(1,1,2),U=(10,5,100),actual=4,active=()):
 d={0,4,8};s=state(hand=[0,4,8],active=set(active),discard=actual,indicators=[120],points=[10000,20000,30000,40000]);ss=dict(zip(sorted(d),S));uu=dict(zip(sorted(d),U));dm={a for a in d if ss[a]==min(S)}
 return SimpleNamespace(s=s,D=d,S=ss,U=uu,Dm=dm,Smin=min(S),opp=set(active),G={0} if active else set(),T={a for a in d if ss[a]==0},rivers=s['rivers'],melds=(),__unused=0)
def number(v,c='main'):return v['components'].get(c,{}).get('sum')

class Decisions(unittest.TestCase):
 def test_18_definitions(self):self.assertEqual(len(catalog()),18);self.assertEqual(len(set(IDS)),18)
 def test_relative_loss_same_S(self):self.assertEqual(number(measure('N01',fake(),1)),.5)
 def test_loss_thresholds(self):
  for loss in (0,2,3,4,5):
   o=fake(U=(10,10-loss,100))
   for f,t in [('N02',3),('N03',5)]:
    r=measure(f,o,1);self.assertEqual(number(r),int(loss>=t) if loss else None)
 def test_variation_required(self):self.assertEqual(measure('N01',fake(U=(0,0,100)),1)['status'],'no_opportunity')
 def test_nonminimal_excluded_from_losses(self):self.assertEqual(measure('N01',fake(actual=8),1)['status'],'no_opportunity')
 def test_no_loss_comparison_across_S(self):self.assertEqual(number(measure('N06',fake(),1)),5)
 def test_worsening_counts(self):self.assertEqual(number(measure('N05',fake(actual=8),1)),1)
 def test_best_discard_not_worse(self):self.assertEqual(number(measure('N05',fake(),1)),0)
 def test_all_same_S_no_worsening_opportunity(self):self.assertEqual(measure('N05',fake(S=(1,1,1)),1)['status'],'no_opportunity')
 def test_minimum_two_stratum(self):self.assertEqual(number(measure('N07',fake(S=(2,2,3)),1)),5)
 def test_no_loss_under_riichi(self):self.assertEqual(measure('N06',fake(active=(1,)),1)['status'],'no_opportunity')
 def test_progress_third_choice(self):
  o=fake(S=(2,2,3),active=(1,),actual=8);r=measure('N08',o,1);self.assertEqual(number(r,'b'),0);self.assertEqual(r['components']['b']['other'],1)
 def test_opponent_parent(self):self.assertEqual(number(measure('N09',fake(active=(1,)),1),'b'),1)
 def test_turn_boundaries(self):
  for n,c in [(6,'a'),(7,None),(12,None),(13,'b')]:
   r=measure('N10',fake(active=(1,)),n);self.assertEqual(set(r['components']),{c} if c else set())
 def test_unique_last(self):self.assertEqual(number(measure('N11',fake(active=(1,)),1),'a'),1)
 def test_tied_rank_unknown(self):
  o=fake(active=(1,));o.s['points']=[10000,10000,30000,40000];self.assertEqual(measure('N11',o,1)['status'],'unknown')
 def test_wait_uses_options_not_action(self):
  o=fake(S=(0,0,0),U=(1,1,5),active=(1,));r=measure('N12',o,1);self.assertEqual(number(r,'a'),1)
 def test_multiple_riichi_diff_excluded(self):self.assertEqual(measure('N08',fake(active=(1,2)),1)['status'],'no_opportunity')
 def test_no_safe_alternative(self):
  o=fake(active=(1,));o.G=set();self.assertEqual(measure('N09',o,1)['status'],'no_opportunity')
 def test_self_riichi_kan_postcall_excluded(self):
  for reason in ('own_accepted_riichi','kan_since_previous_own_discard','post_call_no_normal_draw'):
   o=fake();o.s.update(free=False,excluded=[reason]);self.assertEqual(measure('N01',o,1)['status'],'excluded')
 def test_pareto_equal_not_dominated(self):
  o=fake(S=(1,1,1),U=(10,10,10));d,_=dominate(o);self.assertFalse(any(d.values()))
 def test_pareto_same_S_only(self):
  o=fake();d,_=dominate(o);self.assertEqual(d[4],{0});self.assertFalse(d[8]);self.assertEqual(number(measure('N18',o,1)),5)
 def test_pareto_dora_tradeoff(self):
  o=fake();o.s['indicators']=[32];d,_=dominate(o);self.assertFalse(d[4]) # dora1m retained by discard4, lost by discard0
 def test_defense_per_opponent(self):
  o=fake(active=(1,2));o.rivers=[set(),{0},{1},set()];d,_=dominate(o,True);self.assertFalse(d[4])
 def test_red_kept_separately(self):
  o=fake();o.D={16,17};o.s.update(hand=[16,17],discard=17,red_enabled=True);o.S={16:1,17:1};o.U={16:5,17:5};d,_=dominate(o);self.assertEqual(d[16],{17});self.assertFalse(d[17])
 def test_postcall_loss(self):self.assertEqual(number(after_call(fake())),.5)
 def test_illegal_actual(self):
  o=fake();o.s['discard']=100
  with self.assertRaises(ValueError):after_call(o)

class Calls(unittest.TestCase):
 def offered(self):return state(hand=tiles([0,1,2,9,10,11,18,19,25,31,31,28,28]),active=set(),discard=112)
 def test_call_tenpai_pass(self):
  v,_=call_measure(self.offered(),126,1,'ordinary_progress');self.assertEqual(number(v['N13'],'a'),0);self.assertEqual(v['N13']['components']['a']['n'],1);self.assertEqual(number(v['N14'],'b'),0)
 def test_call_tenpai_pon(self):
  m=Meld('pon',(124,125,126),126,1);v,_=call_measure(self.offered(),126,1,'own_call',m);self.assertEqual(number(v['N13'],'a'),1)
 def test_call_noten_stratum(self):
  s=self.offered();s['hand'][7]=88;s['known']=set(s['hand'])|{123};v,_=call_measure(s,126,1,'ordinary_progress');self.assertEqual(number(v['N13'],'b'),0)
 def test_call_censoring(self):
  for why in ('censored_competing_call','censored_terminal','censored_connection'):
   v,_=call_measure(self.offered(),126,1,why);self.assertEqual(v['N13']['status'],'censored');self.assertFalse(v['N13']['components'])
 def test_no_role_pair(self):
  v,_=call_measure(self.offered(),17,1,'ordinary_progress');self.assertEqual(v['N13']['status'],'no_opportunity')
 def test_no_legal_call_does_not_evaluate_shape(self):
  with patch('features_100.calls.decision_sets',side_effect=AssertionError('no choices')):
   v,_=call_measure(self.offered(),17,1,'ordinary_progress');self.assertEqual(v['M01']['status'],'no_opportunity')
 def test_independent_call_counts(self):
  from audit_ext import compare_trace
  from extract_ext import serial
  for m in (None,Meld('pon',(124,125,126),126,1)):
   s=self.offered();v,_=call_measure(s,126,1,'own_call' if m else 'ordinary_progress',m)
   row=dict(state=serial(s),response='own_call' if m else 'ordinary_progress',features=v,offered=126,giver=1,actual_meld=serial(m),event=1)
   checked=compare_trace(dict(trace=[],call_observations=[row]));self.assertTrue(checked);self.assertTrue(all(r['status']=='match' for r in checked))

class Aggregation(unittest.TestCase):
 def test_sd_pooled_events(self):
  a=new_counter('N04');add(a,obs(0));add(a,obs(2));add(a,obs(10));self.assertAlmostEqual(value('N04',a),np.std([0,2,10]))
 def test_difference_pooled_counts(self):
  a=new_counter('N08');add(a,obs(1,'a'));add(a,obs(0,'b'));add(a,obs(0,'a'));self.assertEqual(value('N08',a),.5)
 def test_one_side_zero_missing(self):
  a=new_counter('N08');add(a,obs(1,'a'));self.assertIsNone(value('N08',a))
 def test_unknown_not_zero(self):
  a=new_counter('N01');add(a,obs(0));a['unknown']=1;self.assertIsNone(value('N01',a))
 def test_single_event_sd_zero(self):
  a=new_counter('N04');add(a,obs(5));self.assertEqual(value('N04',a),0)
 def test_pool_includes_zero_game(self):
  rows=pd.DataFrame([dict(game_id='a',component='main',sum=0.,sum_sq=0.,n=0,other=0,unknown=0),dict(game_id='b',component='main',sum=2.,sum_sq=4.,n=1,other=0,unknown=0)])
  v,n,_,_=pool(rows,'N01');self.assertEqual(v,2);self.assertEqual(n,1)
 def test_minimum_both_opportunities(self):
  rows=pd.DataFrame([dict(game_id='a',component='a',sum=8.,sum_sq=8.,n=10,other=0,unknown=0),dict(game_id='a',component='b',sum=1.,sum_sq=1.,n=2,other=0,unknown=0)])
  v,n,_,_=pool(rows,'N08');self.assertAlmostEqual(v,.3);self.assertEqual(n,2)
 def test_difference_unknown_propagates(self):
  rows=pd.DataFrame([dict(game_id='a',component=c,sum=1.,sum_sq=1.,n=1,other=0,unknown=1) for c in ('a','b')]);v,n,_,_=pool(rows,'N08');self.assertIsNone(v);self.assertTrue(np.isnan(n))
 def test_moment_merge_not_mean_sd(self):
  rows=pd.DataFrame([dict(game_id='a',component='main',sum=2.,sum_sq=4.,n=2,other=0,unknown=0),dict(game_id='b',component='main',sum=10.,sum_sq=100.,n=1,other=0,unknown=0)])
  v,_,_,_=pool(rows,'N04');self.assertAlmostEqual(v,np.std([0,2,10]))
 def test_indexed_rows_pool(self):
  rows=pd.DataFrame([dict(game_id='a',component='main',sum=1.,sum_sq=1.,n=1,other=0,unknown=0)]).set_index('game_id',drop=False)
  self.assertEqual(pool(rows,'N01')[0],1)

class Replay(unittest.TestCase):
 def test_independent_candidate_counts_random_synthetic(self):
  import random
  from audit_ext import compare_trace
  from extract_ext import serial
  rng=random.Random(30)
  for i in range(12):
   h=rng.sample([t for t in range(136) if t not in (123,132,128)],14)
   s=state(hand=h,discard=h[i%14],active=set([1,2][:i%3]),known=set(h)|{123,128,132},rivers=[set(),{32},{33},set()],points=[10000,20000,30000,40000])
   o=Options(s);features={f:measure(f,o,13) for f in IDS if f not in ('N13','N14','N15')}
   row=dict(state=serial(s),own_draws=13,event=i,features=features,post_call=None)
   checks=compare_trace(dict(trace=[row],call_observations=[]));self.assertFalse(any(r['status']=='mismatch' for r in checks),str(checks))
 def test_synthetic_event_independent(self):
  from audit_ext import compare_trace
  r=extract(synthetic_xml(),'target',game_id='2012052419gm-test',trace=True);checks=compare_trace(r)
  self.assertTrue(checks);self.assertFalse(any(c['status']=='mismatch' for c in checks))
 def test_hidden_and_future_invariant(self):
  a=extract(synthetic_xml(),'target',game_id='2012052419gm-test',trace=True)
  b=extract(synthetic_xml(hidden='100,101,102',draw='999',ending='<DORA hai="127"/><AGARI hai="0,0,0" ten="999999"/>'),'target',game_id='2012052419gm-test',trace=True)
  self.assertEqual(a['features'],b['features']);self.assertEqual(a['trace'],b['trace'])
 def test_no_original_globals_modified(self):
  from features_100 import extract as mod
  a=(mod.Options,mod.CATALOG,mod.measure_call);extract(synthetic_xml(),'target',game_id='2012052419gm-test');self.assertEqual(a,(mod.Options,mod.CATALOG,mod.measure_call))
 def test_post_pon_replay(self):
  h=[1,2]+[4*k for k in range(2,13)];r=extract(xml_for(h,'<E0/><N who="0" m="105"/><D8/>'),'target',game_id='2012052419gm-test',trace=True)
  self.assertIsNotNone(r['trace'][0]['post_call']);self.assertNotIn(0,r['trace'][0]['post_call']['legal'])
  from audit_ext import compare_trace
  self.assertFalse(any(c['status']=='mismatch' for c in compare_trace(r)))
 def test_old_parent_matches(self):
  from features_100.extract import extract as old
  a=extract(synthetic_xml(),'target',game_id='2012052419gm-test');b=old(synthetic_xml(),'target',game_id='2012052419gm-test',collect_trace=False)
  self.assertEqual(a['features']['M01']['components']['main']['n'],b['features']['M01']['denominator'])

class Pipeline(unittest.TestCase):
 def test_full_analysis_connection(self):
  from analysis_ext import analyze
  from data import sha
  from mahjong_research.inputs import write_json,write_csv
  ids=[f'g{i}' for i in range(100)];hours=list(pd.date_range('2020-01-01',periods=100,freq='h'));target=pd.DataFrame(dict(game_id=ids,target_label=[0]*50+[1]*50));blocks={};rows=[]
  features=[f'old{i:03}' for i in range(100)];defs=pd.DataFrame(dict(feature=features,kind='ratio',japanese_name=features))
  for w in (10,20):
   meta=[]
   for group in (0,1):
    for start in range(group*50,group*50+50-w+1,w):meta.append(dict(window_id=f'{w}-{start}',label=group,start=hours[start],end=hours[start+w-1],ids=ids[start:start+w],hours=hours[start:start+w]))
   m=pd.DataFrame(meta);x=pd.DataFrame({f:.2+.2*m.label for f in features});blocks[w]=(m,x,x*0+10)
  for gid in ids:
   for f in (*IDS,'M01'):
    c=new_counter(f)
    for part in c['components']:add(c,obs(1,part));add(c,obs(0,part))
    for part,q in c['components'].items():rows.append(dict(game_id=gid,feature=f,component=part,**q,unknown=0,excluded=0,censored=0,no_opportunity=0,status='ok',value=value(f,c),reasons='{}'))
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)/'full';folder.mkdir();write_csv(folder/'counters.csv',pd.DataFrame(rows));write_json(folder/'complete.json',dict(mode='full',games=4119,signature='synthetic',counters_sha256=sha(folder/'counters.csv')))
   payload=(blocks,features,hours,{},target,None,None,'synthetic')
   with patch('analysis_ext.inputs',return_value=payload),patch('analysis_ext.definitions',return_value=defs),patch('plots_ext.distributions'):
    out=analyze(dict(output=str(Path(tmp)/'output'),catalog='synthetic'),folder)
   rank=pd.read_csv(out/'rankings_all.csv');self.assertEqual(len(rank),236);self.assertTrue((out/'temporal_stability.csv').is_file());self.assertTrue((out/'M01_missingness_summary.csv').is_file())
   raw=pd.DataFrame(rows);raw.loc[0,'value']=99
   with self.assertRaises(ValueError):validate_counters(raw,ids)
 def test_cache_resume_and_corruption(self):
  import pipeline_ext as p
  from features_100.extract import extract as legacy
  xml=synthetic_xml();gid='2012052419gm-test';old=legacy(xml,'target',game_id=gid,collect_trace=False)['features']['M01']
  target=pd.DataFrame([dict(game_id=gid,file_id='one.xml',hour=pd.Timestamp('2012-05-24 19:00'),dan=16,seat=0,target_label=0.,xml_sha256=hashlib.sha256(xml).hexdigest())]);baseline=pd.DataFrame([dict(game_id=gid,**{'M01__'+k:v for k,v in old.items()})]).set_index('game_id')
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);archive=root/'one.zip'
   with zipfile.ZipFile(archive,'w') as z:z.writestr('one.xml',xml)
   c=dict(output=str(root/'output'),config=dict(player='target'),pilot_per_group=1)
   payload=(None,None,None,None,target,baseline,dict(zip_path=str(archive)),'synthetic')
   with patch('pipeline_ext.inputs',return_value=payload):
    pilot=p.run(c,'pilot');c['pilot_output']=str(pilot)
    with patch('pipeline_ext.extract',side_effect=AssertionError('cache must be reused')):full=p.run(c,'full')
    self.assertTrue(pd.read_csv(full/'audit.csv').reused.all());cached=next((root/'output/cache').glob('*/*/*.json'));cached.write_text('{}',encoding='utf8')
    with self.assertRaises(KeyError):p.run(c,'full')
    self.assertEqual(cached.read_text(encoding='utf8'),'{}')
 def test_analysis_plot_synthetic(self):
  from selection import rank_features
  from plots_ext import distributions,report
  x=pd.DataFrame({f:np.arange(24)/24 for f in IDS});den=x*0+10;meta=pd.DataFrame({'label':[0]*12+[1]*12})
  t,_=rank_features(x,den,meta.label,{f:'quantity' for f in IDS})
  with tempfile.TemporaryDirectory() as tmp:
   distributions(tmp,10,meta,x,{f:f for f in IDS});report(tmp,t.assign(width=10),pd.DataFrame())
   self.assertTrue(list((Path(tmp)/'figures').glob('boxplot*.png')));self.assertTrue((Path(tmp)/'report_ja.md').is_file())

if __name__=='__main__':unittest.main()
