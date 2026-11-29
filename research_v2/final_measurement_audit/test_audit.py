import unittest,copy
from unittest.mock import patch
from oracle import counts,sh,shape,discard,calls,CALLS,DISCARDS
from audit import selected_extract,guard_ids,compare,measure
from core import SelectedOptions
from features_100.tests.test_core import tiles,state,synthetic_xml
from features_100.calls import measure_call
from features_100.extract import extract
from mahjong_research.tenhou import Meld

class AuditTests(unittest.TestCase):
 def test_tanki(self):
  h=tiles([0,1,2,9,10,11,18,19,20,27,27,27,31]);self.assertEqual(shape(h,[],h),(0,3))
 def test_visible_dead(self):
  h=tiles([0,1,2,9,10,11,18,19,20,27,27,27,31]);self.assertEqual(shape(h,[],h+[125,126,127]),(0,0))
 def test_specials(self):
  for ks in ([0,0,3,3,9,9,12,12,18,18,21,21,27],[0,8,9,17,18,26,27,28,29,30,31,32,33]):self.assertEqual(sh(counts(tiles(ks)),0),0)
 def test_open(self):
  h=tiles([0,1,2,9,10,11,18,18,18,31]);m=Meld('pon',(108,109,110),110,1);self.assertEqual(shape(h,[m],h+list(m.tiles)),(0,3))
 def test_own_fifth_unverified(self):
  h=tiles([0,1,2,9,10,11,18,18,18,31]);m=Meld('pon',(125,126,127),127,1)
  with self.assertRaises(ValueError):shape(h,[m],h+list(m.tiles))
 def test_hand_counts(self):
  r,_=discard(state(wall=24));self.assertEqual(r['P01_late'],dict(numerator=0,denominator=1,other=0));self.assertEqual(r['P17']['denominator'],1)
 def test_third_action(self):
  r,_=discard(state(wall=24,discard=0));self.assertEqual(r['P01_late'],dict(numerator=0,denominator=1,other=1))
 def test_discard_agreement(self):
  for s in [state(),state(active=set()),state(free=False),state(active={1,2}),state(wall=24)]:
   r,_=discard(s);o=SelectedOptions(s)
   for f in DISCARDS:
    b=measure(f,o)
    if b['status']!='unknown':self.assertEqual(r[f],{k:b[k] for k in r[f]},f)
 def offer(self):
  h=tiles([0,1,2,9,10,11,18,19,27,27,31,31,33]);return state(hand=h,active=set(),known=set(h)|{126})
 def test_call_compare(self):
  s=self.offer();m=Meld('pon',(124,125,126),126,3)
  for response,actual in [('ordinary_progress',None),('own_call',m)]:
   a,_=calls(s,126,3,response,actual);b,_=measure_call(s,126,3,response,actual)
   for f in CALLS:self.assertEqual(a[f],{k:b[f][k] for k in a[f]},f)
  a,_=calls(s,126,3,'own_call',m);self.assertEqual(a['M01']['numerator'],1);self.assertEqual(a['M04']['numerator'],1)
 def test_censor_unknown(self):
  s=self.offer();a,_=calls(s,126,3,'censored_competing_call');self.assertTrue(all(x['denominator']==0 for x in a.values()))
  s['rules_verified']=False
  with self.assertRaises(ValueError):calls(s,126,3,'ordinary_progress')
 def test_exclusion(self):
  for s in [self.offer()|{'active':{0}},self.offer()|{'wall':0}]:
   a,_=calls(s,126,3,'ordinary_progress');self.assertTrue(all(x['denominator']==0 for x in a.values()))
 def test_scope(self):
  guard_ids(['a'],['a'])
  for ids in [[],['a','a'],['future']]:
   with self.assertRaises(ValueError):guard_ids(ids,['a'])
 def test_unknown_not_match(self):
  a=compare({'f':{'status':'unknown'}},{'f':dict(numerator=0,denominator=0,other=0)},{});self.assertEqual(a[0]['audit_status'],'unverified')
 def test_private_and_future_unchanged(self):
  a,_=selected_extract(synthetic_xml(),'target',0,16,'test')
  for x in [synthetic_xml(hidden='90,91,92',draw='99'),synthetic_xml(ending='<RYUUKYOKU hai1="1,2,3"/>')]:
   b,_=selected_extract(x,'target',0,16,'test');self.assertEqual(a['features'],b['features'])
 def test_original_unchanged(self):
  x=synthetic_xml();a=extract(x,'target');selected_extract(x,'target',0,16,'test');self.assertEqual(a,extract(x,'target'))
 def test_capture_before_response(self):
  _,calls_seen=selected_extract(synthetic_xml(),'target',0,16,'test');self.assertTrue(calls_seen)
  self.assertIn('melds',calls_seen[0]['state']);self.assertIn('honba',calls_seen[0]['state'])
 def test_pipeline_saved_outputs(self):
  import tempfile,json,zipfile,hashlib
  from pathlib import Path
  import pandas as pd
  from audit import run
  from core import DEFINITIONS
  x=synthetic_xml();r,_=selected_extract(x,'target',0,16,'test')
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);a=p/'add';a.mkdir();q=p/'quality';q.mkdir();ids=['test']+[f'unread{i}' for i in range(4118)]
   d=pd.DataFrame([dict(game_id=i,xml_sha256=hashlib.sha256(x).hexdigest(),seat=0,dan=16,file_id='a.mjlog',hour='2012-05-24 19:00:00') for i in ids])
   pd.DataFrame(dict(width=1,ids=[json.dumps([i]) for i in ids])).to_csv(q/'membership.csv',index=False)
   vals={f+'__'+k:v for f in DEFINITIONS if f in r['features'] for k,v in r['features'][f].items()}
   pd.DataFrame([dict(game_id=i,**vals) for i in ids]).to_csv(a/'counters.csv',index=False)
   (a/'complete.json').write_text(json.dumps(dict(sha256=hashlib.sha256((a/'counters.csv').read_bytes()).hexdigest())))
   old=pd.DataFrame([dict(game_id='test',**{f+'__'+k:v for f in r['features'] if f not in DEFINITIONS for k,v in r['features'][f].items()})]).set_index('game_id')
   z=p/'test.zip'
   with zipfile.ZipFile(z,'w') as zz:zz.writestr('a.mjlog',x)
   ctx=(d,None,set(),d,old,dict(zip_path=str(z)),'test')
   with patch('workflow.prepare',return_value=ctx):
    out=run(dict(player='target'),a,q,p/'out',['test'])
    self.assertTrue(pd.read_csv(out/'saved_counter_checks.csv')['match'].all())
    self.assertEqual(json.loads((out/'summary.json').read_text(encoding='utf8'))['games'],1)
    old.loc['test','P02__denominator']+=1
    with self.assertRaises(ValueError):run(dict(player='target'),a,q,p/'out',['test'])

if __name__=='__main__':unittest.main()
