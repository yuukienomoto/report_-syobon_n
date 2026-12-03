import json,tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from data import split,sha
from models import metrics,PARAMS
from selection import rank_features
from selection_fg import periods,select_statistics,choose_g,usable_columns
from input_fg import verify_windows,checked_previous

def sample(n=120,p=25):
 y=np.arange(n)%2;hours=list(pd.date_range('2020-01-01',periods=n,freq='h'))
 m=pd.DataFrame([dict(window_id=f'w{i}',label=int(y[i]),start=h,end=h,ids=[f'g{i}'],hours=[h]) for i,h in enumerate(hours)])
 rng=np.random.default_rng(19);x=pd.DataFrame({f'f{j:02}':np.clip(.2+.5*y+rng.uniform(-.05,.05,n),0,1) for j in range(p)})
 d=x*0+10;k={f:'ratio' for f in x};return m,x,d,k

class Selection(unittest.TestCase):
 def test_g1_matches_e(self):
  m,x,d,k=sample();s,_,_,_=select_statistics(m,x,d,k);e,_=rank_features(x,d,m.label,k)
  self.assertEqual(choose_g(s,'G1',10),e[e.selection_rank.le(10)].sort_values('selection_rank').feature.tolist())
 def test_stable_all_periods(self):
  m,x,d,k=sample();s,p,a,_=select_statistics(m,x,d,k);self.assertTrue(s.g3_eligible.all());self.assertTrue(s.evaluable_periods.eq(3).all());self.assertTrue(s.agreement_rate.eq(1).all());self.assertTrue(np.allclose(s.adjusted_score,s.separation_score))
 def test_one_reversal(self):
  m,x,d,k=sample(96,1);x['f00']=.2+.6*m.label;x.loc[32:63,'f00']=1-x.loc[32:63,'f00']
  s,_,_,_=select_statistics(m,x,d,k);r=s.iloc[0];self.assertEqual(r.agreement_periods,2);self.assertAlmostEqual(r.adjusted_score,r.separation_score*2/3);self.assertTrue(r.g2_eligible);self.assertFalse(r.g3_eligible)
 def test_one_evaluable_not_two(self):
  m,x,d,k=sample(90,1);m['label']=[0]*60+list(np.arange(30)%2);x['f00']=.2+.6*m.label
  s,p,_,_=select_statistics(m,x,d,k);self.assertEqual(s.iloc[0].evaluable_periods,1);self.assertEqual(choose_g(s,'G2',5),[])
 def test_minimum_five_per_period(self):
  m,x,d,k=sample(24,1);s,_,_,_=select_statistics(m,x,d,k);self.assertEqual(s.iloc[0].evaluable_periods,0)
 def test_zero_delta_undefined(self):
  m,x,d,k=sample(90,1);x['f00']=.5;s,_,_,_=select_statistics(m,x,d,k);self.assertEqual(s.iloc[0].evaluable_periods,0);self.assertEqual(s.iloc[0].separation_score,0)
 def test_inf_score_preserved(self):
  m,x,d,k=sample(90,1);x['f00']=m.label;s,_,_,_=select_statistics(m,x,d,k);self.assertEqual(s.iloc[0].adjusted_score,np.inf)
 def test_unknown_not_disagreement(self):
  m,x,d,k=sample(90,1);x.loc[:29,'f00']=np.nan;s,p,_,_=select_statistics(m,x,d,k);self.assertEqual(s.iloc[0].evaluable_periods,2);self.assertEqual(s.iloc[0].agreement_rate,1)
 def test_opportunity_criteria(self):
  m,x,d,k=sample(90,1);d['f00']=4.99;s,_,_,_=select_statistics(m,x,d,k);self.assertFalse(s.iloc[0].g1_eligible)
 def test_boundary_windows_purged(self):
  m,_,_,_=sample(9,1);m.loc[2,'end']=m.loc[3,'end'];m.at[2,'hours']=[m.loc[2,'start'],m.loc[3,'end']]
  groups,a=periods(m);self.assertEqual(a['purged_windows'],1);self.assertFalse(any(2 in idx for idx,_ in groups))
 def test_same_hour_not_split(self):
  m,_,_,_=sample(12,1);m.loc[1,['start','end']]=m.loc[0,'start'];m.at[1,'hours']=[m.loc[0,'start']];groups,a=periods(m)
  where={i:p['period'] for idx,p in groups for i in idx};self.assertEqual(where[0],where[1])
 def test_no_validation_used(self):
  m,x,d,k=sample(120,2);tr,va,_=split(m)[-1];a=select_statistics(m.iloc[tr].reset_index(drop=True),x.iloc[tr].reset_index(drop=True),d.iloc[tr].reset_index(drop=True),k)[0]
  x.iloc[va]=999;m.loc[va,'label']=1-m.loc[va,'label'];b=select_statistics(m.iloc[tr].reset_index(drop=True),x.iloc[tr].reset_index(drop=True),d.iloc[tr].reset_index(drop=True),k)[0];pd.testing.assert_frame_equal(a,b)
 def test_actual_k_not_padded(self):
  m,x,d,k=sample(90,2);s,_,_,_=select_statistics(m,x,d,k);self.assertEqual(len(choose_g(s,'G3',20)),2)
 def test_train_constant_filter(self):
  x=pd.DataFrame({'a':[np.nan]*3,'b':[1,np.nan,1],'c':[0,1,np.nan]});used,r=usable_columns(x,list(x));self.assertEqual(used,['c']);self.assertEqual(len(r),2)
 def test_ties_feature_id(self):
  m,x,d,k=sample(90,2);x.iloc[:,1]=x.iloc[:,0];s,_,_,_=select_statistics(m,x,d,k);self.assertEqual(choose_g(s,'G1',2),['f00','f01'])

class Integrity(unittest.TestCase):
 def test_loader_118_signed_artifacts_synthetic(self):
  from input_fg import load_fg
  from definitions_ext import IDS,DIFF
  from extract_ext import new_counter,add,value
  from measure_ext import obs
  m,x,d,k=sample(60,100);base=list(x);receipt=dict(hashes={'synthetic':'abcd'});raw=[];xx=x.copy();dd=d.copy()
  for f in IDS:
   vals=[]
   for r in m.itertuples():
    z=new_counter(f)
    for part in z['components']:add(z,obs(0 if f=='N04' or part=='b' else r.label,part))
    vals.append(value(f,z))
    for part,q in z['components'].items():raw.append(dict(game_id=r.ids[0],feature=f,component=part,**q,unknown=0,excluded=0,censored=0,no_opportunity=0,status='ok',value=value(f,z)))
   xx[f]=vals;dd[f]=1.
  for r in m.itertuples():raw.append(dict(game_id=r.ids[0],feature='M01',component='main',sum=0.,sum_sq=0.,n=1,other=0,unknown=0,excluded=0,censored=0,no_opportunity=0,status='ok',value=0.))
  defs=pd.DataFrame(dict(feature=base,kind='ratio',japanese_name=base));target=pd.DataFrame(dict(game_id=[v[0] for v in m.ids],target_label=m.label))
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);full=root/'full';ana=root/'analysis';full.mkdir();ana.mkdir();pd.DataFrame(raw).to_csv(full/'counters.csv',index=False)
   fh=sha(full/'counters.csv');(full/'complete.json').write_text(json.dumps(dict(mode='full',games=4119,signature='synthetic',counters_sha256=fh)))
   vals=[dict(width=10,window_id=r.window_id,label=r.label,hour=str(r.end),feature=f,value=xx.loc[r.Index,f],opportunities=dd.loc[r.Index,f]) for r in m.itertuples() for f in xx]
   pd.DataFrame(vals).to_csv(ana/'all_window_values.csv',index=False);pd.DataFrame({'synthetic':[True]}).to_csv(ana/'new_window_values.csv',index=False);pd.DataFrame({'synthetic':[True]}).to_csv(ana/'population.csv',index=False)
   (ana/'complete.json').write_text(json.dumps(dict(files={f.name:sha(f) for f in ana.glob('*.csv')})));(ana/'protocol.json').write_text(json.dumps(dict(extension_signature='synthetic',extension_counter_sha=fh,inputs=receipt)))
   for name in ('old','e'):
    folder=root/name;folder.mkdir();scores=[];pred=[];audit=[];members=[]
    for tr,va,a in split(m):
     audit.append(dict(width=10,**a))
     for role,idx in [('train',tr),('validation',va)]:
      for r in m.iloc[idx].itertuples():members.append(dict(width=10,fold=a['fold'],role=role,window_id=r.window_id,label=r.label,ids=json.dumps(r.ids)))
     names=list('ABCD') if name=='old' else [f'E_top{kk}_{ww}' for kk in (5,10,20) for ww in ('none','balanced')]
     for model in names:
      probs=.2+.6*m.iloc[va].label;scores.append(dict(width=10,fold=a['fold'],model=model,status='ok',**metrics(m.iloc[va].label,probs)))
      for r,pr in zip(m.iloc[va].itertuples(),probs):pred.append(dict(width=10,fold=a['fold'],model=model,window_id=r.window_id,label=r.label,probability=pr))
    for f,rr in [('model_metrics.csv',scores),('predictions.csv',pred),('fold_audit.csv',audit),('fold_membership.csv',members)]:pd.DataFrame(rr).to_csv(folder/f,index=False)
    (folder/'complete.json').write_text(json.dumps(dict(files={f.name:sha(f) for f in folder.glob('*.csv')})));(folder/'protocol.json').write_text(json.dumps(dict(params=PARAMS,threshold=.5,inputs=receipt)))
   c=dict(extensions=str(full),extension_analysis=str(ana),previous=str(root/'old'),model_e=str(root/'e'),catalog='synthetic')
   payload=({10:(m,x,d)},base,list(m.start),receipt,target,None,None,'synthetic')
   with patch('input_fg.inputs',return_value=payload),patch('input_fg.definitions',return_value=defs):
    loaded=load_fg(c);self.assertEqual(len(loaded[0][10][1].columns),118);self.assertEqual(len(loaded[6]),30)
 def saved(self):
  m,x,d,k=sample(20,2);rows=[]
  for r in m.itertuples():
   for f in x:rows.append(dict(width=10,window_id=r.window_id,feature=f,label=r.label,hour=str(r.end),value=x.loc[r.Index,f],opportunities=d.loc[r.Index,f]))
  return m,x,d,pd.DataFrame(rows)
 def test_window_match(self):
  m,x,d,s=self.saved();verify_windows(s,10,m,x,d)
 def test_window_duplicate(self):
  m,x,d,s=self.saved()
  with self.assertRaises(ValueError):verify_windows(pd.concat([s,s.iloc[:1]]),10,m,x,d)
 def test_window_label_corrupt(self):
  m,x,d,s=self.saved();s.loc[0,'label']=1
  with self.assertRaises(ValueError):verify_windows(s,10,m,x,d)
 def test_value_corrupt(self):
  m,x,d,s=self.saved();s.loc[0,'value']+=.01
  with self.assertRaises(ValueError):verify_windows(s,10,m,x,d)
 def test_denominator_corrupt(self):
  m,x,d,s=self.saved();s.loc[0,'opportunities']+=1
  with self.assertRaises(ValueError):verify_windows(s,10,m,x,d)
 def test_single_class_metrics(self):
  r=metrics([0,0],[.1,.8]);self.assertTrue(np.isnan(r['roc_auc']));self.assertTrue(np.isnan(r['balanced_accuracy']));self.assertEqual(r['accuracy'],.5)
 def test_fixed_hyperparameters(self):
  self.assertEqual((PARAMS['n_estimators'],PARAMS['num_leaves'],PARAMS['max_depth'],PARAMS['min_child_samples'],PARAMS['reg_lambda']),(200,7,3,20,5.))
 def test_saved_E_audit(self):
  m,x,d,k=sample(60,2);scores=[];pred=[];audit=[]
  for tr,va,a in split(m):
   audit.append(dict(width=10,**a))
   for kk in (5,10,20):
    for weight in ('none','balanced'):
     name=f'E_top{kk}_{weight}';v=m.iloc[va];p=.2+.6*v.label
     scores.append(dict(width=10,fold=a['fold'],model=name,status='ok',**metrics(v.label,p)))
     for r,prob in zip(v.itertuples(),p):pred.append(dict(width=10,fold=a['fold'],model=name,window_id=r.window_id,label=r.label,probability=prob))
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)
   for f,rows in [('model_metrics.csv',scores),('predictions.csv',pred),('fold_audit.csv',audit)]:pd.DataFrame(rows).to_csv(p/f,index=False)
   (p/'complete.json').write_text(json.dumps(dict(files={f.name:sha(f) for f in p.glob('*.csv')})))
   receipt=dict(hashes={'synthetic':'abc'});(p/'protocol.json').write_text(json.dumps(dict(params=PARAMS,threshold=.5,inputs=receipt)))
   q,_,_=checked_previous(p,{10:(m,x,d)},list(m.start),receipt,'E');self.assertEqual(len(q),18)
   bad=dict(hashes={'synthetic':'bad'})
   with self.assertRaises(ValueError):checked_previous(p,{10:(m,x,d)},list(m.start),bad,'E')

class Integration(unittest.TestCase):
 def test_single_class_fold_skip_not_training(self):
  from run_fg import execute
  m,x,d,k=sample(48,2);m['label']=0;tr,va,a=split(m)[-1];defs=pd.DataFrame(dict(feature=list(x),kind='ratio',japanese_name=list(x),definition='synthetic'))
  with tempfile.TemporaryDirectory() as tmp:
   with patch('run_fg.split',return_value=[(tr,va,a)]),patch('run_fg.lgb.LGBMClassifier',side_effect=AssertionError('must not fit')),patch('report_fg.deliver'):
    execute({10:(m,x,d)},list(x)[:1],list(x)[1:],k,defs,list(m.start),pd.DataFrame(),pd.DataFrame(),tmp)
   q=pd.read_csv(Path(tmp)/'model_metrics.csv');self.assertEqual(q.status.eq('skip').sum(),24);self.assertTrue(q[q.model.ne('AllLow')].actual_features.eq(0).all());freq=pd.read_csv(Path(tmp)/'selection_frequency.csv');self.assertTrue(freq.fitted_folds.eq(0).all())
 def test_empty_stability_selection_skips_G2_G3(self):
  from run_fg import configurations
  m,x,d,k=sample(90,2);m['label']=[0]*60+list(np.arange(30)%2);s,_,_,_=select_statistics(m,x,d,k)
  c=configurations(s,list(x)[:1],list(x)[1:]);self.assertTrue(all(not r['columns'] for r in c if r['family'] in ('G2','G3')))
 def test_all_configurations(self):
  from run_fg import configurations
  m,x,d,k=sample(90,25);s,_,_,_=select_statistics(m,x,d,k);c=configurations(s,list(x)[:20],list(x)[20:]);self.assertEqual(len(c),24)
 def test_end_to_end_synthetic(self):
  from run_fg import execute
  m,x,d,k=sample(120,25);tr,va,a=split(m)[-1];old=[];pred=[]
  for name in ['A','B','C','D','E_top10_none']:
   p=np.repeat(.5,len(va));old.append(dict(width=10,fold=a['fold'],model=name,status='ok',**metrics(m.iloc[va].label,p)))
   for r,v in zip(m.iloc[va].itertuples(),p):pred.append(dict(width=10,fold=a['fold'],model=name,window_id=r.window_id,label=r.label,probability=v))
  defs=pd.DataFrame(dict(feature=list(x),kind='ratio',japanese_name=list(x),definition='synthetic'))
  with tempfile.TemporaryDirectory() as tmp:
   with patch('run_fg.split',return_value=[(tr,va,a)]),patch('explain_fg.save'),patch('report_fg.deliver'):
    execute({10:(m,x,d)},list(x)[:20],list(x)[20:],k,defs,list(m.start),pd.DataFrame(old),pd.DataFrame(pred),tmp)
   q=pd.read_csv(Path(tmp)/'model_metrics.csv');self.assertEqual(len(q),30);self.assertTrue(q.status.eq('ok').all());self.assertTrue((Path(tmp)/'selection_frequency.csv').is_file());self.assertTrue(pd.read_csv(Path(tmp)/'feature_importance.csv').mean_abs_shap.notna().all())
 def test_shap_plot_and_report(self):
  import lightgbm as lgb
  from explain_fg import calculate,save
  from report_fg import deliver
  m,x,d,k=sample(100,3);booster=lgb.LGBMClassifier(**PARAMS).fit(x,m.label).booster_;contrib,imp=calculate(booster,x,m.label)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);save(p,'synthetic',x,m,contrib,imp,{f:f for f in x})
   prob=booster.predict(x);scores=pd.DataFrame([dict(width=10,fold=2,model='F118_none',status='ok',**metrics(m.label,prob))]);pred=pd.DataFrame(dict(width=10,fold=2,model='F118_none',window_id=m.window_id,label=m.label,probability=prob))
   deliver(p,scores,pred,pd.DataFrame());self.assertTrue((p/'shap/synthetic_summary.png').is_file());self.assertTrue((p/'report_ja.md').is_file())

if __name__=='__main__':unittest.main()
