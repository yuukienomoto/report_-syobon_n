import unittest,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from data import split,build_windows,audit_receipt
from models import quality_select,performance_select,metrics,fit,permutation

def fixture(n=160):
    rng=np.random.default_rng(8);hours=list(pd.date_range('2020-01-01',periods=n,freq='h'));y=np.arange(n)%2
    m=pd.DataFrame(dict(window_id=[f'w{i}' for i in range(n)],label=y,start=hours,end=hours,ids=[[f'g{i}'] for i in range(n)],hours=[[h] for h in hours]))
    x=pd.DataFrame(dict(signal=y+rng.normal(0,.2,n),noise=rng.normal(size=n),empty=np.nan))
    return m,x,pd.DataFrame(20.,index=x.index,columns=x.columns)

def window_fixture():
    rows=[];members=[]
    for w in (1,10,20):
        for i in range(0,40,w):
            h=str(pd.Timestamp('2020-01-01')+pd.Timedelta(hours=i+w-1));wid=f'{w}-{i}';label=int(i>=20)
            members.append(dict(width=w,window_id=wid,label=label,hour=h,ids=json.dumps([f'g{j}' for j in range(i,i+w)])))
            rows.append(dict(width=w,window_id=wid,label=label,hour=h,feature='f',value=.5,numerator=w,denominator=2*w,status='ok'))
    return pd.DataFrame(rows),pd.DataFrame(members)

class Tests(unittest.TestCase):
 def test_window_reuse(self):
    v,m=window_fixture();b,_,_=build_windows(v,m,['f']);self.assertEqual(len(b[10][0]),4);self.assertEqual(len(b[20][0]),2);self.assertEqual(b[20][1].iloc[0,0],.5)
 def test_window_counter_mismatch(self):
    v,m=window_fixture();v.loc[v.width.eq(10),'value']=.2
    with self.assertRaises(ValueError):build_windows(v,m,['f'])
 def test_window_label_mismatch(self):
    v,m=window_fixture();v.loc[0,'label']=1
    with self.assertRaises(ValueError):build_windows(v,m,['f'])
 def test_future_guard(self):
    v,m=window_fixture();m.loc[0,'hour']='2025-01-01';v.loc[0,'hour']='2025-01-01'
    with self.assertRaises(ValueError):build_windows(v,m,['f'])
 def test_zero_den_stays_nan(self):
    v,m=window_fixture();v['numerator']=0;v['denominator']=0;v['value']=np.nan;v['status']='zero';b,_,_=build_windows(v,m,['f']);self.assertTrue(b[10][1].isna().all().all())
 def test_split_disjoint(self):
    m,_,_=fixture()
    for tr,va,a in split(m):
        self.assertLess(m.iloc[tr].end.max(),m.iloc[va].start.min());self.assertTrue(a['fit_possible']);self.assertTrue(a['auc_possible'])
 def test_purge_straddle(self):
    m,_,_=fixture(40);m.loc[10,'start']=m.loc[9,'start']
    tr,va,a=split(m)[0];self.assertNotIn(10,va);self.assertEqual(a['boundary_purged'],1)
 def test_duplicate_game_raises(self):
    m,_,_=fixture(40);m.at[11,'ids']=['g0']
    with self.assertRaises(ValueError):split(m)
 def test_shared_hour_raises(self):
    m,_,_=fixture(40);m.at[11,'hours']=[m.iloc[0].start]
    with self.assertRaises(ValueError):split(m,hours=list(m.start))
 def test_single_class_metrics(self):
    a=metrics(np.zeros(12),np.ones(12)*.2)
    self.assertTrue(np.isnan(a['roc_auc']));self.assertTrue(np.isnan(a['pr_auc_ap']));self.assertTrue(np.isnan(a['balanced_accuracy']));self.assertTrue(np.isnan(a['f1']))
 def test_metrics_perfect(self):
    a=metrics([0,0,1,1],[.1,.2,.8,.9]);self.assertEqual(a['roc_auc'],1);self.assertEqual(a['pr_auc_ap'],1);self.assertEqual(a['tn'],2)
 def test_native_missing(self):
    m,x,_=fixture();x.loc[::4,'noise']=np.nan;b=fit(x,m.label);self.assertTrue(np.isfinite(b.predict(x)).all());self.assertTrue(x.noise.isna().any())
 def test_shap_additivity(self):
    m,x,_=fixture();b=fit(x,m.label);self.assertTrue(np.allclose(b.predict(x,pred_contrib=True).sum(axis=1),b.predict(x,raw_score=True)))
 def test_quality_does_not_use_group_difference(self):
    m,x,d=fixture();q,_=quality_select(x,d,m.label,{'signal','noise'});self.assertEqual(set(q),{'signal','noise'})
 def test_quality_excludes_low_exposure(self):
    m,x,d=fixture();d['signal']=0;q,t=quality_select(x,d,m.label,{'signal','noise'});self.assertNotIn('signal',q);self.assertIn('noise',q)
 def test_quality_excludes_unverified(self):
    m,x,d=fixture();q,_=quality_select(x,d,m.label,set());self.assertEqual(q,[])
 def test_quality_fold_local(self):
    m,x,d=fixture();q,_=quality_select(x.iloc[:80],d.iloc[:80],m.label[:80],set(x));x.iloc[80:]=100;qq,_=quality_select(x.iloc[:80],d.iloc[:80],m.label[:80],set(x));self.assertEqual(q,qq)
 def test_performance_selection(self):
    m,x,_=fixture();q,_,ia,_=performance_select(m,x,m.label);self.assertIn('signal',q);self.assertEqual(len(ia),2);self.assertNotIn('empty',q)
 def test_no_inner_both_classes(self):
    m,x,_=fixture();m['label']=0;q,_,_,reason=performance_select(m,x,m.label);self.assertEqual(q,[]);self.assertTrue(reason)
 def test_permutation_single(self):
    m,x,_=fixture();b=fit(x,m.label);t=permutation(b,x,np.zeros(len(x)));self.assertTrue(t.permutation_auc.isna().all())
 def test_audit_requires_nonzero_independent_match(self):
    with tempfile.TemporaryDirectory() as t:
      p=Path(t);(p/'summary.json').write_text(json.dumps(dict(games=1,independent_mismatches=0,saved_mismatches=0)))
      pd.DataFrame([dict(audit_status='match',feature='yes',recorded=json.dumps(dict(denominator=1))),dict(audit_status='match',feature='no',recorded=json.dumps(dict(denominator=0)))]).to_csv(p/'independent_checks.csv',index=False)
      pd.DataFrame(dict(match=[True])).to_csv(p/'saved_counter_checks.csv',index=False)
      pool,_=audit_receipt(p);self.assertEqual(pool,{'yes'})
 def test_run_synthetic(self):
    from run_models import execute
    m,x,d=fixture(160)
    with tempfile.TemporaryDirectory() as t:
      execute({10:(m,x,d),20:(m,x,d)},['signal','noise'],list(x),{'signal','noise'},list(m.start),t)
      a=pd.read_csv(Path(t)/'model_metrics.csv');self.assertEqual(len(a),30)
      self.assertTrue(((a.model=='D')&(a.status=='ok')).any())
      predictions=pd.read_csv(Path(t)/'predictions.csv')
      for _,g in predictions.groupby(['width','fold']):
          sets=g.groupby('model').window_id.apply(set).tolist();self.assertTrue(all(s==sets[0] for s in sets))
      self.assertTrue((Path(t)/'report_ja.md').exists());self.assertTrue(list((Path(t)/'shap').glob('*.csv')))

if __name__=='__main__':unittest.main()
