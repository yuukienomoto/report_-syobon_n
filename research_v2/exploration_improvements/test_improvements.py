import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from experiment import metrics,fit,predict,materialize,aggregate,tune_threshold,search,diagnostic_rows
from data import split

def fixture(n=120):
    rng=np.random.default_rng(15);y=np.arange(n)%2;h=list(pd.date_range('2020-01-01',periods=n*2,freq='h'))
    meta=pd.DataFrame(dict(window_id=[f'w{i}' for i in range(n)],label=y,start=h[::2],end=h[1::2],ids=[[f'g{2*i}',f'g{2*i+1}'] for i in range(n)],hours=[h[2*i:2*i+2] for i in range(n)]))
    single=pd.DataFrame(dict(signal=np.repeat(y,2)+rng.normal(0,.2,n*2),noise=rng.normal(size=n*2),label=np.repeat(y,2),hour=h),index=[f'g{i}' for i in range(n*2)])
    x=pd.DataFrame([single.loc[ids,['signal','noise']].mean() for ids in meta.ids]).reset_index(drop=True)
    return meta,x,single

class Tests(unittest.TestCase):
 def test_threshold_changes_not_auc(self):
    a=metrics([0,0,1,1],[.1,.3,.4,.6],.5);b=metrics([0,0,1,1],[.1,.3,.4,.6],.35)
    self.assertEqual(a['roc_auc'],b['roc_auc']);self.assertEqual(a['pr_auc_ap'],b['pr_auc_ap']);self.assertGreater(b['recall_high'],a['recall_high'])
 def test_matrix_normalization(self):
    r=metrics([0,0,1,1],[.1,.7,.2,.9]);self.assertEqual(r['tn']+r['fp']+r['fn']+r['tp'],4);self.assertEqual(r['tn_row_fraction']+r['fp_row_fraction'],1)
 def test_single_class(self):
    r=metrics([0,0],[.1,.2]);self.assertTrue(np.isnan(r['balanced_accuracy']));self.assertTrue(np.isnan(r['recall_high']))
 def test_aggregate_before_threshold(self):
    self.assertTrue(np.allclose(aggregate([.1,.7,.4,.8],[2,2]),[.4,.6]))
 def test_train_games_same_union(self):
    m,x,s=fixture();tr,va,_=split(m)[1];a,y,l=materialize(m.iloc[tr],x.iloc[tr],s,'game',['signal']);b,_,_=materialize(m.iloc[va],x.iloc[va],s,'game',['signal'])
    self.assertEqual(len(a),2*len(tr));self.assertFalse(set(a.index)&set(b.index));self.assertEqual(len(aggregate(y,l)),len(tr))
 def test_wrong_game_label(self):
    m,x,s=fixture();s.iloc[0,s.columns.get_loc('label')]=1
    with self.assertRaises(ValueError):materialize(m.iloc[:2],x.iloc[:2],s,'game',['signal'])
 def test_duplicate_game(self):
    m,x,s=fixture();m.at[1,'ids']=m.at[0,'ids']
    with self.assertRaises(ValueError):materialize(m.iloc[:2],x.iloc[:2],s,'game',['signal'])
 def test_median_training_only(self):
    x=pd.DataFrame(dict(a=[1,2,np.nan,5],empty=np.nan));model=fit(x,[0,0,1,1],'logistic',False,0)
    self.assertEqual(model['columns'],['a']);self.assertEqual(model['estimator'][0].statistics_[0],2);predict(model,pd.DataFrame(dict(a=[1000,np.nan],empty=[1,2])))
    self.assertEqual(model['estimator'][0].statistics_[0],2)
 def test_balanced_training(self):
    m,x,_=fixture();model=fit(x,m.label,'logistic',True,0);self.assertEqual(model['estimator'][-1].class_weight,'balanced')
 def test_native_nan(self):
    m,x,_=fixture();x.loc[::4,'noise']=np.nan;model=fit(x,m.label,'lgbm',False,0);self.assertTrue(np.isfinite(predict(model,x)).all())
 def test_threshold_fallback(self):
    t,_,reason=tune_threshold(pd.DataFrame());self.assertEqual(t,.5);self.assertTrue(reason)
 def test_threshold_oof(self):
    d=pd.DataFrame(dict(inner_fold=[1]*4,label=[0,0,1,1],probability=[.1,.2,.4,.5]));t,_,_=tune_threshold(d);self.assertIn(t,(.3,.4))
 def test_search_game(self):
    m,x,s=fixture();chosen,oof,_,audits,_=search(m,x,s,'game',['signal','noise'],'logistic',False)
    self.assertEqual(len(audits),2);self.assertTrue(len(oof[chosen])>0)
 def test_single_inner_fallback(self):
    m,x,s=fixture();m['label']=0;s['label']=0;chosen,oof,_,_,reason=search(m,x,s,'game',['signal'],'lgbm',False)
    self.assertEqual(chosen,0);self.assertTrue(oof[0].empty);self.assertIn('固定',reason)
 def test_missing_diagnostics(self):
    m,x,_=fixture();z=x.copy();z.loc[:30,'noise']=np.nan;r=diagnostic_rows(x,z,m.label,m.label);self.assertGreater(r[1]['validation_missing'],r[1]['train_missing'])
 def test_end_to_end(self):
    from runner import execute
    m,x,s=fixture();fold=split(m)[-1];tr,va,a=fold
    old=pd.DataFrame([dict(width=10,fold=a['fold'],model=name,window_id=r.window_id,label=r.label,probability=.5) for name in ('A','B') for r in m.iloc[va].itertuples()])
    with tempfile.TemporaryDirectory() as tmp:
      with patch('runner.split',return_value=[fold]):execute({10:(m,x,None)},s,['signal'],['signal','noise'],list(s.hour),old,tmp)
      p=Path(tmp);d=pd.read_csv(p/'metrics_comparison.csv');self.assertEqual(len(d),66)
      pred=pd.read_csv(p/'predictions.csv');self.assertEqual(pred.groupby('variant').size().nunique(),1)
      self.assertTrue((p/'comparison_to_previous.csv').exists());self.assertTrue(list((p/'figures').glob('confusion*.png')))
      self.assertTrue((p/'report_ja.md').exists())

if __name__=='__main__':unittest.main()
