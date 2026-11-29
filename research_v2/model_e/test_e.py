import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from selection import rank_features,choose,histograms
from data import split
from models import metrics

def sample(n=80):
    y=np.arange(n)%2;rng=np.random.default_rng(8);h=list(pd.date_range('2020-01-01',periods=n,freq='h'))
    m=pd.DataFrame(dict(window_id=[f'w{i}' for i in range(n)],label=y,start=h,end=h,ids=[[f'g{i}'] for i in range(n)],hours=[[v] for v in h]))
    x=pd.DataFrame({f'F{i:02d}':np.clip(.2+.4*y+rng.normal(0,.1+i*.005,n),0,1) for i in range(25)})
    d=pd.DataFrame(10.,index=x.index,columns=x.columns);kinds={f:'ratio' for f in x}
    return m,x,d,kinds

class Tests(unittest.TestCase):
 def test_formula(self):
    x=pd.DataFrame({'f':[0.,2.]*5+[4.,6.]*5});den=x*0+5;y=[0]*10+[1]*10
    t,_=rank_features(x,den,y,{'f':'quantity'});r=t.iloc[0]
    self.assertAlmostEqual(r.low_mean,1);self.assertAlmostEqual(r.high_mean,5);self.assertAlmostEqual(r.low_variance,10/9)
    self.assertAlmostEqual(r.separation_score,4/np.sqrt(10/9));self.assertTrue(r.eligible)
 def test_missing_threshold(self):
    x=pd.DataFrame({'f':np.arange(40,dtype=float)});x.loc[:5,'f']=np.nan;y=[0]*20+[1]*20
    t,_=rank_features(x,x*0+5,y,{'f':'quantity'});self.assertTrue(t.iloc[0].eligible)
    x.loc[6,'f']=np.nan;t,_=rank_features(x,x*0+5,y,{'f':'quantity'});self.assertFalse(t.iloc[0].eligible)
 def test_count_threshold(self):
    x=pd.DataFrame({'f':range(19)});t,_=rank_features(x,x*0+5,[0]*9+[1]*10,{'f':'quantity'});self.assertFalse(t.iloc[0].eligible)
 def test_opportunity_threshold(self):
    m,x,d,k=sample();d['F00']=4.99;t,_=rank_features(x,d,m.label,k);self.assertFalse(t.set_index('feature').loc['F00','eligible'])
 def test_zero_sd_same(self):
    x=pd.DataFrame({'f':[.2]*20});t,_=rank_features(x,x*0+5,[0]*10+[1]*10,{'f':'ratio'});self.assertEqual(t.iloc[0].separation_score,0)
 def test_zero_sd_distinct(self):
    x=pd.DataFrame({'f':[0.]*10+[1.]*10});t,_=rank_features(x,x*0+5,[0]*10+[1]*10,{'f':'ratio'});self.assertEqual(t.iloc[0].separation_score,np.inf);self.assertTrue(t.iloc[0].zero_sd_flag)
 def test_all_missing(self):
    x=pd.DataFrame({'f':[np.nan]*20});t,_=rank_features(x,x*0,[0]*10+[1]*10,{'f':'ratio'});self.assertEqual(choose(t,10),[])
 def test_overlap(self):
    self.assertEqual(histograms([.1,.2],[.1,.2],'ratio')[-1],1);self.assertEqual(histograms([0,0],[1,1],'ratio')[-1],0)
 def test_no_correlation_exclusion(self):
    m,x,d,k=sample();x['F01']=x['F00'];t,_=rank_features(x,d,m.label,k);self.assertEqual(len(choose(t,100)),25)
 def test_scale_invariance(self):
    m,x,d,k=sample();a,_=rank_features(x,d,m.label,k);b,_=rank_features(x*10,d,m.label,{f:'quantity' for f in x})
    self.assertTrue(np.allclose(a.set_index('feature').sort_index().separation_score,b.set_index('feature').sort_index().separation_score))
 def test_ties_id_order(self):
    x=pd.DataFrame({'b':[.2]*20,'a':[.2]*20});t,_=rank_features(x,x*0+5,[0]*10+[1]*10,{'a':'ratio','b':'ratio'});self.assertEqual(choose(t,5),['a','b'])
 def test_validation_never_used(self):
    m,x,d,k=sample();tr,va,_=split(m)[-1];a,_=rank_features(x.iloc[tr],d.iloc[tr],m.iloc[tr].label,k);x.iloc[va]=1.
    b,_=rank_features(x.iloc[tr],d.iloc[tr],m.iloc[tr].label,k);pd.testing.assert_frame_equal(a,b)
 def test_end_to_end(self):
    from study_e import execute
    m,x,d,k=sample(120);f=split(m)[-1];tr,va,a=f;old=[];pred=[]
    for name in 'ABCD':
        old.append(dict(width=10,fold=a['fold'],model=name,status='ok',**metrics(m.iloc[va].label,np.repeat(.5,len(va)))))
        for r in m.iloc[va].itertuples():pred.append(dict(width=10,fold=a['fold'],model=name,window_id=r.window_id,label=r.label,probability=.5))
    defs=pd.DataFrame(dict(feature=list(x),japanese_name=list(x),kind='ratio',definition='synthetic'))
    with tempfile.TemporaryDirectory() as tmp:
        with patch('study_e.split',return_value=[f]):execute({10:(m,x,d)},list(x),k,defs,list(m.start),pd.DataFrame(pred),pd.DataFrame(old),tmp)
        p=Path(tmp);s=pd.read_csv(p/'model_metrics.csv');self.assertEqual(len(s),10)
        self.assertEqual(set(s[s.model.str.startswith('E')].actual_k),{5,10,20})
        self.assertTrue((p/'selected_feature_definitions.csv').exists());self.assertTrue((p/'report_ja.md').exists())
        self.assertTrue(list((p/'figures').glob('histograms*.png')))

if __name__=='__main__':unittest.main()
