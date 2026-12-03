"""Regression checks for calendar, cohort, missingness and exact matched windows."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from population import CONDS, END, ledger, windows
from scoring import masks, score
from features import aggregate
from replay import BASE, FEATURES, IDS
from extract_ext import new_counter


class SensitivityTest(unittest.TestCase):
    def test_three_label_definitions_and_barriers(self):
        d=pd.DataFrame({"game_id":[str(i) for i in range(40)],
                        "hour":pd.date_range("2021-01-01",periods=40,freq="h"),
                        "dan":[16]*10+[17]*10+[18]*10+[16]*10,"go":169})
        cut=d.hour.min()-pd.Timedelta(hours=1)
        expected=[(1,1),(2,1),(1,2)]
        d.loc[35,"go"]=41
        for c,(lo,hi) in zip(CONDS,expected):
            w,count=windows(d,cut,set(),27,c)
            self.assertEqual((count["windows_low"],count["windows_high"]),(lo,hi))
            self.assertFalse(any("35" in ids for ids in w.ids))
        w,_=windows(d,cut,{"12"},27,"eight_high")
        self.assertFalse(any("12" in ids for ids in w.ids))

    def test_same_ids_and_labels_required(self):
        def frame(*rows):return pd.DataFrame(rows,columns=["ids","label"])
        data={"baseline":frame((("a","b"),0),(("c","d"),1)),
              "eight_low":frame((("b","a"),0),(("c","d"),0)),
              "eight_high":frame((("a","b"),0),(("x","d"),1))}
        view=masks(data)
        for c in CONDS:
            self.assertEqual(view[c]["common_three"].tolist(),[True,False])
        self.assertTrue(np.isnan(score(np.array([1,1]),np.array([.2,.8]),"")["roc_auc"]))
        self.assertEqual(score(np.array([0,1]),None,"no eligible training features")["status"],
                         "no eligible training features")

    def test_equal_hour_kept_together(self):
        cut=pd.Timestamp("2021-01-01")
        d=pd.DataFrame(dict(game_id=list(map(str,range(11))),hour=[cut+pd.Timedelta(hours=1)]*11,
                            go=169,dan=17))
        w,_=windows(d,cut,set(),27,"eight_low")
        self.assertTrue(w.empty)

    def test_no_final_payload_read(self):
        # Grossly invalid post-cutoff member content is never passed to the header reader.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"n30.zip"
            times=pd.date_range(end=END-pd.Timedelta(hours=1),periods=1500,freq="h")
            with ZipFile(path,"w") as z:
                for t in [*times,END,END+pd.Timedelta(hours=1)]:
                    z.writestr(t.strftime("%Y%m%d%H")+"gm-0000-0000-test.mjlog",b"invalid")
            roster=pd.DataFrame({"cutoff_1500th_hour_resolved":[str(times[-1])]},index=[30])
            with patch("population.header",return_value=(169,0,17)) as reader:
                d,_=ledger(30,path,roster)
                self.assertEqual(reader.call_count,1)
                self.assertEqual(d.hour.tolist(),[END])

    def test_denominators_and_unknowns(self):
        game={f:[1,2,"ok"] for f in BASE}
        for f in IDS:
            c=new_counter(f)
            for part in c["components"].values():
                part.update(n=2,sum=1,sum_sq=1)
            game[f]=[0,c["components"]]
        v,d=aggregate([game]*10,FEATURES)
        self.assertTrue(np.all(d==20))
        self.assertAlmostEqual(v[FEATURES.index("N04")],.5)
        game[BASE[0]]=[0,0,"unknown"]
        game["N04"][0]=1
        v,d=aggregate([game]*10,FEATURES)
        for f in [BASE[0],"N04"]:
            self.assertTrue(np.isnan(v[FEATURES.index(f)]) and np.isnan(d[FEATURES.index(f)]))


if __name__=="__main__":
    unittest.main()
