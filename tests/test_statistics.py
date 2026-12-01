import unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from statistical_analysis import exact_mcnemar, holm_adjust, cluster_bootstrap, analyse
from asr_quality import edit_distance
class StatisticsTests(unittest.TestCase):
    def test_mcnemar_discordance(self):
        b,c,p=exact_mcnemar([1,1,1,1,0,0],[0,0,0,0,1,0]);self.assertEqual((b,c),(4,1));self.assertAlmostEqual(p,0.375)
    def test_holm(self):
        np.testing.assert_allclose(holm_adjust([.04,.01,.03]),[.06,.03,.06])
    def test_cluster(self):
        ci=cluster_bootstrap([1,1,0,0],[0,1,0,1],['a','a','b','b'],200,42)
        self.assertEqual(ci.shape,(2,3))
    def test_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'EYASE'
            for model in ('late_fusion','audio_only','text_only','spectrogram_only','early_fusion'):
                folder=root/model;folder.mkdir(parents=True)
                pd.DataFrame({'utterance_id':['1','2'],'speaker':['a','b'],'true_label':[0,1],'predicted_label':[0,1]}).to_csv(folder/'outer_predictions.csv',index=False)
            with self.assertRaises(ValueError):analyse('EYASE',tmp,n_boot=20)
    def test_edit(self):self.assertEqual(edit_distance(['a','b'],['a','c']),1)
if __name__=='__main__':unittest.main()
