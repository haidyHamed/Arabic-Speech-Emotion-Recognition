import unittest
import numpy as np
import pandas as pd
from strict_loso import split

class SplitTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({'speaker':['A','A','B','B','C','C'],'transcript_group':['shared','a','shared','b','c','d'],'y':[0,1,0,1,0,1]})
    def test_outer_transcript_removal_preserves_test(self):
        train,test,removed=split(self.df,'speaker',np.array([0,1,4,5]),np.array([2,3]),True)
        self.assertEqual(removed,1)
        self.assertEqual(test.tolist(),[2,3])
        self.assertEqual(train.tolist(),[1,4,5])
    def test_inner_speaker_overlap_rejected(self):
        with self.assertRaises(AssertionError): split(self.df,'speaker',[0,1,2,3],[1,4],True)
    def test_audio_keeps_repeated_text(self):
        train,test,removed=split(self.df,'speaker',[0,1,4,5],[2,3],False)
        self.assertEqual(removed,0)
        self.assertEqual(len(train),4)

if __name__=='__main__': unittest.main()
