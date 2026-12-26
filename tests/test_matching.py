import sys,pathlib,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from matching import *
class TestMatching(unittest.TestCase):
 def setUp(self):
  self.t=[{'bbox':[0,0,10,10],'class':1,'fdi':36}]
 def candidate(self,conf=.8,cl=1,fdi=36,index=0):return {'bbox':[0,0,10,10],'class':cl,'fdi':fdi,'confidence':conf,'joint_confidence':conf,'original_index':index}
 def test_duplicates(self):
  m,t=match([self.candidate(.8,index=1),self.candidate(.9,index=0)],self.t);self.assertEqual(m.tolist(),[-1,0])
 def test_joint(self):
  c=self.candidate(fdi=35);self.assertEqual(match([c],self.t)[0].tolist(),[0]);self.assertEqual(match([c],self.t,joint=True)[0].tolist(),[-1])
 def test_multi_label(self):
  t=self.t+[dict(self.t[0],**{'class':2})];c=[self.candidate(cl=1),self.candidate(cl=2,index=1)];self.assertEqual(match(c,t)[0].tolist(),[0,1])
 def test_iou(self):
  self.assertEqual(iou([0,0,2,2],[0,0,2,2]),1);self.assertEqual(iou([0,0,1,1],[2,2,3,3]),0)
if __name__=='__main__':unittest.main()
