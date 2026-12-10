import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from error_analysis import analyse
from pairwise import group
def gt(annotations):return {'images':[{'id':1,'file_name':'a.png'}],'categories':[{'id':1},{'id':2}],'annotations':annotations}
def ann():return {'id':1,'image_id':1,'category_id':1,'bbox':[0,0,10,10]}
def pred(score=.25,cat=1,box=None):return {'image_id':1,'category_id':cat,'bbox':box or [0,0,10,10],'score':score}
class Matching(unittest.TestCase):
 def test_empty_predictions(self):self.assertEqual(analyse(gt([ann()]),[])[0]['FN'],1)
 def test_empty_ground_truth(self):self.assertEqual(analyse(gt([]),[pred()])[0]['FP'],1)
 def test_duplicate_competition(self):
  counts,_,matches,*_=analyse(gt([ann()]),[pred(.3),pred(.9)]);self.assertEqual((counts['TP'],counts['FP'],counts['duplicate']),(1,1,1));self.assertEqual(matches[1]['score'],.9)
 def test_wrong_class(self):
  counts,*_=analyse(gt([ann()]),[pred(cat=2)]);self.assertEqual((counts['FP'],counts['FN'],counts['wrong_class']),(1,1,1))
 def test_exact_boundaries(self):self.assertEqual(analyse(gt([ann()]),[pred(box=[0,0,5,10])])[0]['TP'],1)
 def test_below_confidence(self):self.assertEqual(analyse(gt([ann()]),[pred(score=.249999)])[0]['FN'],1)
 def test_invalid(self):
  with self.assertRaises(ValueError):analyse(gt([ann()]),[pred(box=[0,0,-1,1])])
 def test_groups(self):
  for x,y,expected in [(1,1,'A'),(1,0,'B'),(0,1,'C'),(0,0,'D')]:self.assertEqual(group(x,y),expected)
if __name__=='__main__':unittest.main()
