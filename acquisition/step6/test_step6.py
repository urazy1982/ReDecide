import unittest,tempfile
from statistics6 import *
from common import *
class Tests(unittest.TestCase):
 def test_t(self):self.assertAlmostEqual(tcrit(9),2.2621571628,places=7)
 def test_pseudovalues(self):
  m=np.array([[0,2,1],[2,0,3],[1,3,0]])
  x=jackknife(m,4);self.assertEqual(x['numerator'],6);self.assertEqual(x['denominator'],12);self.assertAlmostEqual(np.mean(x['process_values']),.5)
 def test_zero(self):
  x=jackknife(np.zeros((10,10),dtype=int),1024);self.assertEqual(x['ci95'],[0,0])
 def test_welch(self):
  x=welch([1,2,3],[0,1,2]);self.assertAlmostEqual(x['estimate'],1);self.assertAlmostEqual(x['df'],4)
 def test_score_gate(self):
  p={'id':'x','ids':[1,2],'input_sha256':tokenhash([1,2]),'option_ids':[7,8]}
  r={'id':'x','pass_index':0,'route':'B','input_sha256':p['input_sha256'],'option_ids':[7,8],'api':'prompt_logprob_token_ids','realized_input_sha256':tokenhash([1,2,7]),'appended_token_id':7,'matrix_shape':[1,2],'prompt_logprob_start':1,'scored_position':2,'option_logprobs':[-2.,-2.]}
  with tempfile.TemporaryDirectory() as t:
   f=Path(t)/'r';f.write_text(json.dumps(r)+'\n');self.assertEqual(check_rows(f,[p],'B'),1)
   for k,v in [('option_ids',[8,7]),('scored_position',1),('option_logprobs',[float('nan'),0])]:
    f.write_text(json.dumps({**r,k:v})+'\n')
    with self.assertRaises(AssertionError):check_rows(f,[p],'B')
if __name__=='__main__':unittest.main()
