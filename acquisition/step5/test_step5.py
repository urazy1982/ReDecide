import unittest,tempfile,json
from unittest.mock import patch
import controller
from pathlib import Path
from common import *
from analyze_step5 import score
class Tests(unittest.TestCase):
    def setUp(self):
        self.item={'id':'x','ids':[1,2,3],'input_sha256':tokenhash([1,2,3]),'option_ids':[8,7]}
        self.row={'id':'x','input_sha256':self.item['input_sha256'],'option_ids':[8,7],'pass_index':0,'route':'B','option_logprobs':[-2.,-2.],'api':'prompt_logprob_token_ids','realized_input_sha256':tokenhash([1,2,3,8]),'appended_token_id':8,'matrix_shape':[1,2],'prompt_logprob_start':2,'scored_position':3}
    def check(self,r):validate_row(r,self.item,0,'B','matrix')
    def test_index_order(self):
        self.check(self.row)
        for k,v in [('scored_position',2),('prompt_logprob_start',3),('option_ids',[7,8]),('matrix_shape',[2,1]),('appended_token_id',7),('pass_index',1),('id','y')]:
            with self.assertRaises(AssertionError):self.check({**self.row,k:v})
    def test_ties(self):self.assertEqual(score([-2.,-2.]),'A')
    def test_missing_nonfinite(self):
        for s in ([-2.],[float('nan'),-1.],[-2.,float('inf')]):
            with self.assertRaises(AssertionError):self.check({**self.row,'option_logprobs':s})
    def test_seal_resume(self):
        with tempfile.TemporaryDirectory() as p:
            d=Path(p); rec=d/'records.jsonl';rec.write_text(json.dumps(self.row)+'\n')
            put(d/'meta.json',{'pid':123})
            put(d/'accepted.json',{'records_sha256':sha(rec),'hashes':{'meta.json':sha(d/'meta.json')},'rows':1,'routes':'B','b_api':'matrix'})
            first=verify_seal(d,[self.item],'B','matrix')
            self.assertEqual(first,verify_seal(d,[self.item],'B','matrix'))
            rec.write_text(rec.read_text()+'\n')
            with self.assertRaises(AssertionError):verify_seal(d,[self.item],'B','matrix')
    def test_controller_skips_accepted(self):
        with tempfile.TemporaryDirectory() as p:
            r=Path(p);d=r/'starts'/'test';d.mkdir(parents=True);(r/'inputs').mkdir()
            put(r/'inputs'/'primary-inputs.json',[self.item])
            rec=d/'records.jsonl';rec.write_text(json.dumps(self.row)+'\n')
            seal={'records_sha256':sha(rec),'hashes':{},'rows':1,'routes':'B','b_api':'matrix'}
            put(d/'accepted.json',seal)
            with patch.object(controller,'R',r),patch.object(controller,'check_gpu',side_effect=AssertionError('must not launch')):
                self.assertEqual(controller.run({'id':'test','routes':'B','precision':'BF16'},'primary','matrix'),seal)
    def test_grid(self):
        with tempfile.TemporaryDirectory() as p:
            q=Path(p)/'records.jsonl';q.write_text((json.dumps(self.row)+'\n')*2)
            with self.assertRaises(AssertionError):validate_records(q,[self.item],'BB','matrix')
if __name__=='__main__':unittest.main()
