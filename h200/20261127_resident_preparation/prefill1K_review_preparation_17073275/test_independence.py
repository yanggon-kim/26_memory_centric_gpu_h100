import copy,hashlib,importlib.util,json,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
parent=module('independent_parent_provenance',HERE/'parent_provenance.py')
physical=module('independent_physical_reader',HERE/'read_physical.py')
class Independent(unittest.TestCase):
 def test_pending_parent_rejected_before_constructing_any_run_input_reader(self):
  with patch.object(parent.contracts.subprocess,'check_output',return_value='17073275|PENDING|0:0\n'),patch.object(parent.retained,'Inputs') as inputs:
   with self.assertRaises(AssertionError):parent.review_provenance(Path('/unread-parent'),Path('/unread-owner'),'17073275',Path('/unread-declaration'),'stock')
   inputs.assert_not_called()
 def test_known_archived_outer_failure_remains_rejected_by_original_helper(self):
  closeout=PREP/'allocation_closeout_17061439/environment/accounting.txt'
  parent.contracts.terminal(closeout.read_text(),'17061439')
  rows=json.loads((PREP/'finite_outer_hook_diagnosis_17061439/results/all_arms.json').read_text())['rows']
  row=next(r for r in rows if r['arm']=='stock' and r['role']=='producer')
  source=Path(row['source']);raw=source.read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),row['source_sha256'])
  helper=PREP/'source_epoch_preservation_0cc8_17061439/numerical/scripts/h200_finite_eager_semantics.py'
  declaration=json.loads((PREP/'source_epoch_preservation_0cc8_17061439/results/source_declaration.json').read_text())
  self.assertEqual(hashlib.sha256(helper.read_bytes()).hexdigest(),declaration['numerical_files']['scripts/h200_finite_eager_semantics.py'])
  old=module('retained_strict_protocol_v1_helper',helper)
  data=json.loads(raw);result=old.coverage(data['collector'],'producer')
  self.assertEqual(result,data['coverage']);self.assertFalse(result['all_expected_callbacks_observed'])
  self.assertEqual(result['count_mismatches'],[dict(module='model',observed=0,expected=2)])
 def test_nonfinite_or_boolean_counter_cannot_qualify_physical_total(self):
  values={0:{'dram__bytes_read.sum':100.,'dram__bytes_write.sum':0.,'lts__t_bytes.sum':200.,'gpu__time_duration.sum':5.}}
  self.assertTrue(physical.positive_metrics(values))
  for key in values[0]:
   for bad in (float('inf'),float('-inf'),float('nan'),True):
    changed=copy.deepcopy(values);changed[0][key]=bad
    with self.assertRaises(AssertionError):physical.positive_metrics(changed)
if __name__=='__main__':unittest.main(verbosity=2)
