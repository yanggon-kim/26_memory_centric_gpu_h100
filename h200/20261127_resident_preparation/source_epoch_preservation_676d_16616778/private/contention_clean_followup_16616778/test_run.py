import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('clean_followup', Path(__file__).with_name('run.py'))
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class Admission(unittest.TestCase):
    def inputs(self):
        return [dict(status='three_treatment_GPU_pilot_passed', rows=[dict(treatment=t, clock=dict(passed=True), placement_passed=True) for t in ('idle','memory100','arithmetic100')]),
                dict(status='contention_GPU_pilot_passed_quant_pending'), dict(status='idle'), [], False]

    def test_orders_cover_exact_three_paired_acquisitions(self):
        self.assertEqual([module.order(a) for a in range(3)], [('idle','memory100'),('memory100','idle'),('idle','memory100')])
        with self.assertRaises(AssertionError): module.order(3)

    def test_ready(self): module.ready(*self.inputs())

    def test_active_child_or_gpu_rejected(self):
        for index,value in ((3,[123]),(4,True)):
            args=self.inputs();args[index]=value
            with self.assertRaises(AssertionError): module.ready(*args)

    def test_failed_clock_or_placement_rejected(self):
        for key in ('clock','placement_passed'):
            args=self.inputs();args[0]['rows'][1][key]=dict(passed=False) if key=='clock' else False
            with self.assertRaises(AssertionError): module.ready(*args)

    def test_duplicate_missing_pilot_arm_rejected(self):
        args=self.inputs();args[0]['rows'][2]['treatment']='idle'
        with self.assertRaises(AssertionError): module.ready(*args)


if __name__ == '__main__': unittest.main()
