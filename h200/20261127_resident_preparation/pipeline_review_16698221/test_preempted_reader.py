"""Ensure interrupted captures cannot be promoted to a complete comparison."""
import copy
import unittest
from prefill_preempted_reader import interruption_gate

class Gates(unittest.TestCase):
    def setUp(self):
        self.outcome={'safe_to_archive':True,'children':[{'kind':'competition','exit_code':0},
            {'kind':'prefill_traffic','exit_code':-15}],
            'thermal_qualification':[{'passed':True,'blocked':None}]}
        self.rows=[{'acquisition':a,'condition':c} for a in (0,1) for c in ('whole','chunk256')]
    def test_retained_only(self):interruption_gate(self.outcome,self.rows,'PREEMPTED')
    def test_wrong_terminal_or_exit(self):
        with self.assertRaises(AssertionError):interruption_gate(self.outcome,self.rows,'RUNNING')
        d=copy.deepcopy(self.outcome);d['children'][1]['exit_code']=0
        with self.assertRaises(AssertionError):interruption_gate(d,self.rows,'PREEMPTED')
    def test_missing_duplicate_or_complete(self):
        for rows in (self.rows[:-1],self.rows[:-1]+[self.rows[0]],self.rows+[{'acquisition':2,'condition':c} for c in ('whole','chunk256')]):
            with self.assertRaises(AssertionError):interruption_gate(self.outcome,rows,'PREEMPTED')
    def test_unsafe_or_thermal(self):
        for key,value in [('safe_to_archive',False),('thermal_qualification',[{'passed':False,'blocked':'thermal'}])]:
            d=copy.deepcopy(self.outcome);d[key]=value
            with self.assertRaises(AssertionError):interruption_gate(d,self.rows,'PREEMPTED')

if __name__=='__main__':unittest.main()
