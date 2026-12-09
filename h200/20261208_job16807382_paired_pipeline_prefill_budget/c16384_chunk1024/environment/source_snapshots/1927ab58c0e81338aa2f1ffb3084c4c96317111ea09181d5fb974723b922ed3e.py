import unittest
from h200_quota_guard import parse_quota,evaluate

class QuotaTests(unittest.TestCase):
    def row(self,used,soft=1000000,hard=1000000):
        return 'Disk quotas for usr 3449576:\nFilesystem kbytes bquota blimit bgrace files iquota ilimit igrace\n/storage/scratch1 791673856 16106127360 16106127360 - %s %s %s -\n'%(used,soft,hard)
    def test_low_inode_rejection_despite_free_bytes(self):
        d=evaluate(self.row(996986),'/storage/scratch1',10000)
        self.assertEqual((d['status'],d['files_available']),('rejected',3014))
    def test_accept_exact_floor(self):
        self.assertEqual(evaluate(self.row(990000),'/storage/scratch1',10000)['status'],'passed')
    def test_wrapped_row_and_star(self):
        out=self.row('990001*').replace('/storage/scratch1 ','/storage/scratch1\n')
        self.assertEqual(evaluate(out,'/storage/scratch1',10000)['status'],'rejected')
    def test_lower_finite_limit(self):
        self.assertEqual(parse_quota(self.row(990000,0,1000000),'/storage/scratch1')['files_available'],10000)
        self.assertEqual(parse_quota(self.row(990000,995000,1000000),'/storage/scratch1')['files_available'],5000)
    def test_bad_unknown_and_unlimited_reject(self):
        for out in ['timeout',self.row('invalid'),self.row(10,0,0)]:
            with self.assertRaises(ValueError):evaluate(out,'/storage/scratch1',10000)
    def test_no_lowered_campaign_floor(self):
        with self.assertRaises(ValueError):evaluate(self.row(10),'/storage/scratch1',9999)

if __name__=='__main__':unittest.main()
