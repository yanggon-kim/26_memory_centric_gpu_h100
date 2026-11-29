"""Two real CPU processes exercise pipeline metadata and request accounting."""
from concurrent.futures import ProcessPoolExecutor
import tempfile
import time
import unittest
from native_offered_loop import capture
from native_offered_channel import Channel
from test_native_offered_loop import Engine


def run_role(args):
    role,folder,start=args
    engine=Engine(time);channel=Channel(folder,role,'a'*64,['a','b','c'])
    requests=[dict(id='a',offered_s=0.),dict(id='b',offered_s=0.),dict(id='c',offered_s=.2)]
    return capture(role,engine,requests,[7]*4,list(range(64)),lambda count:count,channel,
        start,3.,lambda ledger:None,clock=time)


class PairedCPU(unittest.TestCase):
    def test_consumer_progresses_while_producer_waits_for_later_arrival(self):
        with tempfile.TemporaryDirectory() as folder,ProcessPoolExecutor(max_workers=2) as pool:
            start=time.monotonic_ns()+300_000_000
            producer,consumer=list(pool.map(run_role,[('producer',folder,start),('consumer',folder,start)]))
            self.assertEqual(producer['completed_count'],3);self.assertEqual(consumer['completed_count'],3)
            self.assertLess(consumer['requests']['a']['finished_s'],producer['requests']['c']['token_observed_s'][0])
            self.assertEqual(consumer['requests']['c']['offered_s'],.2)
            for rid in ('a','b','c'):
                self.assertEqual(consumer['requests'][rid]['output_ids'],list(range(64)))
                self.assertEqual(len(consumer['requests'][rid]['inter_token_s']),63)
                self.assertEqual(consumer['requests'][rid]['token_observed_s'][0],producer['requests'][rid]['token_observed_s'][0])
            self.assertFalse(consumer['transfer_drain_verified'])
            self.assertFalse(consumer['quantitative_qualified'])


if __name__=='__main__':unittest.main()
