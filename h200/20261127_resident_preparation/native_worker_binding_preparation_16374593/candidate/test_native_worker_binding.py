from types import SimpleNamespace
import unittest
from native_worker_binding import bind


class Binding(unittest.TestCase):
    def objects(self):
        cuda=SimpleNamespace(stream='primary');history=[]
        cuda.current_stream=lambda:cuda.stream
        def set_stream(value):cuda.stream=value;history.append(('stream',value))
        cuda.set_stream=set_stream
        green=SimpleNamespace(set_context=lambda:history.append(('push',)),pop_context=lambda:history.append(('pop',)))
        engine=SimpleNamespace(step=lambda:('original',cuda.stream))
        proof=lambda stream:dict(green_context_id=7 if stream=='green' else None,actual_sm_count=80 if stream=='green' else 132)
        return engine,SimpleNamespace(cuda=cuda),green,history,proof

    def test_every_step_is_bound_and_primary_stream_restored_without_placement_claim(self):
        engine,torch,green,history,proof=self.objects();original=engine.step
        with bind(engine,torch,green,'green',proof('green'),proof) as state:
            for _ in range(3):
                self.assertEqual(engine.step(),('original','green'));self.assertEqual(torch.cuda.stream,'primary')
        self.assertIs(engine.step,original);self.assertEqual(state['calls'],3)
        self.assertEqual(sum(row==('push',) for row in history),3)
        self.assertEqual(sum(row==('pop',) for row in history),3)
        self.assertFalse(state['actual_decoder_placement_verified']);self.assertIsNone(state['clean_decoder_GPU_step_ms'])

    def test_failure_restores_original_context_and_method(self):
        engine,torch,green,history,proof=self.objects()
        def failure():raise ValueError('native failure')
        engine.step=failure
        with self.assertRaisesRegex(ValueError,'native failure'):
            with bind(engine,torch,green,'green',proof('green'),proof):engine.step()
        self.assertIs(engine.step,failure);self.assertEqual(torch.cuda.stream,'primary')
        self.assertEqual(sum(row==('push',) for row in history),sum(row==('pop',) for row in history))

    def test_wrong_stream_resource_is_rejected_and_restored(self):
        engine,torch,green,history,proof=self.objects();wrong=dict(proof('green'),actual_sm_count=96)
        with self.assertRaises(AssertionError):
            with bind(engine,torch,green,'green',wrong,proof):engine.step()
        self.assertEqual(torch.cuda.stream,'primary')

    def test_stock_is_a_separate_control_without_green_push(self):
        engine,torch,green,history,proof=self.objects()
        with bind(engine,torch,None,'primary',proof('primary'),proof) as state:
            self.assertEqual(engine.step(),('original','primary'))
        self.assertFalse(any(row[0] in ('push','pop') for row in history))


if __name__=='__main__':unittest.main(verbosity=2)
