"""Execute the wrapper's real 64-step interception against CPU-only fakes."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch
import shoreline_decode


class Ordinary(unittest.TestCase):
    def run_case(self,ordinary=False,empty=False):
        baseline=ModuleType('controlled_vllm_experiments')
        worker=ModuleType('shoreline_worker');worker.ACTIVE_WORKERS=[];worker.install_ranges=lambda _:None
        metadata=ModuleType('h200_worker_metadata');software=ModuleType('software_decode_experiments')
        software.dump=lambda *a:None
        baseline.cleanup_owned_engine=lambda *a:None
        events=[];stack=[]
        class Event:
            def __init__(self,**kwargs):self.recorded=False;events.append(self)
            def record(self):self.recorded=True
            def elapsed_time(self,other):
                assert self.recorded and other.recorded
                return 3.
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,synchronize=lambda:None,
            nvtx=SimpleNamespace(range_push=lambda text:stack.append(text),range_pop=lambda:stack.pop())))
        count=[0]
        def step():
            count[0]+=1
            return [SimpleNamespace(request_id='request',outputs=[SimpleNamespace(token_ids=list(range(count[0])))])]
        engine=SimpleNamespace(step=step)
        def original(engine,prompts,sampling,*args):
            for _ in range(sampling.max_tokens):engine.step()
            return {'actual_steps':count[0]}
        baseline.run_trial=original
        result=[]
        with tempfile.TemporaryDirectory() as folder:
            args=SimpleNamespace(ordinary_control=ordinary,empty_layer_events=empty,external_profiler=True)
            baseline.main=lambda a:result.append(baseline.run_trial(engine,[[1]*4096],SimpleNamespace(max_tokens=64),'measured0',torch,Path(folder)))
            modules={'controlled_vllm_experiments':baseline,'h200_worker_metadata':metadata,
                'shoreline_worker':worker,'software_decode_experiments':software}
            if empty:
                class LLM:pass
                modules['vllm']=SimpleNamespace(LLM=LLM)
            with patch.dict(sys.modules,modules),patch.dict('os.environ',{}):shoreline_decode.main(args)
        self.assertIs(engine.step,step);self.assertFalse(stack)
        return result[0],events,args

    def test_ordinary_option_really_collects_all_three_windows(self):
        result,events,args=self.run_case(ordinary=True)
        self.assertFalse(args.external_profiler)
        self.assertEqual(result['actual_steps'],64)
        self.assertEqual([r['ticks'] for r in result['ordinary_decode_windows']],[[4,5,6],[31,32,33],[60,61,62]])
        self.assertEqual(result['selected_three_step_event_interval']['timed_tokens'],3)
        self.assertEqual(len(events),6);self.assertTrue(all(e.recorded for e in events))

    def test_default_unprofiled_route_remains_original(self):
        result,events,_=self.run_case()
        self.assertEqual(result,{'actual_steps':64});self.assertEqual(events,[])

    def test_empty_layer_control_also_observes_steps(self):
        result,events,_=self.run_case(empty=True)
        self.assertEqual(len(result['ordinary_decode_windows']),3);self.assertEqual(len(events),6)


if __name__=='__main__':unittest.main()
