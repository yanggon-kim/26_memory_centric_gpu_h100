import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS,ModuleType
import sys
import tempfile
import unittest
from unittest.mock import patch
from shoreline_exact_window import Windows


class FakeCUDA:
    def __init__(self):
        self.records=[];self.tick=lambda:None;self.stack=[];self.synchronizations=0;self.ready=True
        def push(name):self.records.append(('push',name,self.tick()));self.stack.append(name)
        def pop():
            name=self.stack.pop();self.records.append(('pop',name,self.tick()))
        self.nvtx=NS(range_push=push,range_pop=pop,mark=lambda name:self.records.append(('mark',name,self.tick())))
    def Event(self,enable_timing):
        assert enable_timing is True
        owner=self
        class Event:
            def record(self):owner.records.append(('event',id(self),owner.tick()))
            def query(self):return owner.ready
            def elapsed_time(self,end):return 3.0
        return Event()
    def synchronize(self):self.synchronizations+=1


class ExactWindow(unittest.TestCase):
    def execute(self,enabled=True,fail=None,wall_only=False,proof=False):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);cuda=FakeCUDA();result={};engine=NS(counter=0)
            def step():
                tick=engine.counter;engine.counter+=1
                cuda.records.append(('step',tick))
                count=tick+1 if not(fail=='outputs' and tick==5) else tick
                if fail=='engine' and tick==5:raise RuntimeError('original step failed')
                return [NS(request_id='trial_0',outputs=[NS(token_ids=list(range(count)))])]
            engine.step=step;cuda.tick=lambda:engine.counter
            def hardware():
                cuda.records.append(('clock',engine.counter))
                if fail=='hardware':raise RuntimeError('sampler failed')
                return dict(uuid='CPU-fake',sm_clock_mhz=1980,memory_clock_mhz=3201)
            def original(e,p,s,prefix,torch,out,sensor,profile,observer,sampler):
                for _ in range(64):e.step()
                torch.cuda.synchronize()
                return dict(fake_original=True)
            baseline=ModuleType('controlled_vllm_experiments');baseline.run_trial=original
            baseline.cleanup_owned_engine=lambda *args:None
            baseline.main=lambda a:result.update(baseline.run_trial(engine,[[1]*4],NS(max_tokens=64),'trial',NS(cuda=cuda),output,hardware_sampler=hardware))
            metadata=ModuleType('h200_worker_metadata');metadata.install_layer_ranges=lambda *args:None
            worker=ModuleType('shoreline_worker');worker.ACTIVE_WORKERS=[];worker.install_ranges=lambda *args:None
            def dump(path,value):Path(path).write_text(json.dumps(value))
            software=ModuleType('software_decode_experiments');software.dump=dump
            args=NS(window_endpoints=enabled,window_wall_control=wall_only,window_proof_ranges=proof,ordinary_control=True,generated_tokens=64,mode='timing',external_profiler=False)
            spec=importlib.util.spec_from_file_location('candidate_window_runner',Path(__file__).with_name('shoreline_decode.py'))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            error=None
            with patch.dict(sys.modules,controlled_vllm_experiments=baseline,h200_worker_metadata=metadata,shoreline_worker=worker,software_decode_experiments=software):
                try:module.main(args)
                except BaseException as exc:error=exc
            self.assertIs(engine.step,step,'engine hook must be restored on every exit')
            saved=json.loads((output/'trial_exact_windows.json').read_text()) if (output/'trial_exact_windows.json').exists() else None
            return result,cuda,saved,error

    def test_exact_64token_integration_records_three_windows_without_extra_sync(self):
        result,cuda,saved,error=self.execute();self.assertIsNone(error)
        windows=result['exact_decode_step_windows']['windows'];self.assertEqual(len(windows),3)
        self.assertEqual([r['ticks'] for r in windows],[[4,5,6],[31,32,33],[60,61,62]])
        self.assertEqual(cuda.synchronizations,1);self.assertEqual(cuda.stack,[])
        self.assertFalse(saved['extra_GPU_synchronization']);self.assertFalse(saved['per_step_file_writes'])
        for row in windows:
            self.assertEqual(row['timed_tokens'],3);self.assertEqual(row['gpu_event_ms'],3.)
            self.assertEqual([r['output_token_counts'] for r in row['ledger']],[[t+1] for t in row['ticks']])
            self.assertLessEqual(row['hardware_before_query']['end_unix_ns'],row['wall_start_unix_ns'])
            self.assertGreaterEqual(row['hardware_after_query']['start_unix_ns'],row['wall_end_unix_ns'])
            self.assertFalse(row['clean_timing_qualified']);self.assertIsNone(row['physical_bandwidth_GB_s'])
        kinds=[r[0] for r in cuda.records]
        self.assertEqual(kinds.count('clock'),6)

    def test_disabled_flag_preserves_existing_event_route(self):
        result,cuda,saved,error=self.execute(False);self.assertIsNone(error)
        self.assertNotIn('exact_decode_step_windows',result);self.assertIsNone(saved)
        self.assertFalse(any(r[0]=='clock' for r in cuda.records));self.assertEqual(cuda.synchronizations,1)

    def test_added_endpoints_keep_original_event_marker_positions(self):
        _,before,_,error=self.execute(False);self.assertIsNone(error)
        _,after,_,error=self.execute(True);self.assertIsNone(error)
        def sequence(cuda):
            return [(r[0],r[-1]) if r[0]=='event' else r for r in cuda.records if r[0]!='clock']
        self.assertEqual(sequence(before),sequence(after))

    def test_wall_control_omits_selected_events_without_losing_outputs_or_clocks(self):
        result,cuda,saved,error=self.execute(wall_only=True);self.assertIsNone(error)
        self.assertFalse(any(r[0]=='event' for r in cuda.records))
        self.assertFalse(saved['selected_GPU_events_recorded'])
        self.assertEqual(cuda.synchronizations,1)
        self.assertEqual(len(saved['windows']),3)
        for row in saved['windows']:
            self.assertIsNone(row['gpu_event_ms']);self.assertGreater(row['wall_ms'],0)
            self.assertEqual(row['hardware_before']['sm_clock_mhz'],1980)
            self.assertEqual(row['hardware_after']['memory_clock_mhz'],3201)
        self.assertTrue(all(r['gpu_event_ms'] is None for r in result['ordinary_decode_windows']))

    def test_profiling_markers_are_balanced_and_separate_from_clean_routes(self):
        for enabled,wall in ((False,False),(True,False),(True,True)):
            with self.subTest(enabled=enabled,wall=wall):
                result,cuda,saved,error=self.execute(enabled,wall_only=wall,proof=True)
                self.assertIsNone(error);self.assertEqual(cuda.stack,[])
                self.assertTrue(result['window_profile_annotations']['profiling_only'])
                marks=[r[1] for r in cuda.records if r[0]=='mark']
                self.assertEqual(set(marks),{'exact_window_span/'+name+'/'+end for name in ('4_6','31_33','60_62') for end in ('begin','end')})
                self.assertEqual(len(marks),6)
                ranges=[r for r in cuda.records if r[0]=='push' and r[1].startswith('exact_window_record/')]
                self.assertEqual(len(ranges),0 if wall else 6)
                if saved:self.assertTrue(saved['profile_only_markers_used'])

    def test_output_failure_is_retained_and_hook_restored(self):
        result,cuda,saved,error=self.execute(fail='outputs');self.assertIsInstance(error,AssertionError)
        self.assertEqual(saved['windows'][0]['status'],'failed');self.assertEqual(saved['windows'][0]['ledger'][-1]['tick'],5)
        self.assertEqual(saved['windows'][0]['ledger'][-1]['output_token_counts'],[5])

    def test_engine_failure_is_retained_with_active_tick_and_restored_hook(self):
        _,_,saved,error=self.execute(fail='engine');self.assertIsInstance(error,RuntimeError)
        self.assertEqual(saved['active_tick'],5);self.assertEqual(saved['windows'][0]['status'],'recording')

    def test_endpoint_failure_is_retained(self):
        _,_,saved,error=self.execute(fail='hardware');self.assertIsInstance(error,RuntimeError)
        self.assertEqual(saved['windows'][0]['status'],'failed');self.assertIn('sampler failed',saved['windows'][0]['error'])

    def test_pending_events_are_not_forced_or_accepted(self):
        cuda=FakeCUDA();book=Windows({(1,1):(cuda.Event(True),cuda.Event(True))},['x'])
        book.before(0);book.after(0,[]);book.before(1);book.after(1,[NS(request_id='x',outputs=[NS(token_ids=[1,2])])])
        cuda.ready=False
        with self.assertRaisesRegex(AssertionError,'synchronization'):book.snapshot(True)
        self.assertEqual(cuda.synchronizations,0)

    def test_window_records_use_original_clock_gate_and_selected_UTC_scope(self):
        repo=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
        sys.path.insert(0,str(repo/'scripts'))
        from shoreline_campaign import clock_qualification
        _,_,saved,error=self.execute();self.assertIsNone(error)
        rows=saved['windows'];data={'cases':[{'trials':rows}]}
        with tempfile.TemporaryDirectory() as tmp:
            monitor=Path(tmp)/'monitor.jsonl'
            sample=dict(unix_ns=rows[0]['wall_start_unix_ns'],sm_clock_mhz=1980,memory_clock_mhz=3201)
            monitor.write_text(json.dumps(sample)+'\n')
            self.assertTrue(clock_qualification(data,monitor)['passed'])
            sample['sm_clock_mhz']=1000;monitor.write_text(json.dumps(sample)+'\n')
            self.assertFalse(clock_qualification(data,monitor)['passed'])
            sample['unix_ns']=max(r['wall_end_unix_ns'] for r in rows)+1
            monitor.write_text(json.dumps(sample)+'\n')
            self.assertTrue(clock_qualification(data,monitor)['passed'])
            self.assertTrue(all(not r['clean_timing_qualified'] for r in rows))

    def test_nonsequential_and_overlapping_windows_refused(self):
        cuda=FakeCUDA();events=(cuda.Event(True),cuda.Event(True))
        with self.assertRaisesRegex(AssertionError,'overlapping'):Windows({(1,3):events,(3,4):events},['x'])
        book=Windows({(1,2):events},['x'])
        with self.assertRaisesRegex(AssertionError,'nonsequential'):book.before(1)


if __name__=='__main__':unittest.main(verbosity=2)
