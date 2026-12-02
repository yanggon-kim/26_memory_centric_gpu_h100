"""CPU SQLite integration: actual API containment, snapshots and rejection gates."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from test_h200_native_semantic_ranges import Model
from h200_native_semantic_ranges import ModuleRanges,PROTOCOL,preserve_class_sources
from h200_native_semantic_analysis import review


class DatabaseReview(unittest.TestCase):
    def fixture(self,root):
        def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
        dump(root/'pair.json',dict(semantic_module_protocol=PROTOCOL))
        structural=dict(structure_passed=True)
        dump(root/'results/connector_capture_CPU_review.json',structural)
        for n,role in enumerate(('producer','consumer')):
            base=root/role;model=Model();ranges=ModuleRanges(model,lambda x:None,lambda:None)
            ranges.activate(dict(request_id='request',role=role,mode='metadata_control',trial=3))
            model.modules['model.layers.0'].call(lambda:model.modules['model.layers.0.self_attn.qkv_proj'].call())
            ranges.activate(None);document=ranges.finish();folder=base/'runs/model'
            dump(folder/'semantic_module_spans.json',document)
            preserve_class_sources(dict(bindings=document['bindings']),folder/'semantic_class_sources')
            dump(folder/'run.json',dict(trials=[{},{},{},dict(status='functional_phase_passed',request_id='request')]))
            dump(folder/'profiler_capture_gate.json',dict(actor_pid=42+n))
            dump(base/'results/processes/native_model_KV_functional.json',dict(script_sha256={'h200_native_semantic_ranges.py':document['actual_loaded_collector_sha256']}))
            (base/'profiles').mkdir();db=sqlite3.connect(base/'profiles/connector.sqlite')
            db.executescript('''
              CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER);
              CREATE TABLE StringIds(id INTEGER,value TEXT);
              CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,textId INTEGER,globalTid INTEGER,endGlobalTid INTEGER);
              CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,correlationId INTEGER,demangledName INTEGER);
              CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER);
            ''')
            actor=(42+n)<<24;tid=actor+1
            db.execute('insert into PROCESSES values(?,?)',(actor,42+n))
            db.executemany('insert into StringIds values(?,?)',[(1,'kernel'),(2,'cudaLaunchKernel')])
            for a,b,label in [(0,100,'h200_connector_metadata_request/request'),(1,90,document['events'][0]['label']),(10,30,document['events'][1]['label'])]:
                db.execute('insert into NVTX_EVENTS values(?,?,?,?,?,?)',(a,b,label,None,tid,None))
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(15,16,?,7,2)',(tid,))
            # GPU executes after host range closes: launch correlation is required.
            db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(120,130,?,7,1)',(actor,))
            db.commit();db.close()
        return structural
    def test_actual_sqlite_join_and_source_snapshots(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);structure=self.fixture(root)
            with patch('h200_review_connector_capture.review',return_value=structure) as checked:
                result=review(root)
            checked.assert_called_once_with(root)
            self.assertEqual(len(result['rows']),2)
            for row in result['rows']:
                self.assertEqual(row['categories']['qkv_linear']['kernel_records'],1)
                self.assertTrue(row['semantic_launch_coverage_present'])
                self.assertFalse(row['complete_semantic_launch_coverage'])
    def test_missing_actual_nvtx_range_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);structure=self.fixture(root)
            db=sqlite3.connect(root/'producer/profiles/connector.sqlite');db.execute("delete from NVTX_EVENTS where text like 'h200_model/1/%'");db.commit();db.close()
            with patch('h200_review_connector_capture.review',return_value=structure),self.assertRaisesRegex(AssertionError,'sidecar mismatch'):review(root)
    def test_modified_class_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);structure=self.fixture(root)
            next((root/'producer/runs/model/semantic_class_sources').glob('*.py')).write_text('changed')
            with patch('h200_review_connector_capture.review',return_value=structure),self.assertRaisesRegex(AssertionError,'class source changed'):review(root)
    def test_stored_structure_success_cannot_override_independent_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            with patch('h200_review_connector_capture.review',return_value={'structure_passed':False}),self.assertRaisesRegex(AssertionError,'independently reproduced'):review(root)


if __name__=='__main__':unittest.main()
