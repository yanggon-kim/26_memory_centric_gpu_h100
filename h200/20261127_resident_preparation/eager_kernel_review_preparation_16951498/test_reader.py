"""Synthetic SQLite/ledger tests; no GPU measurements or actual NSYS exports."""
import copy
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('eager_kernel_reader',Path(__file__).with_name('read_kernels.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class Reader(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/'fixture.sqlite'
        self.pid=1234;self.actor=self.pid<<24;self.thread=self.actor+7
        db=sqlite3.connect(self.path)
        db.executescript('''CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER);
CREATE TABLE StringIds(id INTEGER,value TEXT);
CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,globalTid INTEGER);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,correlationId INTEGER,demangledName INTEGER,greenContextId INTEGER,graphNodeId INTEGER);''')
        db.execute('INSERT INTO PROCESSES VALUES (?,?)',(self.actor,self.pid))
        db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'fixture_kernel'),(2,'unclassified_helper'),(3,'cuLaunchKernel')])
        db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)',(0,10000,'eager_worker_client_and_drain:consumer',self.thread))
        steps=[];rows=[];saved=[]
        for i in range(126):
            call=i+1;rid='r'+str(i//63);length=i%63+1;start=100+20*i
            db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)',(start,start+15,'eager_consumer_step:'+str(call),self.thread))
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)',(start+1,start+2,self.thread,call,3))
            # GPU work may finish after its host range: join by launch API.
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)',(start+10,start+30,self.actor,call,1,7,0))
            row=dict(index=i,any_preempted_request=False,requests=[dict(request_id=rid,scheduled_input_queries=1,
                original_prompt_tokens=4097,num_preemptions=0,computed_tokens_before_step=4096+length-1)])
            rows.append(row);steps.append(dict(output_request_ids=[rid],scheduler_observation=[row]))
            endpoint=dict(actual_sm_count=112,green_context_id=7)
            saved.append(dict(call=call,nvtx_range='eager_consumer_step:'+str(call),stream_before=endpoint,
                stream_after=dict(endpoint),outputs=[dict(request_id=rid,output_ids=[list(range(1,length+1))])]))
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)',(9000,9001,self.thread,999,3))
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)',(9005,9010,self.actor,999,2,0,0))
        db.commit();db.close()
        self.run=dict(role='consumer',status='functional_capture_complete_pair_review_pending',payload_proof=True,
            metadata_only=False,client=dict(requests={rid:dict(status='complete',output_ids=list(range(64))) for rid in ('r0','r1')},steps=steps),scheduler_rows=rows)
        self.green=dict(status='closed_pending_external_review',wrapper_removed=True,actor_status=self.run['status'],
            total_step_calls=126,steps=saved,requested_sm_count=112,
            allocation=dict(green_context_id=7,actual_sm_count=112,device_sm_count=132))

    def read(self):return module.read(self.path,self.pid,self.run,self.green)

    def sql(self,statement):
        with sqlite3.connect(self.path) as db:db.execute(statement)

    def test_api_join_retains_late_gpu_activity_and_outside_helpers(self):
        result=self.read()
        self.assertTrue(result['all_observed_worker_step_launches_expected_context'])
        self.assertEqual(result['worker_step_launches'],126)
        self.assertEqual(len(result['outside_step_kernel_rowids']),1)
        self.assertEqual(result['kernel_context_counts'],{'0':1,'7':126})
        self.assertFalse(result['actual_decoder_kernel_restriction_qualified'])
        self.assertFalse(result['scientific_qualified'])

    def test_wrong_step_context_is_unresolved_without_guessing_semantics(self):
        self.sql('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET greenContextId=0 WHERE correlationId=1')
        result=self.read();self.assertFalse(result['all_observed_worker_step_launches_expected_context'])
        self.assertEqual(result['unexpected_context_launches'][0]['call'],1)
        self.assertEqual(result['unexpected_context_launches'][0]['symbol'],'fixture_kernel')

    def test_missing_launch_api_blocks_agreement(self):
        self.sql('DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=1')
        result=self.read();self.assertFalse(result['all_observed_worker_step_launches_expected_context'])
        self.assertEqual(result['scheduled_calls_without_correlated_kernels'],[1])
        self.assertEqual(len(result['unresolved_API_kernel_records']),1)

    def test_duplicate_step_range_rejected(self):
        self.sql("INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE text='eager_consumer_step:1'")
        with self.assertRaisesRegex(AssertionError,'missing/duplicate'):self.read()

    def test_graph_kernel_blocks_eager_context_agreement(self):
        self.sql('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE correlationId=1')
        self.assertFalse(self.read()['all_observed_worker_step_launches_expected_context'])

    def test_noncontiguous_decode_queries_rejected(self):
        self.run['scheduler_rows'][0]['requests'][0]['computed_tokens_before_step']=4097
        with self.assertRaises(AssertionError):self.read()

    def test_changed_saved_output_or_endpoint_rejected(self):
        original=copy.deepcopy(self.green)
        self.green['steps'][0]['outputs'][0]['output_ids']=[[99]]
        with self.assertRaises(AssertionError):self.read()
        self.green=original;self.green['steps'][0]['stream_after']['actual_sm_count']=132
        with self.assertRaises(AssertionError):self.read()

    def test_foreign_process_kernel_retained_and_blocks_agreement(self):
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT INTO PROCESSES VALUES (?,?)',(5678<<24,5678))
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)',(4,5,5678<<24,500,1,0,0))
        result=self.read();self.assertFalse(result['all_observed_worker_step_launches_expected_context'])
        self.assertEqual(result['foreign_kernel_globalPids'],[5678<<24])


if __name__=='__main__':unittest.main()
