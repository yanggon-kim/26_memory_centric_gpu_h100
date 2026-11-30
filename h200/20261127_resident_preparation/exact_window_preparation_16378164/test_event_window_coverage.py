"""Synthetic Nsight schema fixtures. No actual selected-window GPU proof."""
from pathlib import Path
import hashlib
import json
import sqlite3
import tempfile
import unittest
from event_window_coverage import read,NAMES,SPAN,RECORD

UUID='GPU-synthetic-only'
ACTOR=10<<24
TID=ACTOR+7


def fixture(path,events=True):
    d=sqlite3.connect(path)
    d.executescript('''
    CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER);
    CREATE TABLE StringIds(id INTEGER,value TEXT);
    CREATE TABLE TARGET_INFO_GPU(id INTEGER,name TEXT,uuid TEXT,smCount INTEGER,l2CacheSize INTEGER);
    CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,globalTid INTEGER,endGlobalTid INTEGER,textId INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER,returnValue INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,contextId INTEGER,greenContextId INTEGER,streamId INTEGER,correlationId INTEGER,globalPid INTEGER,graphNodeId INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,deviceId INTEGER,contextId INTEGER,greenContextId INTEGER,streamId INTEGER,correlationId INTEGER,globalPid INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT(deviceId INTEGER,contextId INTEGER,greenContextId INTEGER,streamId INTEGER,correlationId INTEGER,globalPid INTEGER,eventId INTEGER,eventSyncId INTEGER);
    ''')
    d.executemany('INSERT INTO PROCESSES VALUES (?,?)',[(ACTOR,123),(20<<24,999)])
    d.execute('INSERT INTO TARGET_INFO_GPU VALUES (0,?,?,132,62914560)',('NVIDIA H200',UUID[4:]))
    d.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'cudaEventRecordWithFlags_v11010'),(2,'cudaGraphLaunch_v10000'),(3,'cudaMemcpyAsync_v3020')])
    for i,name in enumerate(NAMES):
        base=i*1000;begin=base+100;end=base+200
        d.executemany('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,NULL)',[(begin,None,SPAN+name+'/begin',TID,None),(end,None,SPAN+name+'/end',TID,None)])
        corr=100+i*10
        d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,2,0)',(base+120,base+125,TID,corr))
        d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,0,7,?,?,1)',(base+130,base+145,corr,ACTOR))
        d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,3,0)',(base+150,base+155,TID,corr+1))
        d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,0,1,0,7,?,?)',(base+156,base+160,corr+1,ACTOR))
        if events:
            for j,(first,last,endpoint) in enumerate(((110,115,'begin'),(190,195,'end'))):
                c=corr+2+j
                d.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,NULL)',(base+first,base+last,RECORD+name+'/'+endpoint,TID,TID))
                d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,1,0)',(base+first+1,base+last-1,TID,c))
                d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (0,1,0,7,?,?,?,?)',(c,ACTOR,i*2+j+1,i*2+j+1))
    d.commit();d.close()


class Coverage(unittest.TestCase):
    def run_case(self,edit=None,events=True):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'trace.sqlite';fixture(p,events)
            if edit:
                db=sqlite3.connect(p);edit(db);db.commit();db.close()
            before=p.read_bytes();result=read(p,123,UUID,events)
            self.assertEqual(p.read_bytes(),before,'reader must leave database unchanged')
            return result
    def test_three_windows_have_process_UUID_event_stream_kernel_and_copy_coverage(self):
        result=self.run_case();self.assertTrue(result['kernel_event_structure_verified'])
        self.assertEqual(len(result['windows']),3)
        self.assertTrue(all(r['kernel_records']==r['graph_kernel_records']==r['copy_or_memset_records']==1 for r in result['windows']))
        self.assertFalse(result['actual_supervised_GPU_capture_verified']);self.assertFalse(result['clean_timing_qualified'])
        self.assertIsNone(result['physical_bandwidth_GB_s'])
    def test_wall_control_has_no_selected_event_records(self):
        result=self.run_case(events=False);self.assertTrue(result['kernel_event_structure_verified'])
        self.assertTrue(all(not r['event_record_rows'] for r in result['windows']))
    def test_wrong_event_or_kernel_stream_context_device_and_async_tail_rejected(self):
        statements=[
          'UPDATE CUPTI_ACTIVITY_KIND_CUDA_EVENT SET streamId=9 WHERE eventId=1',
          'UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=9 WHERE correlationId=100',
          'UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET greenContextId=2 WHERE correlationId=100',
          'UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE correlationId=100',
          'UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=210 WHERE correlationId=100',
          'UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET streamId=8 WHERE correlationId=101']
        for sql in statements:
            with self.subTest(sql=sql):self.assertFalse(self.run_case(lambda d:d.execute(sql))['kernel_event_structure_verified'])
    def test_missing_and_ambiguous_launches_are_retained_as_unresolved(self):
        for sql in ('DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=100',
                    'INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=100'):
            with self.subTest(sql=sql):
                result=self.run_case(lambda d:d.execute(sql));self.assertFalse(result['kernel_event_structure_verified'])
                self.assertTrue(result['unresolved_actor_activity'])
    def test_foreign_process_same_correlation_does_not_poison_actor(self):
        result=self.run_case(lambda d:d.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (120,125,?,100,2,0)',((20<<24)+7,)))
        self.assertTrue(result['kernel_event_structure_verified'])
    def test_missing_or_duplicate_marks_refuse_coverage(self):
        for sql in ("DELETE FROM NVTX_EVENTS WHERE text='exact_window_span/4_6/begin'", "INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE text='exact_window_span/4_6/begin'"):
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(AssertionError,'span'):self.run_case(lambda d:d.execute(sql))
    def test_missing_file_is_not_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'absent.sqlite'
            with self.assertRaisesRegex(AssertionError,'existing'):read(p,123,UUID)
            self.assertFalse(p.exists())
    def test_retained_actual_graph_export_cannot_borrow_absent_new_markers(self):
        repo=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
        root=repo/'h200/20261127_resident_preparation/traffic16k_case_16374593'
        database=next((root/'profiles').glob('*.sqlite'))
        interval=json.loads(next((root/'runs').glob('*/selected_interval.json')).read_text())
        session=json.loads((root/'session.json').read_text())
        before=hashlib.sha256(database.read_bytes()).hexdigest()
        with self.assertRaisesRegex(AssertionError,'window span absent'):
            read(database,interval['pid'],session['gpu_uuid'])
        self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(),before)


if __name__=='__main__':unittest.main(verbosity=2)
