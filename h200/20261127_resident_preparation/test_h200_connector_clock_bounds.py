"""CPU clock-ordering failure cases; no measured alignment or calibration."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from h200_connector_clock_bounds import bounds,read


def event(index,start,end):
    return {'index':index,'owner':'Native','method':'send','status':'returned',
        'host_start_monotonic_ns':start,'host_end_monotonic_ns':end}


def marker(index,start,end):return {'label':'h200_connector/Native.send/'+str(index),'start':start,'end':end}


class Bounds(unittest.TestCase):
    def test_intersection_uses_all_start_anchors_and_keeps_interval(self):
        result=bounds([marker(0,100,120),marker(1,200,220)],
            [event(0,1090,1110),event(1,1200,1205)])
        self.assertEqual(result['conditional_offset_interval_ns'],[1000,1005])
        self.assertEqual(result['anchor_count'],2)
        self.assertFalse(result['exact_cross_role_alignment_established'])

    def test_end_marker_cannot_supply_a_tighter_upper_bound(self):
        # NVTX pop occurs after the recorded host end. Using NVTX end would
        # fabricate an offset near1000; only START gives[900,1100].
        result=bounds([marker(0,100,200)],[event(0,1000,1200)])
        self.assertEqual(result['conditional_offset_interval_ns'],[900,1100])

    def test_inconsistent_anchors_are_retained_without_outlier_selection(self):
        result=bounds([marker(0,100,120),marker(1,200,220)],
            [event(0,1100,1110),event(1,1250,1260)])
        self.assertFalse(result['constant_offset_feasible'])
        self.assertEqual(result['anchor_count'],2)
        self.assertIsNone(result['conditional_offset_interval_ns'])

    def test_duplicate_missing_and_wrong_method_markers_fail_closed(self):
        for rows in ([marker(0,1,2),marker(0,3,4)], [marker(1,1,2)],
            [dict(marker(0,1,2),label='h200_connector/Other.send/0')]):
            result=bounds(rows,[event(0,100,200)])
            self.assertFalse(result['constant_offset_feasible'])
            self.assertTrue(result['errors'])
        self.assertFalse(bounds([],[])['constant_offset_feasible'])

    def test_readonly_sqlite_process_binding_and_partial_range(self):
        with tempfile.TemporaryDirectory() as folder:
            dbpath=Path(folder)/'trace.sqlite';side=Path(folder)/'spans.json';db=sqlite3.connect(dbpath)
            db.executescript('CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER); CREATE TABLE StringIds(id INTEGER,value TEXT); CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,endGlobalTid INTEGER,text TEXT,textId INTEGER);')
            db.execute('INSERT INTO PROCESSES VALUES (?,?)',(1<<24,42))
            db.execute('INSERT INTO PROCESSES VALUES (?,?)',(2<<24,43))
            db.execute('INSERT INTO NVTX_EVENTS VALUES (100,120,?,NULL,?,NULL)',((1<<24)+7,marker(0,0,0)['label']))
            # Foreign process markers must not tighten the actor interval.
            db.execute('INSERT INTO NVTX_EVENTS VALUES (100,120,?,NULL,?,NULL)',((2<<24)+7,marker(0,0,0)['label']))
            db.commit();side.write_text(json.dumps({'actor_pid':42,'events':[event(0,1100,1120)]}))
            result=read(dbpath,42,side);self.assertEqual(result['conditional_offset_interval_ns'],[1000,1020])
            with self.assertRaises(AssertionError):read(dbpath,43,side)
            db.execute('INSERT INTO NVTX_EVENTS VALUES (130,NULL,?,NULL,?,NULL)',((1<<24)+7,marker(1,0,0)['label']));db.commit();db.close()
            self.assertFalse(read(dbpath,42,side)['constant_offset_feasible'])


if __name__=='__main__':unittest.main()
