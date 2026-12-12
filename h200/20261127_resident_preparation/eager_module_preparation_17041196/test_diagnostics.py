"""CPU SQLite diagnostics fixtures and conservative process attribution."""
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))
from h200_finite_eager_semantics import profile_diagnostics


class Diagnostics(unittest.TestCase):
    def fixture(self, severity, owner):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'trace.sqlite'
        connection = sqlite3.connect(path)
        connection.executescript('''
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER);
            INSERT INTO PROCESSES VALUES(1000,111),(2000,222);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000);
            CREATE TABLE ENUM_DIAGNOSTIC_SEVERITY_LEVEL(id INTEGER,label TEXT);
            INSERT INTO ENUM_DIAGNOSTIC_SEVERITY_LEVEL VALUES(1,'Info'),(2,'Warning'),(3,'Error'),(4,'Verbose');
            CREATE TABLE DIAGNOSTIC_EVENT(timestamp INTEGER,severity INTEGER,text TEXT,globalPid INTEGER);
        ''')
        connection.execute('INSERT INTO DIAGNOSTIC_EVENT VALUES(1,?,?,?)', (severity, 'fixture diagnostic', owner))
        connection.commit()
        connection.close()
        return path

    def read(self, severity, owner):
        path = self.fixture(severity, owner)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        result = profile_diagnostics(path, 111)
        self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertFalse(result['trace_completeness_qualified'])
        self.assertFalse(result['actual_decoder_kernel_restriction_qualified'])
        return result

    def test_actor_warning_blocks_admission(self):
        result = self.read(2, 1000)
        self.assertEqual(len(result['blocking_diagnostics']), 1)
        self.assertEqual(result['diagnostics'][0]['owner_scope'], 'actor')

    def test_child_warning_stays_visible_without_completeness_promotion(self):
        result = self.read(2, 2000)
        self.assertEqual(result['blocking_diagnostics'], [])
        self.assertEqual(len(result['diagnostics']), 1)
        self.assertEqual(result['diagnostics'][0]['owner_scope'], 'other_process')

    def test_global_warning_blocks_admission(self):
        self.assertEqual(len(self.read(2, 0)['blocking_diagnostics']), 1)

    def test_error_in_other_process_blocks_admission(self):
        self.assertEqual(len(self.read(3, 2000)['blocking_diagnostics']), 1)

    def test_unmapped_actor_severity_blocks_admission(self):
        result = self.read(99, 1000)
        self.assertEqual(result['diagnostics'][0]['level_label'], 'Unmapped')
        self.assertEqual(len(result['blocking_diagnostics']), 1)

    def test_missing_actor_mapping_rejects(self):
        with self.assertRaisesRegex(AssertionError, 'actor PID'):
            profile_diagnostics(self.fixture(1, 1000), 333)

    def test_actor_without_kernels_rejects(self):
        with self.assertRaisesRegex(AssertionError, 'no captured kernels'):
            profile_diagnostics(self.fixture(1, 1000), 222)

    def test_missing_diagnostic_table_is_not_silent_success(self):
        path = self.fixture(1, 1000)
        connection = sqlite3.connect(path)
        connection.execute('DROP TABLE DIAGNOSTIC_EVENT')
        connection.commit()
        connection.close()
        with self.assertRaises(sqlite3.OperationalError):
            profile_diagnostics(path, 111)


if __name__ == '__main__':
    unittest.main()
