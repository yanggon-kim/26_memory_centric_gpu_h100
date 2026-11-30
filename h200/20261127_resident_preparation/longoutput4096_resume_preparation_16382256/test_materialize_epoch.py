"""CPU identity test using the real preserved source and its official freezer."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from materialize_epoch import materialize

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())


class Materialization(unittest.TestCase):
    def test_real_official_freezer_reproduces_old_epoch_without_GPU(self):
        source=REPO/'h200/20261127_resident_preparation/source_epoch_preservation_16378164'
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);copy=base/'source_copy';result=materialize(source,copy)
            self.assertEqual(len(result['files']),308)
            session=base/'session.json';(base/'environment').mkdir()
            session.write_text(json.dumps(dict(workspace=str(base/'workspace'))))
            subprocess.run([sys.executable,'-B',str(copy/'scripts/freeze_shoreline.py'),
                '--session',str(session),'--activate'],check=True,capture_output=True,text=True)
            frozen=json.loads(session.read_text())
            self.assertEqual(frozen['frozen_source_identity'],result['identity'])
            self.assertEqual(result['identity'],'187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9')
            self.assertTrue(Path(frozen['frozen_source_root']).is_relative_to(base))
            with self.assertRaises(AssertionError):materialize(source,copy)


if __name__=='__main__':unittest.main()
