"""CPU admission tests; never contacts a GPU or scheduler."""
import json
from pathlib import Path
import tempfile
import unittest
from capture_native import idle_slot


class Admission(unittest.TestCase):
    def fixture(self, base):
        parent=base/'parent';own=base/'own';peer=base/'peer'
        for root in (parent,own,peer):(root/'results').mkdir(parents=True)
        def save(path,value):path.write_text(json.dumps(value))
        save(own/'results/archive_transfer_test.json',{'status':'archive_transfer_verified'})
        children=[dict(name='longoutput2048',root=str(own),gpu_uuid='mine',exit_code=0),
                  dict(name='longoutput4096_reference',root=str(peer),gpu_uuid='peer',exit_code=None)]
        save(parent/'results/children.json',children)
        save(peer/'results/current_process.json',dict(label='P4b_eager4096_pilot_hf',pid=123,started_utc='2026-11-30T15:00:00+00:00'))
        return parent,own,peer,children,save

    def test_released_and_recent_peer(self):
        with tempfile.TemporaryDirectory() as directory:
            parent,_,_,_,_=self.fixture(Path(directory))
            self.assertEqual(idle_slot(parent,{'gpu_uuid':'mine'},1796050860)['target_gpu_uuid'],'mine')

    def test_active_owner_and_late_peer_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            parent,_,_,rows,save=self.fixture(Path(directory))
            rows[0]['exit_code']=None;save(parent/'results/children.json',rows)
            with self.assertRaises(AssertionError):idle_slot(parent,{'gpu_uuid':'mine'},1796050860)
            rows[0]['exit_code']=0;save(parent/'results/children.json',rows)
            with self.assertRaises(AssertionError):idle_slot(parent,{'gpu_uuid':'mine'},1796052000)

    def test_reserved_reuse_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            parent,_,_,rows,save=self.fixture(Path(directory))
            rows[0]['name']='traffic32k';save(parent/'results/children.json',rows)
            save(parent/'results/output4096_admission.json',{'admitted':True})
            with self.assertRaises(AssertionError):idle_slot(parent,{'gpu_uuid':'mine'},1796050860)


if __name__=='__main__':unittest.main()
