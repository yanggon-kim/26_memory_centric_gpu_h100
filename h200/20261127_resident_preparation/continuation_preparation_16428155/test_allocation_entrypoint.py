"""CPU contract for independent peer completion after one scientific failure."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import allocation_entrypoint as flow
import thermal_guard

class Allocation(unittest.TestCase):
    def test_failed_peer_does_not_interrupt_other_child_and_both_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);(repo/'h200').mkdir();core=repo/'h200/20990101_job123_native_functional_eagerref'
            (core/'results').mkdir(parents=True)
            (core/'results/worker_outcome.json').write_text(json.dumps(dict(status='functional_prerequisites_passed')))
            (core/'results/archive_transfer_CPU.json').write_text(json.dumps(dict(status='archive_transfer_verified')))
            visibility=repo/'visibility.json';visibility.write_text(json.dumps(dict(slurm_job_id='123',gpu_uuids=['CPU0','CPU1'])))
            called=[]
            class Guard:
                blocked=None
                def __init__(self,*args):pass
                def start(self):pass
                def close(self):pass
            class Child:
                def __init__(self,command,**kwargs):
                    self.command=command;self.pid=100+len(called);self.count=0
                    self.code=1 if '--generated-tokens' in command else 0
                    target=Path(command[command.index('--root')+1]);(target/'results').mkdir(parents=True)
                    (target/'results/worker_outcome.json').write_text(json.dumps(dict(status='failed' if self.code else 'complete')))
                    called.append(self)
                def poll(self):
                    self.count+=1
                    return self.code if self.code or self.count>2 else None
                def wait(self,*args,**kwargs):return self.code
                def terminate(self):raise AssertionError('independent child incorrectly interrupted')
                def kill(self):raise AssertionError('independent child incorrectly killed')
            role=lambda path: ({'python':'CPU-not-executed','gpu_uuid':'CPU0' if path.name=='producer' else 'CPU1'},None,{})
            with patch.object(flow,'REPO',repo),patch.object(flow,'PREP',repo),patch.dict(os.environ,SLURM_JOB_ID='123',H200_VISIBILITY_MANIFEST=str(visibility)),patch.object(thermal_guard,'Guard',Guard),patch.object(flow.subprocess,'run') as prerequisites,patch.object(flow.subprocess,'Popen',Child),patch.object(flow,'role_environment',side_effect=role),patch.object(flow.time,'sleep'),patch.object(flow,'finish') as finish,patch.object(flow,'limitation') as limitation:
                flow.main(NS(preceding_job='122'))
            self.assertEqual(len(called),2);self.assertEqual([p.wait() for p in called],[1,0])
            self.assertGreater(called[1].count,2);prerequisites.assert_called_once();finish.assert_called_once();limitation.assert_called_once()
            parent=next((repo/'h200').glob('*_continuation'));outcome=json.loads((parent/'results/worker_outcome.json').read_text())
            self.assertEqual(outcome['status'],'children_terminal');self.assertEqual([r['exit_code'] for r in outcome['children']],[1,0])
            self.assertEqual(outcome['children'][0]['name'],'longoutput4096');self.assertEqual(outcome['children'][1]['name'],'windows_c32704')

if __name__=='__main__':unittest.main()
