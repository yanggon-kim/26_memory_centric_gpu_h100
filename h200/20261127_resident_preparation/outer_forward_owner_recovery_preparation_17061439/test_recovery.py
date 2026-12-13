"""Synthetic terminal recovery fixtures; no actual job, publisher or GPU used."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('owner_recovery_candidate',Path(__file__).with_name('recover_owner.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class Recovery(unittest.TestCase):
    def fixture(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        repo=Path(directory.name);prep=repo/'observer';prep.mkdir()
        parent=repo/'h200/20261211_job123_native_functional_c4096_eagerref_finite_eager_workers';parent.mkdir(parents=True)
        owner=repo/'h200/20261211_job123_eager_owner'
        numerical={}
        for i in range(345):
            path=repo/'scripts'/('f'+str(i)+'.py');path.parent.mkdir(exist_ok=True);path.write_text('# fixture\n')
            numerical[str(path.relative_to(repo))]=module.sha(path)
        private=repo/'private';mapping={}
        for name in ('allocation_entrypoint.py','publication.py','paired_pipeline.sbatch.sh','prefill1k.py','thermal_guard.py'):
            path=private/name;path.parent.mkdir(exist_ok=True);path.write_text('# fixture\n');mapping[name]=module.sha(path)
        identity=hashlib.sha256(json.dumps(numerical,sort_keys=True).encode()).hexdigest()
        declaration=private/'results/activation.json'
        put(declaration,dict(status='activated_for_future_submission',preceding_job='17061439',numerical_files=numerical,
            numerical_identity=identity,orchestration_files=mapping))
        put(owner/'results/outcome.json',dict(status='starting',job_id='123',numerical_identity=identity))
        put(owner/'environment/admission.json',dict(source_declaration_sha256=module.sha(declaration),visibility=dict(slurm_job_id='123',gpu_uuids=['GPU-a','GPU-b'])))
        pub=owner.with_name(owner.name+'_publisher_001');log=pub/'logs/publication.log';log.parent.mkdir(parents=True);log.write_text('closed fixture\n')
        receipt=pub/'results/publication.json';put(receipt,dict(status='remote_verified_after_closed_publisher',returncode=0,
            remote_commit='a'*40,checkpoint_root=str(parent),cleanup=dict(cleanup_complete=True,remaining_live_pids=[]),log_sha256=module.sha(log)))
        records=[dict(root=str(pub),receipt=str(receipt),checkpoint_root=str(parent))]
        put(owner/'results/publication_journal.json',dict(status='publisher_intents_checkpointed_receipts_require_independent_review',records=records))
        raw='\n'.join(name+'|PREEMPTED|0:0' for name in ('123','123.batch','123.extern','123.0'))
        return dict(repo=repo,prep=prep,parent=parent,owner=owner,declaration=declaration,pub=pub,receipt=receipt,raw=raw,output=prep/'recovered')

    def recover(self,f):
        with patch.object(module,'REPO',f['repo']),patch.object(module,'PREP',f['prep']),patch.object(module.contracts.subprocess,'check_output',return_value=f['raw']):
            return module.recover(f['parent'],f['owner'],'123',f['declaration'],f['output'])

    def test_terminal_recovery_keeps_original_owner_unchanged(self):
        f=self.fixture();paths=[f['owner']/'results/outcome.json',f['owner']/'results/publication_journal.json',f['receipt']]
        before={str(p):module.sha(p) for p in paths};result=self.recover(f)
        self.assertEqual(result['original_owner_status'],'starting')
        self.assertFalse(result['scientific_qualified']);self.assertIsNone(result['final_publication_root'])
        self.assertEqual(before,{str(p):module.sha(p) for p in paths})
        self.assertEqual(module.sha(Path(result['publication_evidence'])/'results/evidence.json'),result['publication_evidence_sha256'])

    def test_live_or_incomplete_job_does_not_create_output(self):
        f=self.fixture();f['raw']='123|RUNNING|0:0\n'
        with self.assertRaises(AssertionError):self.recover(f)
        self.assertFalse(f['output'].exists())

    def test_unclosed_publisher_rejects_before_output(self):
        f=self.fixture();value=module.load(f['receipt']);value['cleanup']['cleanup_complete']=False;put(f['receipt'],value)
        with self.assertRaisesRegex(AssertionError,'closure unresolved'):self.recover(f)
        self.assertFalse(f['output'].exists())

    def test_missing_receipt_never_inferred_success_from_intent(self):
        f=self.fixture();f['receipt'].unlink()
        with self.assertRaisesRegex(AssertionError,'no complete receipt'):self.recover(f)
        self.assertFalse(f['output'].exists())

    def test_stopped_failed_publisher_remains_failed(self):
        f=self.fixture();value=module.load(f['receipt']);value.update(status='partial_or_failed',returncode=1,error='fixture failure');put(f['receipt'],value)
        result=self.recover(f)
        self.assertEqual(len(result['stopped_failed_publishers']),1)
        self.assertEqual(result['stopped_failed_publishers'][0]['status'],'partial_or_failed')

    def test_source_mutation_during_copy_rejects_closure(self):
        f=self.fixture();original=module.shutil.copyfile
        def changed(source,target):
            result=original(source,target)
            if Path(source).name=='publication.log':Path(source).write_text('mutated fixture')
            return result
        with patch.object(module.shutil,'copyfile',changed):
            with self.assertRaises(AssertionError):self.recover(f)
        self.assertFalse((f['output']/'results/closure.json').exists())


if __name__=='__main__':unittest.main()
