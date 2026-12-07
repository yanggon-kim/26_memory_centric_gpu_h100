"""Synthetic CPU end-to-end wrapper fixture using real archive/process/data readers."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


reader = module('integration_provenance', HERE/'read_phase_provenance.py')
data_fixtures = module('integration_data_fixtures', HERE/'test_read_phase_data.py')
REAL_REPO = reader.REPO


class SyntheticReview(unittest.TestCase):
    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def archive(self, root, base):
        files = [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=reader.sha(p))
                 for p in root.rglob('*') if p.is_file()]
        manifest = root/'results/archive_content_manifest_fixture.json'
        self.write(manifest, dict(files=files))
        target = base/(root.name+'.tar.gz')
        with tarfile.open(target, 'w:gz') as tar:
            for row in files:tar.add(root/row['path'], arcname=root.name+'/'+row['path'])
            tar.add(manifest, arcname=root.name+'/'+str(manifest.relative_to(root)))
        self.write(root/'results/archive_transfer_fixture.json', dict(status='archive_transfer_verified',
            every_archive_member_verified=True, archive=str(target), source_manifest=str(manifest),
            archive_sha256=reader.sha(target), manifest_sha256=reader.sha(manifest)))

    def fixture(self, base):
        pipeline = base/'h200/fixture_job991_paired_pipeline_producer_clock'
        root = pipeline/'clock_phase'; parent = base/'h200/fixture_job991_paired_pipeline'
        captures, native, _ = data_fixtures.IndependentContracts().fixture()
        names = (reader.ENTRY, 'h200_producer_compute_clock_pilot.py', 'h200_session.py',
                 'shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py')
        files = {}
        for name in names:
            path = base/'scripts'/name; path.parent.mkdir(exist_ok=True)
            path.write_text('# CPU fixture only: '+name+'\n');files['scripts/'+name]=reader.sha(path)
        for name in ('configs', 'patches'):(base/name).mkdir()
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        private = base/'private'; private.mkdir(); (private/'parent.py').write_text('# CPU fixture\n')
        declaration = private/'results/activation.json'
        self.write(declaration, dict(numerical_identity=identity, numerical_files=files,
            orchestration_files={'parent.py':reader.sha(private/'parent.py')}))
        session = dict(slurm_job_id='991', frozen_source_identity=identity, gpu_uuid='GPU-owned',
                       python='/CPUfixture/python', frozen_source_root='/CPUfixture/frozen', expected_hostname='CPUfixture')
        self.write(root/'session.json', session)
        native['source_sha256']={name:files['scripts/'+name] for name in
                               ('shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py')}
        for acquisition, capture in enumerate(captures):
            capture.update(numerical_identity=identity, source_sha256=files['scripts/'+reader.ENTRY],
                           allocation=dict(job_id='991', state='RUNNING', hostname='CPUfixture'))
        records=[]
        for index, data in enumerate([native]+captures):
            acquisition = None if index==0 else index-1
            label = 'producer_compute_memory_control' if index==0 else 'producer_compute_phase_a'+str(acquisition)
            entry = 'shoreline_native.py' if index==0 else reader.ENTRY
            path = root/'runs'/label/'run.json';self.write(path, data)
            command = [session['python'], session['frozen_source_root']+'/scripts/'+entry,
                       '--gpu-uuid', session['gpu_uuid']]
            if index==0:
                command += ['--output',str(path.parent),'--acquisition','0','--fraction','1.0','--pilot','--profile-case','stream_512mib']
            else:command += ['--acquisition',str(acquisition),'--output',str(path.parent)]
            monitor = root/'results/monitors'/(label+'.jsonl');monitor.parent.mkdir(parents=True,exist_ok=True)
            monitor.write_text(json.dumps(dict(pids=[100+index],gpu_uuid='GPU-owned',owned_ancestry={str(100+index):True}))+'\n')
            log=root/'logs'/(label+'.log');log.parent.mkdir(exist_ok=True);log.write_text('CPU simulation only\n')
            process=dict(command=command,status='complete',exit_code=0,pid=100+index,
                source_freeze_identity=identity,monitor=dict(source=str(monitor),failure=None),
                script_sha256={Path(n).name:d for n,d in files.items()},
                actual_loaded_supervisor_source_sha256=files['scripts/h200_session.py'],log_sha256=reader.sha(log))
            self.write(root/'results/processes'/(label+'.json'),process)
            self.write(root/'results/idle_checks'/(label+'.json'),dict(passed=True,required_idle_s=10))
            record=dict(run=str(path),run_sha256=reader.sha(path),process=process)
            if index==0:record['correctness_passed']=True
            else:record['acquisition']=acquisition
            records.append(record)
        for name,digest in files.items():
            path=root/'environment/source_snapshots'/(digest+'.py');path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((base/name).read_bytes())
        self.write(root/'results/producer_compute_phase_pilot.json',dict(
            status='fixed_native_phase_pilot_captured_pending_independent_review',
            producer_timing_qualified=False,serving_qualified=False,native_memory_control=records[0],captures=records[1:]))
        self.write(parent/'results/worker_outcome.json',dict(children=[dict(kind='producer_clock',root=str(pipeline),exit_code=0)],
            thermal_qualification=[dict(gpu_uuid='GPU-owned',passed=True,blocked=None)],safe_to_archive=True))
        self.write(parent/'environment/admission.json',dict(job_id='991',numerical_source_identity=identity,
            orchestration_files=reader.load(declaration)['orchestration_files'],uuid_roles={'producer_clock':'GPU-owned'}))
        thermal=parent/'environment/thermal_producer_clock';self.write(thermal/'initial.json',dict(thermal_active=False))
        (thermal/'samples.jsonl').write_text(json.dumps(dict(gpu_uuid='GPU-owned',thermal_active=False))+'\n')
        self.archive(pipeline,base);self.archive(parent,base)
        return root,parent,declaration

    def execute(self, base, root, parent, declaration, expected_identity=None):
        archive_reader=module('real_archive_fixture',HERE.parent/'allocation_closeout_16473859/review.py')
        archive_reader.REPO=base
        # Execute the production helper function unchanged, avoiding unrelated model imports.
        tree=ast.parse((REAL_REPO/'scripts/h200_review_native_model.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verified_process')
        process_reader=types.ModuleType('h200_review_native_model')
        process_reader.__dict__.update(load=reader.load,sha=reader.sha,Path=Path,json=json)
        exec(compile(ast.Module(body=[function],type_ignores=[]),'production_verified_process','exec'),process_reader.__dict__)
        original=reader.module
        def dispatch(name,path):
            return archive_reader if name=='phase_archive_reader' else original(name,path)
        old_path=list(sys.path)
        try:
            with patch.object(reader,'EXPECTED_JOB','991'),patch.object(reader,'EXPECTED_NUM',expected_identity or reader.load(declaration)['numerical_identity']),patch.object(reader,'REPO',base),patch.object(reader,'module',side_effect=dispatch),patch.dict(sys.modules,{'h200_review_native_model':process_reader}),patch.object(reader.subprocess,'check_output',return_value='991|COMPLETED|0:0\n991.extern|COMPLETED|0:0\n991.batch|COMPLETED|0:0\n991.0|COMPLETED|0:0\n'):
                return reader.review(root,parent,'991','producer_clock',declaration)
        finally:sys.path[:]=old_path

    def test_complete_synthetic_review_keeps_model_and_energy_unqualified(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,parent,declaration=self.fixture(base)
            result=self.execute(base,root,parent,declaration)
            self.assertEqual(result['status'],'native_phase_records_independently_verified')
            self.assertEqual(len(result['rows']),54);self.assertEqual(len(result['process_provenance']),4)
            for field in ('terminal_Slurm_verified','archives_verified','process_provenance_verified'):self.assertIs(result[field],True)
            for field in ('model_clock_comparability_qualified','producer_timing_qualified'):self.assertIs(result[field],False)
            self.assertIsNone(result['serving_goodput']);self.assertIsNone(result['primary_J_per_token'])

    def test_changed_local_input_is_rejected_despite_valid_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,parent,declaration=self.fixture(base)
            path=root/'runs/producer_compute_phase_a0/run.json';path.write_text('{}')
            with self.assertRaises(AssertionError):self.execute(base,root,parent,declaration)

    def test_different_numerical_cohort_rejected_after_valid_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,parent,declaration=self.fixture(base)
            with self.assertRaises(AssertionError):self.execute(base,root,parent,declaration,expected_identity='wrong')

    def test_role_mismatch_rejected_before_archive_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,parent,declaration=self.fixture(base)
            with patch.object(reader,'EXPECTED_JOB','991'),patch.object(reader,'REPO',base),patch.object(reader.subprocess,'check_output',return_value='991|COMPLETED|0:0\n991.extern|COMPLETED|0:0\n991.batch|COMPLETED|0:0\n991.0|COMPLETED|0:0\n'),patch.object(reader,'seal') as seal:
                with self.assertRaises(AssertionError):reader.review(root,parent,'991','consumer_clock',declaration)
                seal.assert_not_called()


if __name__=='__main__':unittest.main()
