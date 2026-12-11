"""CPU owner dispatch fixtures; no Slurm, worker, publisher or GPU is launched."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('owner_dispatch_candidate',Path(__file__).parent/'candidate/h200_finite_dispatch.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class Dispatch(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.repo=Path(directory.name);self.root=self.repo/'h200/parent';self.root.mkdir(parents=True)
        self.component=self.root/'transport';self.bases=[];self.sessions=[]
        self.clock=0;self.calls=[];self.limitations=[]
        for i,role in enumerate(('producer','consumer')):
            base=self.root/('gpu'+str(i));self.bases.append(base)
            session=dict(gpu_uuid='GPU-'+str(i),frozen_source_identity='same',frozen_source_root=str(self.repo/('frozen'+str(i))),python='/runtime/python')
            self.sessions.append(session);write(base/'session.json',session);write(self.component/role/'session.json',session)
        self.priority=NS(PACKAGE=self.repo,load=lambda p:json.loads(Path(p).read_text()),write=write,sha=sha,
            limitation=lambda *args:self.limitations.append(args))

    def entry(self,args):
        self.calls.append(args)
        write(args.root/'results/outcome.json',dict(status='finite_pair_artifact_checks_passed_external_gates_pending',
            eager_control=dict(arm=args.eager_control_arm),performance_qualified=False,
            clean_decoder_GPU_step_ms=None,primary_J_per_token=None))
        write(args.root.parent/(args.root.name+'_publication_receipts')/'publication.json',
            dict(status='remote_verified_after_closed_publisher',returncode=0,remote_commit='a'*40,
                cleanup=dict(cleanup_complete=True,remaining_live_pids=[])))
        self.clock+=100

    def execute(self,entry=None,cutoff=10000):
        with patch.dict(sys.modules,{'h200_priority_campaign':self.priority}):
            return module.execute_eager(self.root,self.bases,self.component,cutoff,entry or self.entry,now=lambda:self.clock)

    def test_scope_and_legacy_admission(self):
        self.assertFalse(module.scope(NS()))
        self.assertEqual(module.admission(NS()),2400)
        legacy=NS(finite_distinct_first=True,context=16384,reference_engine='eager')
        self.assertTrue(module.scope(legacy));self.assertEqual(module.admission(legacy),2640)
        eager=NS(finite_eager_workers=True,context=4096,reference_engine='eager')
        self.assertTrue(module.scope(eager));self.assertEqual(module.admission(eager),3780)

    def test_wrong_scope_or_combined_modes_rejected(self):
        for changes in (dict(context=16384),dict(reference_engine='graph'),dict(finite_distinct_first=True),dict(spare_native_counter=True)):
            values=dict(finite_eager_workers=True,context=4096,reference_engine='eager');values.update(changes)
            with self.assertRaises(AssertionError):module.scope(NS(**values))

    def test_all_arms_order_and_same_reference_placement(self):
        result=self.execute()
        self.assertEqual([a.eager_control_arm for a in self.calls],['stock','green132','green112'])
        self.assertIsNone(self.calls[0].reuse_eager_reference_root)
        self.assertEqual(self.calls[1].reuse_eager_reference_root,self.calls[2].reuse_eager_reference_root)
        self.assertTrue(all(a.contexts==[4096,4096] and a.generated_tokens==64 for a in self.calls))
        self.assertEqual(self.calls[0].source_session,self.calls[2].source_session)
        self.assertEqual(result['status'],'all_eager_worker_functional_arms_published_external_review_pending')
        self.assertFalse(result['quantitative_qualified'])

    def test_budget_deferral_after_stock_preserves_published_control(self):
        def entry(args):self.entry(args);self.clock=8500
        result=self.execute(entry)
        self.assertEqual(len(self.calls),1)
        state=json.loads((self.root/'results/eager_worker_dispatch.json').read_text())
        self.assertEqual(state['arms'][0]['status'],'functional_artifacts_published_external_review_pending')
        self.assertEqual(state['arms'][1]['status'],'deferred_budget')
        self.assertEqual(state['arms'][2]['status'],'pending')
        self.assertEqual(len(self.limitations),1)

    def test_budget_deferral_before_first_arm_launches_nothing(self):
        self.execute(cutoff=2700)
        self.assertEqual(self.calls,[]);self.assertEqual(len(self.limitations),1)

    def test_failed_second_arm_preserves_stock_and_stops(self):
        def entry(args):
            if args.eager_control_arm=='green132':raise RuntimeError('fixture failure')
            self.entry(args)
        with self.assertRaisesRegex(RuntimeError,'fixture failure'):self.execute(entry)
        state=json.loads((self.root/'results/eager_worker_dispatch.json').read_text())
        self.assertEqual(state['arms'][0]['status'],'functional_artifacts_published_external_review_pending')
        self.assertEqual(state['arms'][1]['status'],'partial_or_failed')
        self.assertEqual(state['arms'][2]['status'],'pending')

    def test_missing_closed_publication_is_failure(self):
        def entry(args):
            self.entry(args)
            path=args.root.parent/(args.root.name+'_publication_receipts')/'publication.json'
            value=json.loads(path.read_text());value['cleanup']['remaining_live_pids']=[999];write(path,value)
        with self.assertRaises(AssertionError):self.execute(entry)
        self.assertEqual(len(self.calls),1)

    def frozen_files(self):
        names=('native_finite_actor','native_finite_references','native_finite_pair','native_finite_campaign')
        for name in names:
            payload='def main(args): return "fixture"\n' if name=='native_finite_campaign' else '# fixture source\n'
            for folder in [self.repo/'scripts']+[Path(s['frozen_source_root'])/'scripts' for s in self.sessions]:
                path=folder/(name+'.py');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(payload)

    def test_frozen_entry_loads_snapshot_and_restores_import_state(self):
        self.frozen_files();before=list(sys.path);sentinel=NS(marker='previous module')
        with patch.dict(sys.modules,{'native_finite_actor':sentinel}):
            with module.frozen_eager_entry(self.repo,self.bases,self.component) as entry:
                self.assertEqual(entry(None),'fixture')
                self.assertEqual(Path(sys.modules['native_finite_campaign'].__file__).parent,Path(self.sessions[0]['frozen_source_root'])/'scripts')
            self.assertIs(sys.modules['native_finite_actor'],sentinel)
        self.assertEqual(sys.path,before)

    def test_mismatched_snapshot_bytes_rejected_before_entry(self):
        self.frozen_files()
        (Path(self.sessions[1]['frozen_source_root'])/'scripts/native_finite_pair.py').write_text('# changed\n')
        with self.assertRaises(AssertionError):
            with module.frozen_eager_entry(self.repo,self.bases,self.component):self.fail('entered mismatched source')


if __name__=='__main__':unittest.main()
