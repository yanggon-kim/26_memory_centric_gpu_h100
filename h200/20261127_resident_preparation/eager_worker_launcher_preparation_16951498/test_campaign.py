"""CPU admission/reuse/publication fixtures, not CUDA or model execution."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('eager_campaign_candidate',Path(__file__).parent/'candidate/native_finite_campaign.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value))


class Campaign(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.refs=self.root/'references';self.refs.mkdir()
        self.sessions={role:dict(slurm_job_id='job',expected_hostname='host',gpu_uuid='GPU-'+role,
            frozen_source_identity='source',python='/runtime/python') for role in ('producer','consumer')}
        self.configs=[dict(marker=i,eager_worker_input=dict(workload_sha256='workload'+str(i))) for i in (0,1)]
        outcomes={};preflight=[]
        for i,role in enumerate(('producer','consumer')):
            folder=self.refs/role;folder.mkdir()
            value=dict(config=self.configs[i],cases=[dict(batch_size=1,context_length=4096,generated_tokens=64,
                prompt_ids=[[i]*4096],prompt_sha256='prompt'+str(i))],
                engine_settings=dict(enforce_eager=True,max_num_seqs=1),workload=dict(file_sha256='workload'+str(i)))
            record={}
            for name,document in [('reference_run',value),('HF_reference',dict(fixture=True)),('reference_session',self.sessions[role])]:
                path=folder/(name+'.json');write(path,document)
                record[name]=str(path);record[name+'_sha256']=sha(path)
            outcomes[role]=record
            preflight.append(dict(prompt_ids=[[i]*4096],prompt_sha256='prompt'+str(i),workload_sha256='workload'+str(i)))
        self.disposition=dict(status='passed',errors={},outcomes=outcomes)
        write(self.refs/'reference_disposition.json',self.disposition)
        write(self.refs/'eager_preflight_configs.json',self.configs)
        write(self.refs/'eager_workload_preflight.json',dict(status='CPU_tokenized_distinct_complete_inputs',
            GPU_execution=False,CUDA_initialized=False,config_sha256=sha(self.refs/'eager_preflight_configs.json'),rows=preflight))
        self.priority=NS(load=lambda p:json.loads(Path(p).read_text()),sha=sha,write=write,
            valid_tokens=lambda reference:True,strict_reference_record=lambda hf,digest:True)

    def reuse(self):
        with patch.dict(sys.modules,{'h200_priority_campaign':self.priority}):
            return module.reuse_eager_references(self.refs,self.sessions,self.configs)

    def test_legacy_mode_and_explicit_shape_gate(self):
        self.assertIsNone(module.eager_arm(NS()))
        with self.assertRaises(AssertionError):module.eager_arm(NS(reuse_eager_reference_root=Path('/refs')))
        with self.assertRaises(AssertionError):module.eager_arm(NS(eager_control_arm='stock',contexts=[4095,4096],generated_tokens=64))

    def test_arm_preserves_full_producer_and_changes_only_consumer_allocation(self):
        for arm,count in [('stock',None),('green132',132),('green112',112)]:
            plan=module.eager_arm(NS(eager_control_arm=arm,contexts=[4096,4096],generated_tokens=64))
            original=dict(roles=dict(producer=dict(gpu_uuid='GPU-a'),consumer=dict(gpu_uuid='GPU-b')))
            pair=module.apply_eager_arm(original,plan)
            self.assertEqual(pair['roles'],original['roles'])
            self.assertEqual(pair['finite_completion_protocol'],'native_eager_finite_v1')
            if count is None:self.assertNotIn('eager_decoder_allocation',pair)
            else:self.assertEqual(pair['eager_decoder_allocation']['requested_sm_count'],count)
            self.assertNotIn('eager_worker_profile',original)

    def test_qualified_same_allocation_reference_pair_reused(self):
        self.assertEqual(self.reuse(),list(self.disposition['outcomes'].values()))

    def test_different_allocation_device_source_or_runtime_rejected(self):
        original=copy.deepcopy(self.sessions)
        for key in ('slurm_job_id','gpu_uuid','frozen_source_identity','python','expected_hostname'):
            self.sessions=copy.deepcopy(original);self.sessions['consumer'][key]='changed'
            with self.assertRaisesRegex(AssertionError,'different allocation/runtime/source'):self.reuse()

    def test_changed_reference_bytes_rejected(self):
        path=Path(self.disposition['outcomes']['producer']['reference_run'])
        path.write_text(path.read_text()+' ')
        with self.assertRaises(AssertionError):self.reuse()

    def test_different_configuration_rejected(self):
        self.configs[0]['marker']='changed'
        with self.assertRaises(AssertionError):self.reuse()

    def test_reference_path_escape_rejected(self):
        row=self.disposition['outcomes']['producer'];path=self.root/'escaped.json'
        path.write_bytes(Path(row['reference_run']).read_bytes())
        row['reference_run']=str(path);write(self.refs/'reference_disposition.json',self.disposition)
        with self.assertRaisesRegex(AssertionError,'escaped'):self.reuse()

    def test_wrong_preflight_prompt_rejected(self):
        path=self.refs/'eager_workload_preflight.json';value=json.loads(path.read_text())
        value['rows'][0]['prompt_ids']=[[99]*4096];write(path,value)
        with self.assertRaises(AssertionError):self.reuse()

    def publication(self,mode):
        root=self.root/'case';root.mkdir();events=[]
        process=NS(pid=34567,returncode=None)
        def start(command,**kwargs):
            self.assertTrue(kwargs['start_new_session'])
            self.assertNotEqual(Path(kwargs['stdout'].name).parent,root)
            kwargs['stdout'].write(json.dumps(dict(remote_verified=True,commit='a'*40))+'\n')
            kwargs['stdout'].flush()
            events.append('start');return process
        def wait(timeout):
            self.assertEqual(timeout,300)
            if mode=='timeout':raise subprocess.TimeoutExpired('fixture checkpoint',300)
            process.returncode=1 if mode=='nonzero' else 0
            return process.returncode
        process.wait=wait
        def stop(value,**kwargs):
            self.assertIs(value,process);events.append('closed_group')
            process.returncode=process.returncode if process.returncode is not None else -15
            return dict(cleanup_complete=True,remaining_live_pids=[])
        group=NS(members=lambda pid:[],stop=stop)
        def execute():
            with patch.dict(sys.modules,{'h200_priority_campaign':self.priority,'h200_process_group':group}),patch.object(module.subprocess,'Popen',start):
                return module.publish_eager_boundary(root,self.root,time.time()+400)
        return execute,root.parent/(root.name+'_publication_receipts'),events

    def test_successful_boundary_publishes_with_closed_writer_receipt(self):
        execute,folder,events=self.publication('success');result=execute()
        self.assertEqual(result['remote_commit'],'a'*40)
        self.assertEqual(events,['start','closed_group'])
        self.assertEqual(result['log_sha256'],sha(folder/'publication.log'))

    def test_publication_timeout_closes_writers_and_retains_failure(self):
        execute,folder,events=self.publication('timeout')
        with self.assertRaises(subprocess.TimeoutExpired):execute()
        receipt=json.loads((folder/'publication.json').read_text())
        self.assertEqual(receipt['status'],'partial_or_failed')
        self.assertTrue(receipt['cleanup']['cleanup_complete'])

    def test_nonzero_publication_not_promoted_by_success_shaped_log(self):
        execute,folder,events=self.publication('nonzero')
        with self.assertRaisesRegex(AssertionError,'checkpoint publication failed'):execute()
        self.assertEqual(events[-1],'closed_group')


if __name__=='__main__':unittest.main()
