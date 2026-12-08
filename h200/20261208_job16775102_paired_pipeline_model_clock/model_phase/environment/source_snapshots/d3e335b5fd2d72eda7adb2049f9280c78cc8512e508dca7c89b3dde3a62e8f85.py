"""Exercise real archive extraction, relocated Python and old-shebang launchers."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import venv
from unittest.mock import patch

import h200_locality_assets as assets
import h200_locality_bootstrap as boot


class Bootstrap(unittest.TestCase):
    def fixture(self,p,torch_metadata=None):
        runtime=p/'original_runtime';venv.EnvBuilder(with_pip=False,symlinks=True).create(runtime)
        site=runtime/f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        for name,version in boot.DISTRIBUTIONS.items():
            if name=='torch' and torch_metadata is not None:version=torch_metadata
            dist=site/(name+'-'+version+'.dist-info');dist.mkdir()
            (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+version+'\n')
        console=runtime/'bin/report-prefix'
        console.write_text('#!'+str(runtime/'bin/python')+'\nimport sys;print(sys.prefix)\n');console.chmod(0o700)
        model=p/'models'/boot.REVISION;model.mkdir(parents=True)
        (model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'fixture BF16 payload')
        r=assets.build(runtime,p/'runtime.tar','runtime',1024**2)
        m=assets.build(model,p/'model.tar','model',1024**2)
        return runtime,model,r,m

    def test_end_to_end_stage_runs_relocated_python_and_console_and_validates_config(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);runtime,model,r,m=self.fixture(p)
            plan=p/'plan.json'
            with patch.object(boot,'DEFAULT_PYTHON',str(runtime/'bin/python')):
                planned=boot.make_plan(p/'runtime.tar.json',p/'model.tar.json',plan)
                self.assertEqual(planned['schema_version'],2)
                self.assertEqual(planned['expected_packages']['torch'],'2.11.0+cu130')
                self.assertEqual(planned['expected_distributions']['torch'],'2.11.0')
                with patch.dict(os.environ,{'SLURM_JOB_ID':'123456'},clear=True),patch.object(shutil,'disk_usage',return_value=shutil._ntuple_diskusage(10**12,0,10**12)),patch('h200_priority_campaign.limitation'):
                    result=boot.stage(plan,p/'evidence',p)
                    self.assertEqual(result['metadata_probe']['versions']['torch'],'2.11.0')
                    receipt=p/'evidence/results/locality_receipt.json'
                    env={'PATH':os.defpath,'SLURM_JOB_ID':'123456','H200_LOCAL_RUNTIME_PYTHON':result['runtime_python'],
                        'H200_LOCAL_MODEL_PATH':result['model_path'],'H200_LOCAL_LAUNCHERS_DIR':result['launchers_dir'],
                        'H200_LOCALITY_RECEIPT':str(receipt),'H200_LOCALITY_RECEIPT_SHA256':boot.digest(receipt)}
                    self.assertEqual(boot.active_receipt(env)['status'],'node_local_assets_verified')
                    output=subprocess.check_output([str(Path(result['launchers_dir'])/'report-prefix')],text=True).strip()
                    self.assertEqual(output,str(Path(result['runtime_python']).parent.parent))
                    self.assertIn(str(runtime), (Path(result['runtime_python']).parent/'report-prefix').read_text())
                    config=dict(model_id=boot.MODEL,model_revision=boot.REVISION,config_sha256=boot.digest(model/'config.json'),model_path=str(model),precision='BF16')
                    relocated=boot.relocate_model(config,env)
                    self.assertEqual(relocated['model_path'],result['model_path']);self.assertEqual(relocated['precision'],'BF16')
                    self.assertEqual(config['model_path'],str(model))
                    import h200_session as session
                    settings=dict(locality_receipt=str(receipt),locality_receipt_sha256=env['H200_LOCALITY_RECEIPT_SHA256'])
                    with patch.dict(os.environ,env,clear=True),patch.object(session,'SESSION',settings),patch.object(session,'PYTHON',Path(result['runtime_python'])):
                        actual=session.environment()
                        self.assertEqual(actual['PATH'].split(os.pathsep)[0],result['launchers_dir'])
                    for field,value in [('SLURM_JOB_ID','other'),('H200_LOCAL_MODEL_PATH',str(model)),('H200_LOCALITY_RECEIPT_SHA256','0'*64)]:
                        with self.subTest(field=field),self.assertRaises(AssertionError):boot.active_receipt(dict(env,**{field:value}))
                    with self.assertRaisesRegex(AssertionError,'scope mismatch'):
                        boot.relocate_model(dict(config,model_id='other'),env)
                    with self.assertRaises(AssertionError):boot.relocate_model(dict(config,config_sha256='0'*64),env)

    def test_incomplete_environment_fails_and_default_config_is_unchanged(self):
        self.assertIsNone(boot.active_receipt({}))
        config={'model_id':'other'};self.assertIs(boot.relocate_model(config,{}),config)
        with self.assertRaisesRegex(AssertionError,'incomplete'):boot.active_receipt({'H200_LOCAL_RUNTIME_PYTHON':'/wrong'})

    def test_wrong_archive_hash_preserves_failure_and_never_emits_ready_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);runtime,model,r,m=self.fixture(p);plan=p/'plan.json'
            with patch.object(boot,'DEFAULT_PYTHON',str(runtime/'bin/python')):
                boot.make_plan(p/'runtime.tar.json',p/'model.tar.json',plan)
            data=json.loads(plan.read_text());data['runtime']['archive_sha256']='0'*64;plan.write_text(json.dumps(data))
            with patch.dict(os.environ,{'SLURM_JOB_ID':'123456'},clear=True),patch.object(shutil,'disk_usage',return_value=shutil._ntuple_diskusage(10**12,0,10**12)),patch('h200_priority_campaign.limitation') as limitation:
                with self.assertRaisesRegex(AssertionError,'archive hash'):boot.stage(plan,p/'failed',p)
                limitation.assert_called_once()
            self.assertEqual(json.loads((p/'failed/results/locality_receipt.json').read_text())['status'],'staging_failed')
            self.assertFalse((p/'failed/results/locality.env').exists())

    def test_external_package_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);(p/'bin').mkdir();(p/'bin/python').symlink_to(sys.executable)
            (p/'unexpected').symlink_to('/usr/lib')
            (p/assets.MANIFEST).write_text(json.dumps({'entries':[{'path':'unexpected','type':'symlink'}]}))
            with self.assertRaisesRegex(AssertionError,'external runtime symlink'):boot.check_runtime_links(p)

    def test_module_build_tag_in_distribution_metadata_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);runtime,model,r,m=self.fixture(p,torch_metadata='2.11.0+cu130');plan=p/'plan.json'
            with patch.object(boot,'DEFAULT_PYTHON',str(runtime/'bin/python')):
                boot.make_plan(p/'runtime.tar.json',p/'model.tar.json',plan)
                with patch.dict(os.environ,{'SLURM_JOB_ID':'123456'},clear=True),patch.object(shutil,'disk_usage',return_value=shutil._ntuple_diskusage(10**12,0,10**12)),patch('h200_priority_campaign.limitation') as limitation:
                    with self.assertRaises(AssertionError):boot.stage(plan,p/'failed',p)
                    limitation.assert_called_once()
            self.assertFalse((p/'failed/results/locality.env').exists())


if __name__=='__main__':unittest.main()
