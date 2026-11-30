import ast
import json
from pathlib import Path
import unittest
from native_finite_references import reference_config


class ReferenceMaterialization(unittest.TestCase):
    def template(self):
        return json.loads((Path(__file__).resolve().parents[3]/'h200/20261125_priority_preparation/qwen32b_smoke.json').read_text())

    def test_two_long_contexts_keep_seed_runtime_settings_and_template(self):
        template=self.template();before=json.dumps(template,sort_keys=True)
        short=reference_config(template,16368);long=reference_config(template,16384)
        self.assertEqual(short['engine'],long['engine'])
        self.assertEqual(short['seed'],20261013);self.assertEqual(long['trials'],3)
        self.assertTrue(long['engine']['enforce_eager'])
        self.assertEqual(json.dumps(template,sort_keys=True),before)
        self.assertEqual(short['context_lengths'],[16368]);self.assertEqual(long['context_lengths'],[16384])

    def test_config_keys_match_actual_runner_allowlist_and_fixed_defaults(self):
        script=Path(__file__).resolve().parents[3]/'scripts/controlled_vllm_experiments.py'
        nodes=ast.walk(ast.parse(script.read_text()));allowed=None;defaults=None
        for node in nodes:
            if not isinstance(node,ast.Assign):continue
            names=[target.id for target in node.targets if isinstance(target,ast.Name)]
            if 'allowed' in names:allowed=ast.literal_eval(node.value)
            if 'settings' in names and isinstance(node.value,ast.Dict):
                defaults={ast.literal_eval(key):value for key,value in zip(node.value.keys,node.value.values)}
        self.assertIsNotNone(allowed);self.assertIsNotNone(defaults)
        for context in (128,256,16368,16384):
            self.assertLessEqual(set(reference_config(self.template(),context)['engine']),allowed)
        self.assertFalse(ast.literal_eval(defaults['enable_prefix_caching']))
        self.assertEqual(ast.literal_eval(defaults['tensor_parallel_size']),1)

    def test_capacity_and_conditioning_do_not_silently_change_reference(self):
        for mode in ('capacity','conditioning','workload','seed'):
            with self.subTest(mode=mode),self.assertRaises(AssertionError):
                template=self.template();context=16384
                if mode=='capacity':context=32768
                if mode=='conditioning':template['decode_conditioning']={'protocol':'memory_settle_v3'}
                if mode=='workload':template['workload_file']='unreviewed.json'
                if mode=='seed':template['seed']=0
                reference_config(template,context)


if __name__=='__main__':unittest.main(verbosity=2)
