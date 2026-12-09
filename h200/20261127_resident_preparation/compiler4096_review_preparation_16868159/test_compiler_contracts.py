"""CPU rejection tests; never GPU qualification."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from read_compiler import ticks_match,artifacts_match
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from h200_compiler_artifacts import export_artifacts


class CompilerContracts(unittest.TestCase):
    def test_exact_full64_cumulative_outputs_and_tick_identity(self):
        rows=[];expected=[[i for i in range(64)]]
        for phase in ('warmup','measured'):
            for trial in range(3):
                prefix=f'B1C1024_{phase}{trial}'
                for tick in range(64):
                    rows.append(dict(prefix=prefix,tick=tick,phase='prefill' if tick==0 else 'decode',
                        range=f'compiler_origin:{prefix}:tick{tick}',request_ids=[prefix+'_0'],
                        output_ids=[expected[0][:tick+1]],started_unix_ns=1,finished_unix_ns=2))
        self.assertTrue(ticks_match(rows,expected))
        for mutate in (lambda r:r.pop(),lambda r:r[64].update(tick=1),
                       lambda r:r[1].update(output_ids=[[999,999]]),
                       lambda r:r[0].update(request_ids=['other']),
                       lambda r:r[0].update(finished_unix_ns=0)):
            bad=copy.deepcopy(rows);mutate(bad)
            with self.assertRaises(AssertionError):ticks_match(bad,expected)

    def test_artifact_hash_and_empty_origin_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source';src.mkdir();output=root/'run';output.mkdir()
            source=src/'inductor_provenance_tracking_node_mappings.json'
            source.write_text(json.dumps(dict(kernelToPost=dict(kernel=['node']))))
            metadata=dict(artifacts=export_artifacts(dict(debug=src),output/'compiler_artifacts'))
            self.assertTrue(artifacts_match(output,metadata)['mapping_files'])
            bad=copy.deepcopy(metadata);bad['artifacts']['nonempty_mapping_exported']=False
            with self.assertRaises(AssertionError):artifacts_match(output,bad)
            copied=output/'compiler_artifacts/debug'/source.name
            copied.write_text('changed')
            with self.assertRaises(AssertionError):artifacts_match(output,metadata)


if __name__=='__main__':unittest.main()
