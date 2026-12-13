import json
from pathlib import Path
import struct
import tempfile
import unittest
from h200_locality_preflight import inspect_weights


class Weights(unittest.TestCase):
    def fixture(self,p,dtype='BF16',offsets=(0,8),total=8):
        header=json.dumps({'layer.weight':{'dtype':dtype,'shape':[2,2],'data_offsets':list(offsets)}}).encode()
        (p/'model-00001.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'\0'*8)
        (p/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':{'layer.weight':'model-00001.safetensors'}}))

    def test_complete_BF16_shard_and_index(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);self.fixture(p);result=inspect_weights(p)
            self.assertEqual((result['tensor_count'],result['shard_count'],result['tensor_bytes']),(1,1,8))

    def test_wrong_precision_offsets_or_index_bytes_are_rejected(self):
        for options in ({'dtype':'F32'},{'offsets':(0,16)},{'total':16}):
            with self.subTest(options=options),tempfile.TemporaryDirectory() as name:
                p=Path(name);self.fixture(p,**options)
                with self.assertRaises(AssertionError):inspect_weights(p)


if __name__=='__main__':unittest.main()
