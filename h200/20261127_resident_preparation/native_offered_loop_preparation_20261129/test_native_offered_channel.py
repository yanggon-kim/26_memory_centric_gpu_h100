"""Real filesystem metadata exchange and CPU-process boundary checks."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from native_offered_channel import Channel


def publish(args):
    root,rid=args
    Channel(root,'producer','a'*64,['a','b']).put_first(rid,dict(request_id=rid,token_id=0,visible_s=.1))


class Messages(unittest.TestCase):
    def test_independent_processes_publish_exact_request_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            consumer=Channel(folder,'consumer','a'*64,['a','b'])
            self.assertIsNone(consumer.ready('a'))
            with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(publish,[(folder,'b'),(folder,'a')]))
            for rid in ('a','b'):
                first=consumer.ready(rid);self.assertEqual(first['request_id'],rid)
                consumer.put_complete(rid,dict(request_id=rid,output_ids=list(range(64)),finished_s=1.))
            producer=Channel(folder,'producer','a'*64,['a','b'])
            self.assertEqual(producer.completion('a')['output_ids'],list(range(64)))
            self.assertEqual(len(list(Path(folder).glob('*.json'))),4)
            self.assertFalse(list(Path(folder).glob('.owned_message_*')))

    def test_duplicate_message_never_overwrites_first_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            channel=Channel(folder,'producer','a'*64,['a'])
            value=dict(request_id='a',token_id=0,visible_s=.1);channel.put_first('a',value)
            path=channel.path('first','a');before=path.read_bytes()
            with self.assertRaises(FileExistsError):channel.put_first('a',{**value,'token_id':999})
            self.assertEqual(path.read_bytes(),before);self.assertFalse(list(Path(folder).glob('.owned_message_*')))

    def test_wrong_descriptor_role_request_or_nonfinite_payload_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            producer=Channel(folder,'producer','a'*64,['a']);consumer=Channel(folder,'consumer','a'*64,['a'])
            with self.assertRaises(AssertionError):consumer.put_first('a',dict(request_id='a'))
            with self.assertRaises(AssertionError):producer.put_first('a',dict(request_id='b'))
            with self.assertRaises(ValueError):producer.put_first('a',dict(request_id='a',visible_s=float('nan')))
            self.assertFalse(list(Path(folder).glob('*.json')))
            producer.put_first('a',dict(request_id='a',token_id=0,visible_s=.1))
            with self.assertRaises(AssertionError):Channel(folder,'consumer','b'*64,['a']).ready('a')
            with self.assertRaises(AssertionError):consumer.ready('other')

    def test_filename_does_not_interpret_native_request_path_characters(self):
        with tempfile.TemporaryDirectory() as folder:
            rid='../native/host:1#layer';channel=Channel(folder,'producer','a'*64,[rid])
            path=channel.path('first',rid)
            self.assertEqual(path.parent,Path(folder));self.assertEqual(path.name,'first_'+hashlib.sha256(rid.encode()).hexdigest()+'.json')

    def test_symlink_message_is_never_followed(self):
        with tempfile.TemporaryDirectory() as folder:
            channel=Channel(folder,'consumer','a'*64,['a']);outside=Path(folder)/'outside'
            outside.write_text(json.dumps(dict(descriptor_sha256='a'*64,kind='first',payload=dict(request_id='a'))))
            channel.path('first','a').symlink_to(outside)
            with self.assertRaisesRegex(AssertionError,'nonregular'):channel.ready('a')


if __name__=='__main__':unittest.main()
