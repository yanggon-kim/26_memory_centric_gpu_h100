import tempfile
from pathlib import Path
import types
import unittest
from read_functional import component_readonly

class ReadOnlyAdapter(unittest.TestCase):
    def test_retains_rejection_and_never_persists(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'review.py'
            source.write_text('def review(root):\n    assert root == 7\n    result = {"ok": True}\n    write(root,result)\n    with root.open("a") as f:\n        f.write("bad")\n    if False:\n        limitation(root)\n    return result\n')
            module=types.SimpleNamespace(__file__=str(source))
            read=component_readonly(module)
            self.assertEqual(read(7),{'ok':True})
            with self.assertRaises(AssertionError):read(8)

    def test_rejects_changed_persistence_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'review.py'
            source.write_text('def review(root):\n    result = {}\n    write(root,result)\n    other_mutation()\n    return result\n')
            with self.assertRaises(AssertionError):component_readonly(types.SimpleNamespace(__file__=str(source)))
