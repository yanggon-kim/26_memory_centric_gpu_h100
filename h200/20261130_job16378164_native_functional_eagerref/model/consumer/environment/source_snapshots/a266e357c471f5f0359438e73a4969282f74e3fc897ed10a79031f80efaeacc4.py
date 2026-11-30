"""Compare the interval index against literal containment, including ties."""
import random
import unittest
from h200_scope_index import ScopeIndex


class Containment(unittest.TestCase):
    def check(self, rows, queries):
        index=ScopeIndex(rows)
        for api in queries:
            expected=[r['id'] for r in rows if r['globalTid']==api['globalTid']
                      and r['start']<=api['start']<=api['end']<=r['end']]
            self.assertEqual(sorted(r['id'] for r in index.containing(api)),sorted(expected))

    def test_nested_overlapping_equal_boundary_and_wrong_thread(self):
        rows=[dict(id=i,start=a,end=b,globalTid=t) for i,(a,b,t) in enumerate(
            [(0,100,1),(10,30,1),(10,30,1),(20,40,1),(15,17,2),(30,30,1)])]
        self.check(rows,[dict(start=a,end=b,globalTid=t) for a,b,t in
            [(15,17,1),(30,30,1),(0,100,1),(15,17,2),(15,17,3),(30,31,1),(101,102,1)]])

    def test_seeded_random_queries_match_original_literal_reader(self):
        rng=random.Random(20261013)
        rows=[]
        for i in range(1500):
            a=rng.randrange(10000)
            rows.append(dict(id=i,start=a,end=a+rng.randrange(600),globalTid=rng.randrange(4)))
        queries=[]
        for _ in range(1000):
            a=rng.randrange(10000)
            queries.append(dict(start=a,end=a+rng.randrange(20),globalTid=rng.randrange(5)))
        self.check(rows,queries)

    def test_large_sequential_nested_trace_preserves_innermost_and_ties(self):
        rows=[]
        for i in range(24000):
            rows.append(dict(id=i,start=i*10,end=i*10+9,globalTid=1))
        rows.append(dict(id=24000,start=0,end=240000,globalTid=1))
        index=ScopeIndex(rows)
        for i in range(24000):
            matches=index.containing(dict(start=i*10+2,end=i*10+3,globalTid=1))
            self.assertEqual(sorted(r['id'] for r in matches),[i,24000])

    def test_invalid_ranges_and_queries_fail(self):
        with self.assertRaises(AssertionError):ScopeIndex([dict(start=2,end=1,globalTid=1)])
        with self.assertRaises(AssertionError):ScopeIndex([]).containing(dict(start=2,end=1,globalTid=1))


if __name__=='__main__':unittest.main()
