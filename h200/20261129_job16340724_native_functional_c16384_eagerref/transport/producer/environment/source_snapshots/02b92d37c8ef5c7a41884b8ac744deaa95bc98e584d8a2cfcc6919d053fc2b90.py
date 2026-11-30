"""Exact same-thread host-range containment without a kernel-by-range scan."""
from collections import defaultdict


class ScopeIndex:
    def __init__(self, ranges):
        threads = defaultdict(list)
        for row in ranges:
            assert row['start'] <= row['end']
            threads[row['globalTid']].append(row)

        def build(rows):
            if not rows:
                return None
            middle = len(rows)//2
            row = rows[middle]
            left, right = build(rows[:middle]), build(rows[middle+1:])
            maximum = max(row['end'], left[3] if left else row['end'],
                          right[3] if right else row['end'])
            return row, left, right, maximum

        self.threads = {tid: build(sorted(rows, key=lambda r: r['start']))
                        for tid, rows in threads.items()}

    def containing(self, api):
        start, end = api['start'], api['end']
        assert start <= end
        result = []

        def visit(node):
            if node is None or node[3] < end:
                return
            row, left, right, _ = node
            visit(left)
            if row['start'] <= start:
                if row['end'] >= end:
                    result.append(row)
                visit(right)

        visit(self.threads.get(api['globalTid']))
        return result
