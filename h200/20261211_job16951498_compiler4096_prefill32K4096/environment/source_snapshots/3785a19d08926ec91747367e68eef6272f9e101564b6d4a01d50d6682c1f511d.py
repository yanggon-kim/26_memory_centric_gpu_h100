"""CPU count admission only; no requested count substitutes for actual proof."""
import math


def requested_split(parent,minimum,alignment,explicit=None):
    assert all(type(v) is int and v>0 for v in (parent,minimum,alignment))
    count=max(minimum,math.ceil(parent*.75/alignment)*alignment) if explicit is None else explicit
    assert type(count) is int and count>=minimum and count%alignment==0
    assert parent-count>=minimum,'usable disjoint remainder required'
    return count
