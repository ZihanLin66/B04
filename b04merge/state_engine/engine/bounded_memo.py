"""Bound deterministic memoization without changing computed values."""
from collections import OrderedDict


class BoundedMemo:
    def __init__(self,limit):
        self.data=OrderedDict();self.limit=int(limit)
        if self.limit<1:raise ValueError('Cache limit must be positive')

    def __contains__(self,key):return key in self.data

    def __len__(self):return len(self.data)

    def __getitem__(self,key):
        value=self.data[key];self.data.move_to_end(key);return value

    def __setitem__(self,key,value):
        self.data[key]=value;self.data.move_to_end(key)
        if len(self.data)>self.limit:self.data.popitem(last=False)
