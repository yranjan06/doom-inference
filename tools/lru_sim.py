#!/usr/bin/env python3
"""Replay routing traces through an LRU expert cache: expected hits/misses per cache size."""
import json, sys
from collections import OrderedDict

def lru(routes, slots):
    cache, hits, misses = OrderedDict(), 0, 0
    for tok in routes:
        for layer, experts in tok:
            for e in experts:
                k = (layer, e)
                if k in cache:
                    hits += 1; cache.move_to_end(k)
                else:
                    misses += 1
                    if len(cache) >= slots: cache.popitem(last=False)
                    cache[k] = 1
    return hits, misses

if __name__ == "__main__":
    exp = json.load(open(sys.argv[1]))
    routes = exp["routes"][:-1] if len(exp["routes"]) > len(exp["prompt"]) + len(exp["ids"]) - 1 else exp["routes"]
    for n in map(int, sys.argv[2:]):
        h, m = lru(routes, n)
        print(f"slots={n} hits={h} misses={m} hit_rate={h/(h+m):.3f}")
