"""Fastest multi-source shortest paths for up to 32 directed road maps.

Reads the single /input/<id>.in file and writes /output/<id>.out, one
"<reachable> <distance-sum>" line per map. Falls back to stdin/stdout when
/input does not exist (local use).

Method: parse all integers in one C-speed pass (bytes.split + map(int)),
build adjacency per map, then multi-source Dijkstra. Two encodings are used
depending on the map's largest road length, chosen by local benchmarking:
small lengths pack each road into one int (v<<20 | w) and each heap entry
into one int (dist<<13 | node); large lengths use (v, w) tuples and
(dist, node) heap tuples, which keeps the integers smaller. The C heap
implementation is imported directly (_heapq) to avoid compiling heapq.py
on the grader's read-only filesystem. Settled nodes are counted and summed
as they leave the heap, so the run stops as soon as every node is settled.
"""

# Multi-source Dijkstra from all hubs at once gives nearest-hub distances.
import os
import sys

try:
    from _heapq import heappop, heappush
except ImportError:  # pragma: no cover - _heapq ships with CPython
    from heapq import heappop, heappush

INF = 10 ** 18


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    p = 1
    out = []
    push = heappush
    pop = heappop
    for _ in range(nums[0]):
        n, m, s = nums[p], nums[p + 1], nums[p + 2]
        p += 3
        hubs = nums[p:p + s]
        p += s
        end = p + 3 * m
        us = nums[p:end:3]
        vs = nums[p + 1:end:3]
        ws = nums[p + 2:end:3]
        p = end
        hubs.sort()  # sorted zero-distance entries already form a heap
        adj = [[] for _ in range(n)]
        app = [a.append for a in adj]
        dist = [INF] * n
        cnt = 0
        tot = 0
        if m and max(ws) > 4096:
            for u, v, w in zip(us, vs, ws):
                app[u]((v, w))
            heap = [(0, h) for h in hubs]
            for h in hubs:
                dist[h] = 0
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
        else:
            for u, v, w in zip(us, vs, ws):
                app[u]((v << 20) | w)
            heap = list(hubs)
            for h in hubs:
                dist[h] = 0
            while heap:
                x = pop(heap)
                d = x >> 13
                u = x & 8191
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                for e in adj[u]:
                    v = e >> 20
                    nd = d + (e & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append("%d %d" % (cnt, tot))
    return "\n".join(out) + "\n"


def main():
    if os.path.isdir("/input"):
        name = os.listdir("/input")[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(data)
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + out_name, "wb") as f:
            f.write(result.encode())
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
