"""Reconstruct the original S-shape tours from its graph/path rules (stdlib only)."""

import json
from pathlib import Path

NODES = [(a, y) for a in range(1, 9) for y in range(1, 17)]
NODES += [(a, 0) for a in range(1, 9)]
NODES += [(a, 17) for a in range(1, 9)]
NODES += [(0, 0), (1, -1)]
INDEX = {node: i for i, node in enumerate(NODES)}
N = len(NODES)
INF = float("inf")
D = [[INF] * N for _ in range(N)]
P = [[None] * N for _ in range(N)]
for i in range(N):
    D[i][i] = 0


def edge(a, b):
    i, j = INDEX[a], INDEX[b]
    D[i][j] = D[j][i] = 1
    P[i][j], P[j][i] = i, j


for aisle in range(1, 9):
    for y in range(1, 16):
        edge((aisle, y), (aisle, y + 1))
    edge((aisle, 0), (aisle, 1))
    edge((aisle, 16), (aisle, 17))
    if aisle < 8:
        edge((aisle, 0), (aisle + 1, 0))
        edge((aisle, 17), (aisle + 1, 17))
edge((0, 0), (1, 0))
edge((1, -1), (1, 0))

# NetworkX floyd_warshall_predecessor_and_distance uses node insertion order
# and a strict '>' comparison, so equal-length alternatives keep the old path.
for w in range(N):
    for u in range(N):
        duw = D[u][w]
        if duw == INF:
            continue
        for v in range(N):
            candidate = duw + D[w][v]
            if D[u][v] > candidate:
                D[u][v] = candidate
                P[u][v] = P[w][v]


def path(a, b):
    u, current = INDEX[a], INDEX[b]
    result = [NODES[current]]
    while current != u:
        current = P[u][current]
        result.insert(0, NODES[current])
    return result


def sshape(pick_nodes):
    outstanding = set(map(tuple, pick_nodes))
    route = []
    source = (0, 0)

    def walk(target):
        nonlocal source
        route.extend(path(source, target)[:-1])
        source = target

    walk((1, 0))
    up = False  # original: not _determine_walking_direction((1,0))
    while outstanding:
        aisle = min(x for x, _ in outstanding)
        if source[0] == aisle:
            up = not up
            targets = sorted((y for x, y in outstanding if x == aisle), reverse=not up)
            for y in targets:
                walk((aisle, y))
                outstanding.remove((aisle, y))
            walk((aisle, 17 if up else 1))
        else:
            walk((aisle, source[1]))
    walk((1, -1))
    route.append((1, -1))  # original core appends end to routing solution
    return route


def next_node(route, pick_nodes, elapsed):
    """Mirror Utils.get_current_or_next_node for unit speed and pick time."""
    picks = set(map(tuple, pick_nodes))
    cumulative = 0.0
    for here, there in zip(route, route[1:]):
        travel = D[INDEX[here]][INDEX[there]]
        if cumulative + travel >= elapsed:
            return there
        cumulative += travel
        if there in picks:
            picks.remove(there)
            if cumulative + 1 > elapsed:
                return there
            cumulative += 1
    return route[-1]


routes = {
    "order8": sshape([(2, 12), (4, 3), (5, 13)]),
    "order8and10": sshape([(2, 12), (4, 3), (5, 13), (2, 13)]),
    "orders9to11": sshape([(1, 1), (2, 13), (5, 15), (4, 14)]),
    "orders9and11": sshape([(1, 1), (5, 15), (4, 14)]),
}

elapsed = 295.76738243558043 - 248.51492099133355
for name, route in routes.items():
    print(name, "distance", len(route) - 1, "start", route[:4], "end", route[-4:])
    if name in {"order8", "order8and10"}:
        picks = [(2, 12), (4, 3), (5, 13)]
        if name == "order8and10":
            picks.append((2, 13))
        forward = next_node(route, picks, elapsed)
        reverse = next_node(list(reversed(route)), picks, elapsed)
        ri = list(reversed(route)).index(reverse)
        remaining = list(reversed(route))[ri:]
        print("  at order10 arrival: forward next", forward,
              "reversed next", reverse,
              "reverse suffix contains (2,13)", (2, 13) in remaining)

out = Path(__file__).with_name("replay-routes.json")
out.write_text(json.dumps(routes, separators=(",", ":")), encoding="utf-8")
