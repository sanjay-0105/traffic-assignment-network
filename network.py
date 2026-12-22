"""Hypothetical network (Figure 1): data + graph helpers."""
from itertools import islice
import networkx as nx

ZONES = [1, 2, 3, 4, 5]

# node -> (x, y), y pointing up (taken from the figure, pixel units)
POS = {
    1: (258, 1405), 2: (512, 1375), 3: (895, 1202),
    4: (885, 948), 5: (250, 570),
    6: (255, 1250), 7: (508, 1228), 8: (748, 1212),
    9: (253, 978), 10: (503, 966), 11: (742, 954),
    12: (250, 718), 13: (497, 714), 14: (737, 707),
}

# (u, v, cost u->v, cost v->u, capacity). cost None => one-way (no v->u link)
LINKS = [
    (1, 6, 5, 5, 2100),
    (2, 7, 3, 2, 800),
    (6, 7, 8, 7, 600),
    (7, 8, 4, 6, 400),
    (8, 3, 4, 4, 500),
    (6, 9, 5, 6, 400),
    (6, 10, 4, 4, 500),
    (7, 10, 7, 5, 300),
    (11, 8, 5, None, 200),          # one-way 11 -> 8
    (9, 10, 3, 3, 500),
    (10, 11, 5, 5, 900),
    (11, 4, 4, 4, 600),
    (9, 12, 7, 7, 300),
    (12, 13, 6, 5, 100),
    (13, 11, 8, 8, 600),
    (13, 14, 2, 4, 400),
    (14, 11, 5, 5, 500),
    (14, 4, 3, 5, 400),
    (12, 5, 2, 2, 200),
]


def directed_edges():
    """List of dicts: u, v, cost, cap, two_way."""
    out = []
    for u, v, c1, c2, cap in LINKS:
        out.append(dict(u=u, v=v, cost=c1, cap=cap, two_way=c2 is not None))
        if c2 is not None:
            out.append(dict(u=v, v=u, cost=c2, cap=cap, two_way=True))
    return out


def build_graph():
    G = nx.DiGraph()
    for e in directed_edges():
        G.add_edge(e["u"], e["v"], cost=e["cost"], cap=e["cap"])
    return G


def _od_graph(G, o, d):
    """Zones are trip ends only: drop other centroids so paths can't cut through them."""
    drop = [z for z in ZONES if z not in (o, d)]
    return G.subgraph([n for n in G if n not in drop])


def shortest_path(G, o, d):
    H = _od_graph(G, o, d)
    p = nx.shortest_path(H, o, d, weight="cost")
    return p, path_cost(G, p)


def k_shortest_paths(G, o, d, k=3):
    H = _od_graph(G, o, d)
    gen = nx.shortest_simple_paths(H, o, d, weight="cost")
    return [(p, path_cost(G, p)) for p in islice(gen, k)]


def path_cost(G, p):
    return sum(G[a][b]["cost"] for a, b in zip(p, p[1:]))


# Default OD demand matrix (rows = origin, columns = destination), from the handwritten table
DEFAULT_OD = {
    1: {2: 600, 3: 700, 4: 500, 5: 300},
    2: {1: 500, 3: 400, 4: 100, 5: 600},
    3: {1: 100, 2: 100, 4: 50, 5: 200},
    4: {1: 200, 2: 50, 3: 100, 5: 100},
    5: {1: 50, 2: 50, 3: 100, 4: 200},
}


def default_od_frame():
    import pandas as pd
    df = pd.DataFrame(0.0, index=[str(z) for z in ZONES], columns=[str(z) for z in ZONES])
    for o, row in DEFAULT_OD.items():
        for d, q in row.items():
            df.loc[str(o), str(d)] = q
    return df


def all_or_nothing(G, od_pairs):
    """od_pairs: list of (o, d, demand). Returns (flows {(u,v): q}, rows for a path table)."""
    flows, rows = {}, []
    for o, d, q in od_pairs:
        if q <= 0 or o == d:
            continue
        p, c = shortest_path(G, o, d)
        for a, b in zip(p, p[1:]):
            flows[(a, b)] = flows.get((a, b), 0) + q
        rows.append(dict(O=o, D=d, Demand=q, Path=" \u2192 ".join(map(str, p)), Cost=c))
    return flows, rows


def multipath(G, od_pairs, k=3):
    """Inverse-proportion multipath: p(r) = (1/t_r) / sum_x (1/t_x) over the K shortest paths.
    Returns (flows {(u,v): q}, rows: one per OD path)."""
    flows, rows = {}, []
    for o, d, q in od_pairs:
        if q <= 0 or o == d:
            continue
        paths = k_shortest_paths(G, o, d, k)
        inv = [1.0 / c for _, c in paths]
        tot = sum(inv)
        for i, ((p, c), w) in enumerate(zip(paths, inv), 1):
            frac = w / tot
            for a, b in zip(p, p[1:]):
                flows[(a, b)] = flows.get((a, b), 0) + q * frac
            rows.append(dict(O=o, D=d, Route=i, Path=" \u2192 ".join(map(str, p)), Cost=c,
                             Share=round(frac, 4), Demand=q, Flow=round(q * frac, 1)))
    return flows, rows


def bpr_cost(tf, v, c):
    """Link performance function: t = tf * [1 + 0.10 (v/c)^3]."""
    return tf * (1 + 0.10 * (v / c) ** 3)


def incremental(G, od_pairs, fractions):
    """Capacity-restrained incremental assignment.
    Each increment loads `fraction` of every OD demand on the current shortest path (costs from
    the BPR function at the flows loaded so far); costs are updated after each increment.
    Returns (flows, rows, final_costs {(u,v): t}, step_costs [ {(u,v): t used in that increment} ])."""
    flows, rows, step_costs = {}, [], []
    for step, frac in enumerate(fractions, 1):
        H = G.copy()
        for u, v, dat in H.edges(data=True):
            dat["cost"] = bpr_cost(G[u][v]["cost"], flows.get((u, v), 0.0), dat["cap"])
        step_costs.append({(u, v): dat["cost"] for u, v, dat in H.edges(data=True)})
        step_load = {}
        for o, d, q in od_pairs:
            if q <= 0 or o == d:
                continue
            p, c = shortest_path(H, o, d)
            load = q * frac
            for a, b in zip(p, p[1:]):
                step_load[(a, b)] = step_load.get((a, b), 0) + load
            rows.append(dict(Step=step, O=o, D=d, Path=" \u2192 ".join(map(str, p)),
                             Cost=round(c, 2), Flow=round(load, 1)))
        for k_, q_ in step_load.items():
            flows[k_] = flows.get(k_, 0) + q_
    final = {(u, v): bpr_cost(G[u][v]["cost"], flows.get((u, v), 0.0), G[u][v]["cap"])
             for u, v in G.edges}
    return flows, rows, final, step_costs
