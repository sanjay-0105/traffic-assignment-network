import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import network as nw

st.set_page_config(page_title="Traffic Assignment Network", layout="wide")
st.title("Hypothetical network: shortest paths")

G = nw.build_graph()
EDGES = nw.directed_edges()
PATH_COLORS = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
OFFSET, TRIM_NODE, TRIM_ZONE = 14, 22, 34

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Controls")
    mode = st.radio("Mode", ["Network only", "Shortest path", "K shortest paths", "All-or-nothing assignment",
                                "Multipath assignment (inverse proportion)",
                                "Capacity-restrained incremental assignment"])
    o, d, k = 1, 3, 3
    INCR = mode.startswith("Capacity-restrained")
    ASSIGN = mode in ("All-or-nothing assignment", "Multipath assignment (inverse proportion)") or INCR
    if mode in ("Shortest path", "K shortest paths"):
        o = st.selectbox("Origin zone", nw.ZONES, index=0)
        d = st.selectbox("Destination zone", nw.ZONES, index=2)
    if ASSIGN:
        scope = st.radio("OD pairs to assign", ["All pairs (5 × 5)", "Selected pairs only"])
        sel_pairs = []
        if scope == "Selected pairs only":
            opts = [f"{i}→{j}" for i in nw.ZONES for j in nw.ZONES if i != j]
            sel_pairs = st.multiselect("Pairs", opts, default=["1→5", "2→5"])
        if mode.startswith("Multipath"):
            k = st.slider("Routes per OD pair (K)", 2, 5, 3)
        if INCR:
            inc_pct = st.selectbox("Increment size", [50, 25, 20, 10], format_func=lambda x: f"{x}% ({100 // x} increments)")
            st.markdown("**Highlight a route on the map**")
            hl_od = st.selectbox("OD pair", ["None"] + [f"{i}→{j}" for i in nw.ZONES for j in nw.ZONES if i != j], index=0)
            hl_step = st.selectbox("Increment", list(range(1, 100 // inc_pct + 1)))
    if mode == "K shortest paths":
        k = st.slider("K", 2, 6, 3)
    show_cost = st.checkbox("Show link costs", True)
    show_cap = st.checkbox("Show link capacities", True)
    show_flow = st.checkbox("Show assigned flows", True, disabled=not ASSIGN,
                            help="Flow loaded on each link by the selected assignment (assignment modes only).")

# ---------------- paths ----------------
paths = []
if mode in ("Shortest path", "K shortest paths"):
    if o == d:
        st.warning("Origin and destination must differ.")
    else:
        paths = nw.k_shortest_paths(G, o, d, k) if mode == "K shortest paths" \
            else [nw.shortest_path(G, o, d)]

flows, aon_rows, final_cost, step_costs = {}, [], {}, []
if ASSIGN:
    st.subheader("OD matrix (editable)")
    if "od" not in st.session_state:
        st.session_state.od = nw.default_od_frame()
    c1, c2 = st.columns([5, 1])
    with c2:
        if st.button("Reset to default"):
            st.session_state.od = nw.default_od_frame()
            st.session_state.pop("od_editor", None)
            st.rerun()
    with c1:
        od = st.data_editor(st.session_state.od, key="od_editor", use_container_width=True,
                            column_config={str(z): st.column_config.NumberColumn(f"To {z}", min_value=0, step=10)
                                           for z in nw.ZONES})
    pairs = [(i, j, float(od.iloc[i - 1, j - 1] or 0)) for i in nw.ZONES for j in nw.ZONES if i != j]
    if scope == "Selected pairs only":
        chosen = {tuple(map(int, s.split("→"))) for s in sel_pairs}
        pairs = [p for p in pairs if (p[0], p[1]) in chosen]
    if INCR:
        flows, aon_rows, final_cost, step_costs = nw.incremental(G, pairs, [inc_pct / 100] * (100 // inc_pct))
    elif mode.startswith("Multipath"):
        flows, aon_rows = nw.multipath(G, pairs, k)
    else:
        flows, aon_rows = nw.all_or_nothing(G, pairs)

hl_edges = set()
if INCR and hl_od != "None":
    ho, hd = map(int, hl_od.split("→"))
    hp = [r["Path"] for r in aon_rows if r["Step"] == hl_step and r["O"] == ho and r["D"] == hd]
    if hp:
        nodes = [int(x) for x in hp[0].split(" → ")]
        hl_edges = set(zip(nodes, nodes[1:]))

edge_rank = {}  # (u,v) -> best path index using it
for i, (p, _) in enumerate(paths):
    for a, b in zip(p, p[1:]):
        edge_rank.setdefault((a, b), i)

# ---------------- figure ----------------
fig = go.Figure()
anns, lx, ly, ltxt, lcol = [], [], [], [], []
fx, fy, ftxt, fcol = [], [], [], []

for e in EDGES:
    u, v = e["u"], e["v"]
    (x0, y0), (x1, y1) = nw.POS[u], nw.POS[v]
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx_, ny_ = uy, -ux  # right-hand normal
    off = OFFSET if e["two_way"] else 0
    t0 = TRIM_ZONE if u in nw.ZONES else TRIM_NODE
    t1 = TRIM_ZONE if v in nw.ZONES else TRIM_NODE
    sx, sy = x0 + ux * t0 + nx_ * off, y0 + uy * t0 + ny_ * off
    ex, ey = x1 - ux * t1 + nx_ * off, y1 - uy * t1 + ny_ * off
    r = edge_rank.get((u, v))
    col = PATH_COLORS[r % len(PATH_COLORS)] if r is not None else "#9aa0a6"
    w = 3.5 if r is not None else 1.3
    q = flows.get((u, v), 0)
    if ASSIGN and q > 0:
        vc = q / e["cap"]
        col = "#d62728" if vc > 1 else "#ff9f1c" if vc > 0.8 else "#1b9e77"
        w = 2 + min(vc, 2) * 2
        fx.append(sx + (ex - sx) * 0.72 + nx_ * 13); fy.append(sy + (ey - sy) * 0.72 + ny_ * 13)
        ftxt.append(f"<b>{q:.0f}</b>"); fcol.append(col)
    if (u, v) in hl_edges:
        col, w = "#1f3fff", 6
    anns.append(dict(x=ex, y=ey, ax=sx, ay=sy, xref="x", yref="y", axref="x", ayref="y",
                     showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=w,
                     arrowcolor=col, text=""))
    if show_cost:
        f = 0.3  # label position along the link
        lx.append(sx + (ex - sx) * f + nx_ * 13)
        ly.append(sy + (ey - sy) * f + ny_ * 13)
        ltxt.append(f"{final_cost[(u, v)]:.1f}" if INCR and final_cost else str(e["cost"]))
        lcol.append(col if r is not None else "#444")

if show_cost:
    fig.add_trace(go.Scatter(x=lx, y=ly, mode="text", text=ltxt, textfont=dict(size=11, color=lcol),
                             hoverinfo="skip", showlegend=False))

if ASSIGN and show_flow and fx:
    fig.add_trace(go.Scatter(x=fx, y=fy, mode="text", text=ftxt, textfont=dict(size=12, color=fcol),
                             hoverinfo="skip", showlegend=False))

if show_cap:
    cx, cy, ct = [], [], []
    for u, v, c1, c2, cap in nw.LINKS:
        (x0, y0), (x1, y1) = nw.POS[u], nw.POS[v]
        cx.append((x0 + x1) / 2); cy.append((y0 + y1) / 2); ct.append(f"cap {cap}")
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="text", text=ct, textfont=dict(size=10, color="#0b6b3a"),
                             hoverinfo="skip", showlegend=False))

# nodes
zx = [nw.POS[z][0] for z in nw.ZONES]; zy = [nw.POS[z][1] for z in nw.ZONES]
fig.add_trace(go.Scatter(x=zx, y=zy, mode="markers+text", text=[str(z) for z in nw.ZONES],
                         marker=dict(size=30, color="white", line=dict(color="#222", width=2)),
                         textfont=dict(size=13), name="Zone (centroid)", hoverinfo="skip"))
inner = [n for n in nw.POS if n not in nw.ZONES]
fig.add_trace(go.Scatter(x=[nw.POS[n][0] for n in inner], y=[nw.POS[n][1] for n in inner],
                         mode="markers+text", text=[str(n) for n in inner],
                         textposition="top right", textfont=dict(size=12),
                         marker=dict(size=9, color="#222"), name="Intersection", hoverinfo="skip"))

for i, (p, c) in enumerate(paths):
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                             line=dict(color=PATH_COLORS[i % len(PATH_COLORS)], width=4),
                             name=f"Path {i+1} (cost {c})"))

if ASSIGN:
    for name, c in [("Flow ≤ 80% of capacity", "#1b9e77"), ("80–100%", "#ff9f1c"), ("Over capacity", "#d62728")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=c, width=4), name=name))

if hl_edges:
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#1f3fff", width=5),
                             name=f"Route {hl_od}, increment {hl_step}"))

fig.update_layout(annotations=anns, height=820, margin=dict(l=10, r=10, t=10, b=10),
                  plot_bgcolor="white", legend=dict(orientation="h", y=1.02),
                  xaxis=dict(visible=False, range=[150, 1000]),
                  yaxis=dict(visible=False, range=[480, 1480], scaleanchor="x", scaleratio=1))
st.plotly_chart(fig, use_container_width=True)

# ---------------- results ----------------
if paths:
    st.subheader(f"{'Shortest path' if len(paths) == 1 else f'{len(paths)} shortest paths'}: zone {o} → zone {d}")
    st.dataframe(pd.DataFrame({
        "Rank": range(1, len(paths) + 1),
        "Path": [" → ".join(map(str, p)) for p, _ in paths],
        "Travel cost": [c for _, c in paths],
        "Min link capacity": [min(G[a][b]["cap"] for a, b in zip(p, p[1:])) for p, _ in paths],
    }), hide_index=True, use_container_width=True)

if ASSIGN:
    if not aon_rows:
        st.info("No OD pairs with positive demand are selected.")
    else:
        st.subheader(f"Capacity-restrained incremental assignment: {100 // inc_pct} × {inc_pct}%, t = t_f[1 + 0.10 (v/c)³]"
                     if INCR else "All-or-nothing assignment (shortest path, free-flow costs)"
                     if not mode.startswith("Multipath")
                     else f"Multipath assignment: {k} shortest routes, p(r) = (1/t_r) / Σ(1/t_x)")
        if INCR:
            tot = sum(q * final_cost[e_] for e_, q in flows.items())
            dem = sum(r["Flow"] for r in aon_rows)
        elif mode.startswith("Multipath"):
            tot = sum(r["Flow"] * r["Cost"] for r in aon_rows)
            dem = sum(r["Flow"] for r in aon_rows)
        else:
            tot = sum(r["Demand"] * r["Cost"] for r in aon_rows)
            dem = sum(r["Demand"] for r in aon_rows)
        m1, m2, m3 = st.columns(3)
        m1.metric("Total demand", f"{dem:,.0f}")
        m2.metric("Total travel cost (Σ v·t)" if INCR else "Total travel cost (veh·cost)", f"{tot:,.0f}")
        over = [(u, v) for (u, v), q in flows.items() if q > G[u][v]["cap"]]
        m3.metric("Links over capacity", len(over))
        st.dataframe(pd.DataFrame(aon_rows), hide_index=True, use_container_width=True)
        ft = pd.DataFrame([dict(From=u, To=v, Flow=round(q, 1), Capacity=G[u][v]["cap"],
                                **({"Final time": round(final_cost[(u, v)], 2)} if INCR else {}),
                                **{"V/C": round(q / G[u][v]["cap"], 2)},
                                Status="OVER" if q > G[u][v]["cap"] else "ok")
                           for (u, v), q in sorted(flows.items())])
        st.dataframe(ft, hide_index=True, use_container_width=True)

if INCR and aon_rows:
    st.subheader("How shortest paths change between increments")
    st.caption("After each increment every link time is recomputed from the flow loaded so far, and each OD pair is "
               "re-assigned to its current shortest path.")
    df = pd.DataFrame(aon_rows)
    wide = df.pivot_table(index=["O", "D"], columns="Step", values="Path", aggfunc="first")
    wide.columns = [f"Path @ increment {c}" for c in wide.columns]
    wide["Route changed?"] = wide.apply(lambda r: "YES" if r.nunique() > 1 else "no", axis=1)
    wide = wide.reset_index()
    st.dataframe(wide.style.apply(lambda r: ["background-color: #fff3cd" if r["Route changed?"] == "YES" else ""] * len(r), axis=1),
                 hide_index=True, use_container_width=True)
    st.markdown("**Flow assigned to each route (per OD pair)**")
    rt = df.groupby(["O", "D", "Path"], sort=False).agg(Flow=("Flow", "sum"),
                                                         Increments=("Step", lambda s: ", ".join(map(str, s)))).reset_index()
    rt["Share of OD demand"] = (rt["Flow"] / rt.groupby(["O", "D"])["Flow"].transform("sum")).round(3)
    st.dataframe(rt, hide_index=True, use_container_width=True)
    with st.expander("Link travel times used in each increment"):
        tt = pd.DataFrame({f"Increment {i}": {f"{u}→{v}": round(c, 2) for (u, v), c in sc.items()}
                           for i, sc in enumerate(step_costs, 1)})
        tt.insert(0, "Free-flow", {f"{u}→{v}": c for (u, v), c in ((e_, G[e_[0]][e_[1]]["cost"]) for e_ in G.edges)})
        tt["Final"] = {f"{u}→{v}": round(c, 2) for (u, v), c in final_cost.items()}
        st.dataframe(tt, use_container_width=True)

with st.expander("Link table (costs and capacities)"):
    st.dataframe(pd.DataFrame(EDGES).rename(columns={"u": "From", "v": "To", "cost": "Cost", "cap": "Capacity"})
                 [["From", "To", "Cost", "Capacity"]], hide_index=True)
st.caption("Cost labels sit beside each directed link (in incremental mode they show the final congested time); green labels are link capacities (applied to both directions). "
           "Link 11→8 is one-way. Other zones are not allowed as through-nodes.")
