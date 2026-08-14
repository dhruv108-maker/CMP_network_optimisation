
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import networkx as nx
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    from builds.visualise import visualize_solution
except Exception:
    visualize_solution = None


PROJECT_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """
    Load benchmark configuration from a separate JSON file.

    This script intentionally does not keep a large in-file default config.
    It expects benchmark_config.json (or the provided path) to exist.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "benchmark_config.json"

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            f"Create benchmark_config.json or pass an explicit config path."
        )

    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_output_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_path(base_dir: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    return p if p.is_absolute() else (base_dir / p).resolve()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_node_positions(config: Dict[str, Any], base_dir: Path) -> Dict[int, Tuple[float, float]]:
    node_file = resolve_path(base_dir, config["paths"]["node_file"])
    pos_file = resolve_path(base_dir, config["paths"].get("node_positions_file", ""))

    if pos_file.exists():
        try:
            with open(pos_file, "rb") as fh:
                pos = joblib.load(fh)
            if isinstance(pos, dict) and pos:
                return {int(k): (float(v[0]), float(v[1])) for k, v in pos.items()}
        except Exception:
            pass

    nodes_df = pd.read_csv(node_file)
    if not {"node_id", "lon", "lat"}.issubset(nodes_df.columns):
        return {}

    pos = {int(row.node_id): (float(row.lon), float(row.lat)) for _, row in nodes_df.iterrows()}
    try:
        with open(pos_file, "wb") as fh:
            joblib.dump(pos, fh)
    except Exception:
        pass
    return pos


def load_weather_delay_factor(config: Dict[str, Any], base_dir: Path) -> float:
    model_path = resolve_path(base_dir, config["project"]["weather_model_file"])
    if not model_path.exists():
        return 1.0

    try:
        model = joblib.load(model_path)
        weather = config["weather"]
        weather_input = pd.DataFrame([{
            "precip_mm": float(weather["precip_mm"]),
            "temp_c": float(weather["temp_c"]),
            "cloud_pct": float(weather["cloud_pct"]),
            "season": float(weather["season"]),
        }])
        pred = model.predict(weather_input)
        return max(1.0, float(pred[0]))
    except Exception:
        return 1.0


def build_graph(config: Dict[str, Any]) -> Tuple[nx.MultiDiGraph, pd.DataFrame]:
    base_dir = Path(__file__).resolve().parent
    edge_path = resolve_path(base_dir, config["paths"]["edge_file"])
    edges_df = pd.read_csv(edge_path).reset_index(drop=True)

    for col in ["u", "v"]:
        edges_df[col] = edges_df[col].astype(int)
    if "mode" not in edges_df.columns:
        edges_df["mode"] = "road"

    delay_factor = load_weather_delay_factor(config, base_dir)

    graph = nx.MultiDiGraph()
    for idx, row in enumerate(edges_df.itertuples(index=False)):
        graph.add_edge(
            int(row.u),
            int(row.v),
            key=int(idx),
            edge_id=int(idx),
            weight=float(row.travel_time_hr) * delay_factor,
            travel_time_hr=float(row.travel_time_hr),
            cost=float(row.cost),
            co2_kg=float(row.co2_kg),
            mode=str(getattr(row, "mode", "road")),
            effective_time_hr=float(row.travel_time_hr) * delay_factor,
        )

    return graph, edges_df


def build_edge_registry(
    edges_df: pd.DataFrame,
    delay_factor: float,
    mu: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]], Dict[Tuple[int, int], List[Dict[str, Any]]], np.ndarray]:
    registry: List[Dict[str, Any]] = []
    adjacency: Dict[int, List[Dict[str, Any]]] = {}
    edge_lookup: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    travel = edges_df["travel_time_hr"].to_numpy(dtype=np.float32)
    cost = edges_df["cost"].to_numpy(dtype=np.float32)
    co2 = edges_df["co2_kg"].to_numpy(dtype=np.float32)

    norm_cost = (
        (travel * delay_factor) / mu["time"]
        + (cost * delay_factor) / mu["cost"]
        + (co2 * (1.0 + 0.3 * (delay_factor - 1.0))) / mu["co2"]
    ).astype(np.float32)

    for idx, row in enumerate(edges_df.itertuples(index=False)):
        arc = {
            "edge_id": int(idx),
            "u": int(row.u),
            "v": int(row.v),
            "travel_time_hr": float(row.travel_time_hr),
            "cost": float(row.cost),
            "co2_kg": float(row.co2_kg),
            "mode": str(getattr(row, "mode", "road")),
            "effective_time_hr": float(row.travel_time_hr) * float(delay_factor),
            "normalized_cost": float(norm_cost[idx]),
        }
        registry.append(arc)
        adjacency.setdefault(arc["u"], []).append(arc)
        edge_lookup.setdefault((arc["u"], arc["v"]), []).append(arc)

    return registry, adjacency, edge_lookup, norm_cost


# ---------------------------------------------------------------------------
# Route utilities
# ---------------------------------------------------------------------------

def route_to_nodes(route: Sequence[Dict[str, Any]], source: int) -> List[int]:
    nodes = [int(source)]
    for arc in route:
        nodes.append(int(arc["v"]))
    return nodes


def route_signature(route: Sequence[Dict[str, Any]]) -> Tuple[int, ...]:
    return tuple(int(a["edge_id"]) for a in route)


def edge_ids_to_str(route: Sequence[Dict[str, Any]]) -> str:
    return json.dumps([int(a["edge_id"]) for a in route])


def route_ids_from_str(route_ids: str) -> List[int]:
    try:
        vals = json.loads(route_ids)
        return [int(x) for x in vals]
    except Exception:
        return []


def choose_edge_between(
    ctx: Dict[str, Any],
    u: int,
    v: int,
    rng: Optional[random.Random] = None,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> Optional[Dict[str, Any]]:
    options = ctx["edge_lookup"].get((int(u), int(v)), [])
    if not options:
        return None

    if len(options) == 1:
        return options[0]

    scored: List[Tuple[Dict[str, Any], float]] = []
    for arc in options:
        desirability = 1.0 / (1.0 + arc["normalized_cost"])
        if tau is not None:
            score = float((max(tau[arc["edge_id"]], 1e-12) ** alpha) * (desirability ** beta))
        else:
            score = float(desirability ** beta)
        if rng is not None:
            score *= rng.uniform(0.9, 1.1)
        scored.append((arc, max(score, 1e-12)))

    if rng is None:
        return max(scored, key=lambda x: (x[1], -x[0]["edge_id"]))[0]

    arcs = [a for a, _ in scored]
    weights = [w for _, w in scored]
    return rng.choices(arcs, weights=weights, k=1)[0]


def build_route_from_nodes(
    nodes: Sequence[int],
    ctx: Dict[str, Any],
    rng: Optional[random.Random] = None,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> Optional[List[Dict[str, Any]]]:
    route: List[Dict[str, Any]] = []
    for u, v in zip(nodes[:-1], nodes[1:]):
        arc = choose_edge_between(ctx, int(u), int(v), rng=rng, tau=tau, alpha=alpha, beta=beta)
        if arc is None:
            return None
        route.append(arc)
    return route


def route_stats(route: Sequence[Dict[str, Any]], delay_factor: float) -> Dict[str, float]:
    travel_time = sum(a["travel_time_hr"] * delay_factor for a in route)
    total_cost = sum(a["cost"] for a in route)
    total_co2 = sum(a["co2_kg"] for a in route)
    return {
        "travel_time_hr": float(travel_time),
        "total_cost": float(total_cost),
        "total_co2_kg": float(total_co2),
        "path_edges": int(len(route)),
        "path_nodes": int(len(route) + 1),
        "air_edges": int(sum(1 for a in route if a["mode"] == "air")),
    }


def validate_route(route: Sequence[Dict[str, Any]], ctx: Dict[str, Any]) -> bool:
    if not route:
        return False
    curr = ctx["source"]
    visited = {curr}
    total_time = 0.0
    air_count = 0
    for arc in route:
        if int(arc["u"]) != curr:
            return False
        nxt = int(arc["v"])
        if nxt in visited:
            return False
        total_time += float(arc["effective_time_hr"])
        if total_time > ctx["constraints"]["T_MAX"] + 1e-9:
            return False
        if arc["mode"] == "air":
            air_count += 1
            if air_count > ctx["constraints"]["A_MAX"]:
                return False
        visited.add(nxt)
        curr = nxt
    return curr == ctx["dest"]

def route_ok(route: Sequence[Dict[str, Any]], ctx: Dict[str, Any]) -> bool:
    if not route or not validate_route(route, ctx):
        return False
    # keep routes in the same corridor length as the real network
    min_edges = max(10, int(len(ctx["shortest_path"]) * 0.85))
    return len(route) >= min_edges

def route_fitness(route: Sequence[Dict[str, Any]], ctx: Dict[str, Any]) -> float:
    if not route:
        return float("inf")
    ids = [int(a["edge_id"]) for a in route]
    return float(np.sum(ctx["normalized_cost_np"][ids]))


def batch_route_fitness(routes: Sequence[Sequence[Dict[str, Any]]], ctx: Dict[str, Any]) -> np.ndarray:
    if not routes:
        return np.array([], dtype=np.float32)
    return np.asarray([route_fitness(r, ctx) for r in routes], dtype=np.float32)


def shortest_path_tmax(graph: nx.MultiDiGraph, source: int, dest: int, multiplier: float) -> Tuple[float, List[int], float]:
    shortest_path = nx.shortest_path(graph, source, dest, weight="weight")
    shortest_time = nx.shortest_path_length(graph, source, dest, weight="weight")
    return float(shortest_time * multiplier), list(shortest_path), float(shortest_time)


def route_state(route: Sequence[Dict[str, Any]], source: int) -> Tuple[int, set[int], float, int]:
    current = int(source)
    visited = {current}
    time_used = 0.0
    air_count = 0
    for arc in route:
        current = int(arc["v"])
        visited.add(current)
        time_used += float(arc["effective_time_hr"])
        if arc["mode"] == "air":
            air_count += 1
    return current, visited, time_used, air_count


def feasible_outgoing_edges(
    ctx: Dict[str, Any],
    current: int,
    visited: set[int],
    time_used: float,
    air_count: int,
) -> List[Dict[str, Any]]:
    feasible: List[Dict[str, Any]] = []
    tmax = float(ctx["constraints"]["T_MAX"])
    amax = int(ctx["constraints"]["A_MAX"])
    for arc in ctx["adjacency"].get(int(current), []):
        nxt = int(arc["v"])
        if nxt in visited:
            continue
        if nxt not in ctx["reachable_to_dest"]:
            continue
        if arc["mode"] == "air" and air_count >= amax:
            continue
        if time_used + float(arc["effective_time_hr"]) > tmax + 1e-9:
            continue

        remaining = ctx["dist_to_dest"].get(nxt, math.inf)
        if not math.isfinite(remaining):
            continue
        if time_used + float(arc["effective_time_hr"]) + float(remaining) > tmax + 1e-9:
            continue
        feasible.append(arc)
    return feasible


def transition_score(
    arc: Dict[str, Any],
    ctx: Dict[str, Any],
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    rng: Optional[random.Random] = None,
) -> float:
    remaining = ctx["dist_to_dest"].get(int(arc["v"]), math.inf)
    if not math.isfinite(remaining):
        return 0.0

    eta = 1.0 / (1.0 + float(remaining))
    cost_term = 1.0 / (1.0 + float(arc["normalized_cost"]))
    base = (0.75 * eta + 0.25 * cost_term) ** beta

    if tau is not None:
        base *= float(max(tau[arc["edge_id"]], 1e-12) ** alpha)

    if rng is not None:
        base *= rng.uniform(0.9, 1.1)

    return max(float(base), 1e-12)


def complete_route_from_state(
    ctx: Dict[str, Any],
    current: int,
    visited: set[int],
    time_used: float,
    air_count: int,
    rng: random.Random,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    prefix_max_steps: int = 6,
    max_restarts: int = 25,
) -> Optional[List[Dict[str, Any]]]:
    graph = ctx["graph"]
    dest = int(ctx["dest"])

    for _ in range(max_restarts):
        curr = int(current)
        vis = set(visited)
        t = float(time_used)
        a = int(air_count)
        route: List[Dict[str, Any]] = []

        extra_steps = rng.randint(0, max(0, prefix_max_steps))
        for _ in range(extra_steps):
            if curr == dest:
                return route

            candidates = feasible_outgoing_edges(ctx, curr, vis, t, a)
            if not candidates:
                break

            scores = [transition_score(arc, ctx, tau=tau, alpha=alpha, beta=beta, rng=rng) for arc in candidates]
            top_k = min(4, len(candidates))
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:top_k]
            cand_list = [x[0] for x in ranked]
            weight_list = [x[1] for x in ranked]
            chosen = rng.choices(cand_list, weights=weight_list, k=1)[0]

            route.append(chosen)
            curr = int(chosen["v"])
            vis.add(curr)
            t += float(chosen["effective_time_hr"])
            if chosen["mode"] == "air":
                a += 1

        if curr == dest:
            return route

        try:
            suffix_nodes = nx.shortest_path(graph, curr, dest, weight="weight")
        except nx.NetworkXNoPath:
            continue

        if any(node in vis for node in suffix_nodes[1:-1]):
            continue

        suffix_route = build_route_from_nodes(
            suffix_nodes,
            ctx,
            rng=rng,
            tau=tau,
            alpha=alpha,
            beta=beta,
        )
        if suffix_route is None:
            continue

        route.extend(suffix_route)
        if validate_route(route, ctx):
            return route

    return None


def sample_route(
    ctx: Dict[str, Any],
    rng: random.Random,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    prefix_max_steps: int = 3,
    max_restarts: int = 25,
) -> Optional[List[Dict[str, Any]]]:
    return complete_route_from_state(
        ctx=ctx,
        current=int(ctx["source"]),
        visited={int(ctx["source"])},
        time_used=0.0,
        air_count=0,
        rng=rng,
        tau=tau,
        alpha=alpha,
        beta=beta,
        prefix_max_steps=prefix_max_steps,
        max_restarts=max_restarts,
    )


def mutate_route(
    ctx: Dict[str, Any],
    route: Sequence[Dict[str, Any]],
    rng: random.Random,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> Optional[List[Dict[str, Any]]]:
    if not route:
        return sample_route(ctx, rng, tau=tau, alpha=alpha, beta=beta)

    nodes = route_to_nodes(route, ctx["source"])
    if len(nodes) <= 3:
        return sample_route(ctx, rng, tau=tau, alpha=alpha, beta=beta)

    pivot = rng.randint(1, len(nodes) - 2)
    prefix_nodes = nodes[: pivot + 1]
    prefix_route = build_route_from_nodes(prefix_nodes, ctx, rng=rng, tau=tau, alpha=alpha, beta=beta)
    if prefix_route is None:
        return sample_route(ctx, rng, tau=tau, alpha=alpha, beta=beta)

    current, visited, time_used, air_count = route_state(prefix_route, ctx["source"])
    return complete_route_from_state(
        ctx=ctx,
        current=current,
        visited=visited,
        time_used=time_used,
        air_count=air_count,
        rng=rng,
        tau=tau,
        alpha=alpha,
        beta=beta,
        prefix_max_steps=3,
        max_restarts=20,
    )


def crossover_routes(
    route1: Sequence[Dict[str, Any]],
    route2: Sequence[Dict[str, Any]],
    ctx: Dict[str, Any],
    rng: random.Random,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> Optional[List[Dict[str, Any]]]:
    nodes1 = route_to_nodes(route1, ctx["source"])
    nodes2 = route_to_nodes(route2, ctx["source"])

    common = [n for n in nodes1[1:-1] if n in set(nodes2[1:-1])]
    if not common:
        return mutate_route(ctx, route1, rng, tau=tau, alpha=alpha, beta=beta)

    pivot = rng.choice(common)
    i = nodes1.index(pivot)
    prefix_nodes = nodes1[: i + 1]
    prefix_route = build_route_from_nodes(prefix_nodes, ctx, rng=rng, tau=tau, alpha=alpha, beta=beta)
    if prefix_route is None:
        return mutate_route(ctx, route1, rng, tau=tau, alpha=alpha, beta=beta)

    current, visited, time_used, air_count = route_state(prefix_route, ctx["source"])
    return complete_route_from_state(
        ctx=ctx,
        current=current,
        visited=visited,
        time_used=time_used,
        air_count=air_count,
        rng=rng,
        tau=tau,
        alpha=alpha,
        beta=beta,
        prefix_max_steps=3,
        max_restarts=20,
    )


def tournament_select(population: List[List[Dict[str, Any]]], fitnesses: np.ndarray, rng: random.Random, k: int = 3):
    if len(population) <= k:
        idx = int(np.argmin(fitnesses))
        return population[idx]

    idxs = rng.sample(range(len(population)), k)
    best_idx = min(idxs, key=lambda i: float(fitnesses[i]))
    return population[best_idx]


def initialize_population(
    ctx: Dict[str, Any],
    rng: random.Random,
    size: int,
    tau: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> List[List[Dict[str, Any]]]:
    population: List[List[Dict[str, Any]]] = []
    seen: set[Tuple[int, ...]] = set()

    max_attempts = max(size * 20, 500)
    attempts = 0
    while len(population) < size and attempts < max_attempts:
        if attempts % 50 == 0:
            print(
                f"[INIT] {len(population)}/{size} routes "
                f"after {attempts} attempts"
            )
        route = sample_route(ctx, rng, tau=tau, alpha=alpha, beta=beta)
        attempts += 1
        if route is None or not route_ok(route, ctx):
            continue
        sig = route_signature(route)
        if sig in seen:
            continue
        seen.add(sig)
        population.append(route)

    # Fallback: perturb existing routes until population is full.
    fallback_source = population[:] if population else []
    while len(population) < size and fallback_source:
        parent = rng.choice(fallback_source)
        child = mutate_route(ctx, parent, rng, tau=tau, alpha=alpha, beta=beta)
        if child is None:
            child = list(parent)
        sig = route_signature(child)
        if sig not in seen:
            seen.add(sig)
            population.append(child)
        else:
            # Still fill so algorithms can start, but keep duplicates minimal.
            population.append(child)

    if len(population) < size and not population:
        # Last resort: shortest route seed.
        shortest_nodes = nx.shortest_path(ctx["graph"], ctx["source"], ctx["dest"], weight="weight")
        seed = build_route_from_nodes(shortest_nodes, ctx, rng=rng, tau=tau, alpha=alpha, beta=beta)
        if seed is not None and route_ok(seed, ctx):
            population.append(seed)

    if len(population) < size and population:
        while len(population) < size:
            population.append(list(rng.choice(population)))

    return population


# ---------------------------------------------------------------------------
# Result and plotting helpers
# ---------------------------------------------------------------------------

def build_result(
    algorithm: str,
    route: Optional[Sequence[Dict[str, Any]]],
    best_fitness: float,
    runtime: float,
    convergence_iter: int,
    ctx: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if route is not None and not route_ok(route, ctx):
        route = None
    result = {
        "algorithm": algorithm,
        "best_fitness": float(best_fitness),
        "runtime_sec": float(runtime),
        "convergence_iteration": int(convergence_iter),
        "weather_delay_factor": float(ctx["delay_factor"]),
        "t_max": float(ctx["constraints"]["T_MAX"]),
        "source": int(ctx["source"]),
        "dest": int(ctx["dest"]),
        "route_ids": edge_ids_to_str(route) if route else "[]",
        "route_nodes": json.dumps(route_to_nodes(route, ctx["source"])) if route else "[]",
    }
    if route:
        result.update(route_stats(route, ctx["delay_factor"]))
    else:
        result.update({
            "travel_time_hr": math.nan,
            "total_cost": math.nan,
            "total_co2_kg": math.nan,
            "path_edges": 0,
            "path_nodes": 0,
            "air_edges": 0,
        })
    if extra:
        result.update(extra)
    return result


def save_route_visualization(ctx: Dict[str, Any], route_ids: List[int], out_path: Path, title: str) -> None:
    if not route_ids or visualize_solution is None:
        return
    route_edges = [ctx["edge_registry"][eid] for eid in route_ids if 0 <= eid < len(ctx["edge_registry"])]
    if not route_edges:
        return

    try:
        visualize_solution(
            ctx["edges_df"],
            route_edges,
            ctx["pos"],
            ctx["source"],
            ctx["dest"],
            title=title,
            save_path=out_path,
        )
    except TypeError:
        visualize_solution(ctx["edges_df"], route_edges, ctx["pos"], ctx["source"], ctx["dest"], title=title)
        if MATPLOTLIB_AVAILABLE:
            fig = plt.gcf()
            fig.savefig(out_path, bbox_inches="tight", dpi=220)
            plt.close(fig)


def save_convergence_plot(history: Sequence[float], out_path: Path, title: str) -> None:
    if not MATPLOTLIB_AVAILABLE or not history:
        return
    fig, ax = plt.subplots(figsize=(9, 5), dpi=220)
    ax.plot(list(history))
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_network_debug(ctx: Dict[str, Any]) -> None:
    spath = nx.shortest_path(ctx["graph"], ctx["source"], ctx["dest"], weight="weight")
    stime = nx.shortest_path_length(ctx["graph"], ctx["source"], ctx["dest"], weight="weight")
    print("\n========== NETWORK DEBUG ==========")
    print(f"SOURCE = {ctx['source']}")
    print(f"DEST   = {ctx['dest']}")
    print("PATH EXISTS =", nx.has_path(ctx["graph"], ctx["source"], ctx["dest"]))
    print(f"Shortest Time = {stime:.4f}")
    print(f"Shortest Path Nodes = {len(spath)}")
    print(f"T_MAX = {ctx['constraints']['T_MAX']:.4f}")
    print(f"DEST InDegree = {ctx['graph'].in_degree(ctx['dest'])}")
    print(f"DEST OutDegree = {ctx['graph'].out_degree(ctx['dest'])}")
    print("Shortest Path:")
    print(spath)
    print("===================================\n")


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

def get_worker_context(config: Dict[str, Any]) -> Dict[str, Any]:
    base_dir = Path(__file__).resolve().parent
    graph, edges_df = build_graph(config)
    pos = load_node_positions(config, base_dir)

    if config["graph"].get("largest_connected_component_only", True):
        ug = graph.to_undirected()
        largest_cc = max(nx.connected_components(ug), key=len)
        graph = graph.subgraph(largest_cc).copy()
        valid_nodes = set(graph.nodes())
        edges_df = edges_df[edges_df["u"].isin(valid_nodes) & edges_df["v"].isin(valid_nodes)].reset_index(drop=True)

    graph_cfg = config["graph"]
    if graph_cfg.get("auto_select_source_dest", False):
        source_candidates = [n for n in graph.nodes() if graph.out_degree(n) > 0]
        if not source_candidates:
            raise ValueError("No valid source node with outgoing edges.")
        source = int(random.choice(source_candidates))
        lengths_from_source = nx.single_source_dijkstra_path_length(graph, source, weight="weight")
        lengths_from_source.pop(source, None)
        if not lengths_from_source:
            raise ValueError("SOURCE has no reachable destination nodes.")
        dest = int(max(lengths_from_source, key=lengths_from_source.get))
    else:
        source = int(graph_cfg["source"])
        dest = int(graph_cfg["dest"])
        if source not in graph or dest not in graph:
            raise ValueError(f"SOURCE ({source}) or DEST ({dest}) not in graph after filtering.")
        if not nx.has_path(graph, source, dest):
            raise ValueError(f"No path exists between SOURCE={source} and DEST={dest} in this network.")

    constraints_cfg = config["constraints"]
    tmax_mode = str(constraints_cfg.get("t_max_mode", "shortest_path")).lower()
    if tmax_mode == "shortest_path":
        t_max, shortest_path, shortest_time = shortest_path_tmax(graph, source, dest, float(constraints_cfg.get("tmax_multiplier", 1.5)))
    else:
        shortest_path = nx.shortest_path(graph, source, dest, weight="weight")
        shortest_time = nx.shortest_path_length(graph, source, dest, weight="weight")
        t_max = float(shortest_time * (1.0 + float(constraints_cfg.get("safety_margin", 0.2))))

    mu = {
        "time": float(edges_df["travel_time_hr"].mean()),
        "cost": float(edges_df["cost"].mean()),
        "co2": float(edges_df["co2_kg"].mean()),
    }

    delay_factor = load_weather_delay_factor(config, base_dir)
    registry, adjacency, edge_lookup, norm_cost = build_edge_registry(edges_df, delay_factor, mu)

    dist_to_dest = nx.single_source_dijkstra_path_length(graph.reverse(copy=False), dest, weight="weight")

    ctx = {
        "config": config,
        "graph": graph,
        "edges_df": edges_df,
        "pos": pos,
        "edge_registry": registry,
        "adjacency": adjacency,
        "edge_lookup": edge_lookup,
        "dist_to_dest": dist_to_dest,
        "reachable_to_dest": set(dist_to_dest.keys()),
        "mu": mu,
        "delay_factor": delay_factor,
        "constraints": {"T_MAX": float(t_max), "A_MAX": int(constraints_cfg.get("a_max", 1))},
        "source": source,
        "dest": dest,
        "normalized_cost_np": np.asarray(norm_cost, dtype=np.float32),
        "ga": config["ga"],
        "pso": config["pso"],
        "gwo": config["gwo"],
        "haco": config["haco"],
        "verbose": bool(config["benchmark"].get("verbose", False)),
        "shortest_path": shortest_path,
        "shortest_time": shortest_time,
    }
    print_network_debug(ctx)
    return ctx


# ---------------------------------------------------------------------------
# Metaheuristics
# ---------------------------------------------------------------------------

def run_ga(ctx: Dict[str, Any], seed: int) -> Dict[str, Any]:
    start = time.time()
    rng = random.Random(seed)
    ga = ctx["ga"]

    population = initialize_population(
        ctx=ctx,
        rng=rng,
        size=int(ga["population_size"]),
    )
    print(
        f"GA initialized with "
        f"{len(population)} routes"
    )
    if not population:
        raise ValueError("GA could not initialize any feasible routes.")

    best_path: Optional[List[Dict[str, Any]]] = None
    best_fitness = float("inf")
    convergence_generation = 0
    history: List[float] = []

    elite_count = max(2, int(max(0.05 * int(ga["population_size"]), int(ga.get("elitism_rate", 0.2) * int(ga["population_size"])))))

    for generation in range(int(ga["generations"])):
        fitnesses = batch_route_fitness(population, ctx)
        order = np.argsort(fitnesses)
        population = [population[i] for i in order]
        fitnesses = fitnesses[order]

        if float(fitnesses[0]) < best_fitness:
            best_fitness = float(fitnesses[0])
            best_path = list(population[0])
            convergence_generation = generation + 1

        history.append(best_fitness)

        if ctx["verbose"]:
            print(f"GA Gen {generation + 1}/{ga['generations']} | Best Fitness = {best_fitness:.4f}")

        elites = [list(population[i]) for i in range(min(elite_count, len(population)))]
        new_population: List[List[Dict[str, Any]]] = elites[:]

        while len(new_population) < int(ga["population_size"]):
            parent1 = tournament_select(population, fitnesses, rng, k=3)
            parent2 = tournament_select(population, fitnesses, rng, k=3)

            if rng.random() < float(ga["crossover_rate"]):
                child = crossover_routes(parent1, parent2, ctx, rng)
            else:
                child = list(parent1)

            if child is None or rng.random() < float(ga["mutation_rate"]):
                mutated = mutate_route(ctx, child if child else parent1, rng)
                if mutated is not None:
                    child = mutated

            if child is None or not route_ok(child, ctx):
                child = sample_route(ctx, rng)

            if child is None or not route_ok(child, ctx):
                child = list(parent1)

            new_population.append(child)

        # small dedup pass
        uniq: List[List[Dict[str, Any]]] = []
        seen = set()
        for route in new_population:
            sig = route_signature(route)
            if sig not in seen:
                seen.add(sig)
                uniq.append(route)
        while len(uniq) < int(ga["population_size"]):
            candidate = sample_route(ctx, rng)
            if candidate is None or not route_ok(candidate, ctx):
                candidate = list(rng.choice(population))
            uniq.append(candidate)

        population = uniq[: int(ga["population_size"])]

    runtime = time.time() - start
    return build_result(
        "GA",
        best_path,
        best_fitness,
        runtime,
        convergence_generation,
        ctx,
        extra={
            "population_size": int(ga["population_size"]),
            "generations": int(ga["generations"]),
            "history": json.dumps(history),
        },
    )


def run_pso(ctx: Dict[str, Any], seed: int) -> Dict[str, Any]:
    start = time.time()
    rng = random.Random(seed)
    pso = ctx["pso"]

    

    particles: List[Dict[str, Any]] = []
    init_routes = initialize_population(ctx, rng, int(pso["particles"]))
    for route in init_routes:
        particles.append({
            "route": list(route),
            "pbest_route": list(route),
            "pbest_fitness": route_fitness(route, ctx),
        })

    print(
        f"PSO initialized with "
        f"{len(particles)} Particles"
    )

    if not particles:
        raise ValueError("PSO could not initialize any feasible routes.")

    best_idx = int(np.argmin([p["pbest_fitness"] for p in particles]))
    gbest_route = list(particles[best_idx]["pbest_route"])
    gbest_fitness = float(particles[best_idx]["pbest_fitness"])
    convergence_iteration = 0
    history: List[float] = []

    w = float(pso["w"])
    c1 = float(pso["c1"])
    c2 = float(pso["c2"])

    for iteration in range(int(pso["iterations"])):
        for particle in particles:
            r = rng.random()
            if r < w:
                candidate = mutate_route(ctx, particle["route"], rng)
            elif r < w + c1:
                candidate = crossover_routes(particle["route"], particle["pbest_route"], ctx, rng)
            elif r < w + c1 + c2:
                candidate = crossover_routes(particle["route"], gbest_route, ctx, rng)
            else:
                candidate = sample_route(ctx, rng)

            if candidate is None or not route_ok(candidate, ctx):
                candidate = mutate_route(ctx, particle["route"], rng)
            if candidate is None or not route_ok(candidate, ctx):
                candidate = sample_route(ctx, rng)
            if candidate is None or not route_ok(candidate, ctx):
                candidate = list(particle["route"])

            cand_fit = route_fitness(candidate, ctx)
            particle["route"] = candidate

            if cand_fit < particle["pbest_fitness"]:
                particle["pbest_fitness"] = cand_fit
                particle["pbest_route"] = list(candidate)
            if cand_fit < gbest_fitness:
                gbest_fitness = cand_fit
                gbest_route = list(candidate)
                convergence_iteration = iteration + 1

        history.append(gbest_fitness)
        if ctx["verbose"]:
            print(f"PSO Iter {iteration + 1}/{pso['iterations']} | Best Fitness = {gbest_fitness:.4f}")

    runtime = time.time() - start
    return build_result(
        "PSO",
        gbest_route,
        gbest_fitness,
        runtime,
        convergence_iteration,
        ctx,
        extra={
            "particles": int(pso["particles"]),
            "iterations": int(pso["iterations"]),
            "history": json.dumps(history),
        },
    )


def run_gwo(ctx: Dict[str, Any], seed: int) -> Dict[str, Any]:
    start = time.time()
    rng = random.Random(seed)
    gwo = ctx["gwo"]

    wolves = initialize_population(ctx, rng, int(gwo["wolves"]))
    if len(wolves) < 3:
        raise ValueError("GWO needs at least 3 feasible routes to start.")

    best_route: Optional[List[Dict[str, Any]]] = None
    best_fitness = float("inf")
    convergence_iteration = 0
    history: List[float] = []

    print(
        f"GWO initialized with "
        f"{len(wolves)} wolves"
    )

    for iteration in range(int(gwo["iterations"])):
        wolves_fitness = batch_route_fitness(wolves, ctx)
        order = np.argsort(wolves_fitness)
        wolves = [wolves[i] for i in order]
        wolves_fitness = wolves_fitness[order]

        alpha, beta, delta = wolves[0], wolves[1], wolves[2]
        alpha_fit = float(wolves_fitness[0])

        if alpha_fit < best_fitness:
            best_fitness = alpha_fit
            best_route = list(alpha)
            convergence_iteration = iteration + 1

        new_wolves: List[List[Dict[str, Any]]] = [list(alpha), list(beta), list(delta)]
        while len(new_wolves) < int(gwo["wolves"]):
            r = rng.random()
            if r < 0.40:
                candidate = mutate_route(ctx, alpha, rng)
            elif r < 0.70:
                candidate = mutate_route(ctx, beta, rng)
            elif r < 0.90:
                candidate = mutate_route(ctx, delta, rng)
            else:
                candidate = sample_route(ctx, rng)

            if candidate is None or not route_ok(candidate, ctx):
                candidate = sample_route(ctx, rng)

            if candidate is None or not route_ok(candidate, ctx):
                candidate = list(rng.choice(wolves))

            if candidate is None or not route_ok(candidate, ctx):
                candidate = list(alpha)

            new_wolves.append(candidate)

        # keep unique-ish but do not collapse diversity
        wolves = new_wolves[: int(gwo["wolves"])]

        history.append(best_fitness)
        if ctx["verbose"]:
            print(f"GWO Iter {iteration + 1}/{gwo['iterations']} | Best Fitness = {best_fitness:.4f}")

    runtime = time.time() - start
    return build_result(
        "GWO",
        best_route,
        best_fitness,
        runtime,
        convergence_iteration,
        ctx,
        extra={
            "wolves": int(gwo["wolves"]),
            "iterations": int(gwo["iterations"]),
            "history": json.dumps(history),
        },
    )


def run_haco(ctx: Dict[str, Any], seed: int) -> Dict[str, Any]:
    start = time.time()
    rng = random.Random(seed)
    haco = ctx["haco"]

    tau = np.ones(len(ctx["edge_registry"]), dtype=np.float32)
    best_path: Optional[List[Dict[str, Any]]] = None
    best_fitness = float("inf")
    convergence_iteration = 0
    history: List[float] = []

    max_ant = int(haco["max_ant"])
    max_iter = int(haco["max_iter"])
    alpha = float(haco["alpha"])
    beta = float(haco["beta"])
    rho = float(haco["rho"])
    q = float(haco["q"])

    print(f"HACO initialized with {max_ant} ants and {max_iter} iterations")

    for iteration in range(max_iter):
        ant_paths: List[List[Dict[str, Any]]] = []
        for _ in range(max_ant):
            route = sample_route(
                ctx,
                rng,
                tau=tau,
                alpha=alpha,
                beta=beta,
                prefix_max_steps=3,
                max_restarts=20,
            )
            if route is not None and route_ok(route, ctx):
                ant_paths.append(route)

        if not ant_paths:
            tau *= (1.0 - rho)
            history.append(best_fitness)
            continue

        fitnesses = batch_route_fitness(ant_paths, ctx)
        best_idx = int(np.argmin(fitnesses))
        iter_best = ant_paths[best_idx]
        iter_best_fit = float(fitnesses[best_idx])

        tau *= (1.0 - rho)
        deposit = q / max(iter_best_fit, 1e-9)
        for arc in iter_best:
            tau[int(arc["edge_id"])] += deposit

        if iter_best_fit < best_fitness:
            best_fitness = iter_best_fit
            best_path = list(iter_best)
            convergence_iteration = iteration + 1

        history.append(best_fitness)
        if ctx["verbose"]:
            print(f"HACO Iter {iteration + 1}/{max_iter} | Best Fitness = {best_fitness:.4f}")

    runtime = time.time() - start
    return build_result(
        "HACO",
        best_path,
        best_fitness,
        runtime,
        convergence_iteration,
        ctx,
        extra={
            "max_ant": int(haco["max_ant"]),
            "iterations": int(haco["max_iter"]),
            "history": json.dumps(history),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark orchestration
# ---------------------------------------------------------------------------

def plot_summary(summary_df: pd.DataFrame, config: Dict[str, Any], output_dir: Path) -> None:
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available; skipping plots.")
        return

    plotting = config.get("plotting", {})
    graphs_dir = ensure_output_dir(output_dir / config["paths"].get("graphs_dir", "graphs"))
    ordered = summary_df.sort_values("best_fitness_mean", ascending=True)
    dpi = int(plotting.get("dpi", 220))
    bar_width = float(plotting.get("bar_width", 0.65))
    rot = int(plotting.get("rotate_x_labels", 0))

    def save_bar(column: str, title: str, ylabel: str, filename: str):
        fig, ax = plt.subplots(figsize=(9, 5), dpi=dpi)
        ax.bar(ordered["algorithm"], ordered[column], width=bar_width)
        ax.set_title(title)
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=rot)
        fig.tight_layout()
        path = graphs_dir / filename
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    paths = [
        save_bar("best_fitness_mean", "Mean Best Fitness by Algorithm", "Best fitness (mean)", config["paths"]["summary_plot_fitness"]),
        save_bar("runtime_mean", "Mean Runtime by Algorithm", "Runtime (s, mean)", config["paths"]["summary_plot_runtime"]),
        save_bar("total_cost_mean", "Mean Total Cost by Algorithm", "Total cost (mean)", config["paths"]["summary_plot_cost"]),
        save_bar("total_co2_mean", "Mean Total CO2 by Algorithm", "CO2 (mean)", config["paths"]["summary_plot_co2"]),
    ]
    print("Saved plots:")
    for p in paths:
        print(f"- {p}")


def save_convergence_plots(results_df: pd.DataFrame, results_by_key: Dict[Tuple[int, str], Dict[str, Any]], config: Dict[str, Any]) -> None:
    if not config["benchmark"].get("save_convergence_plots", True) or not MATPLOTLIB_AVAILABLE:
        return

    base_dir = Path(__file__).resolve().parent
    out_dir = ensure_output_dir(resolve_path(base_dir, config["paths"]["output_dir"]))
    graphs_dir = ensure_output_dir(out_dir / Path(config["paths"].get("graphs_dir", "graphs")))

    for alg in ["GA", "PSO", "GWO", "HACO"]:
        subset = results_df[results_df["algorithm"] == alg].copy()
        if subset.empty:
            continue
        best_row = subset.sort_values("best_fitness").iloc[0]
        history_json = results_by_key.get((int(best_row["run"]), alg), {}).get("history", "[]")
        try:
            history = json.loads(history_json)
        except Exception:
            history = []
        out_path = graphs_dir / f"{alg.lower()}_convergence.png"
        save_convergence_plot(history, out_path, f"{config['graph'].get('figure_title_prefix', 'CMP Benchmark')} - {alg} Convergence")


def save_representative_routes(results_df: pd.DataFrame, results_by_key: Dict[Tuple[int, str], Dict[str, Any]], config: Dict[str, Any]) -> None:
    if not config["benchmark"].get("save_route_visuals", True):
        return

    base_dir = Path(__file__).resolve().parent
    out_dir = ensure_output_dir(resolve_path(base_dir, config["paths"]["output_dir"]))
    graphs_dir = ensure_output_dir(out_dir / Path(config["paths"].get("graphs_dir", "graphs")))

    for alg in ["GA", "PSO", "GWO", "HACO"]:
        subset = results_df[results_df["algorithm"] == alg].copy()
        if subset.empty:
            continue
        mean_fit = float(subset["best_fitness"].mean())
        subset["fit_gap"] = (subset["best_fitness"] - mean_fit).abs()
        representative = subset.sort_values(["fit_gap", "best_fitness"]).iloc[0]
        route_ids = route_ids_from_str(str(representative.get("route_ids", "[]")))
        ctx = results_by_key.get((int(representative["run"]), alg), {}).get("ctx")
        if ctx is None:
            continue
        out_path = graphs_dir / f"{alg.lower()}_representative_route.png"
        save_route_visualization(ctx, route_ids, out_path, f"{config['graph'].get('figure_title_prefix', 'CMP Benchmark')} - {alg} Representative Route")


def run_single_benchmark(run_id: int, config: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    seed_base = int(config["benchmark"]["base_seed"])

    # Make a deep-ish copy so per-run edits do not leak across runs.
    run_config = json.loads(json.dumps(config))
    ctx = dict(get_worker_context(run_config))
    ctx["run_id"] = int(run_id)

    print(f"\n========== BENCHMARK RUN {run_id + 1}/{config['benchmark']['num_runs']} ==========")
    print(f"🌦️  Weather delay factor: {ctx['delay_factor']:.3f}")
    print(f"⏱️  Auto-calculated T_MAX = {ctx['constraints']['T_MAX']:.2f} hours")
    print("Compute backend: numpy")
    print(f"Source/Dest: {ctx['source']} -> {ctx['dest']}")

    algo_seeds = {
        "GA": seed_base + run_id * 10 + 1,
        "PSO": seed_base + run_id * 10 + 2,
        "GWO": seed_base + run_id * 10 + 3,
        "HACO": seed_base + run_id * 10 + 4,
    }

    ga = run_ga(ctx, algo_seeds["GA"])
    ga["run"] = run_id

    pso = run_pso(ctx, algo_seeds["PSO"])
    pso["run"] = run_id

    gwo = run_gwo(ctx, algo_seeds["GWO"])
    gwo["run"] = run_id

    haco = run_haco(ctx, algo_seeds["HACO"])
    haco["run"] = run_id

    return [ga, pso, gwo, haco], ctx


def run_benchmark(config: Dict[str, Any]) -> pd.DataFrame:
    base_dir = Path(__file__).resolve().parent
    output_dir = ensure_output_dir(resolve_path(base_dir, config["paths"]["output_dir"]))
    ensure_output_dir(output_dir / Path(config["paths"].get("graphs_dir", "graphs")))

    num_runs = int(config["benchmark"]["num_runs"])
    all_results: List[Dict[str, Any]] = []
    results_by_key: Dict[Tuple[int, str], Dict[str, Any]] = {}

    for run_id in range(num_runs):
        run_results, ctx = run_single_benchmark(run_id, config)
        all_results.extend(run_results)
        for r in run_results:
            results_by_key[(int(r["run"]), str(r["algorithm"]))] = {
                "history": r.get("history", "[]"),
                "ctx": ctx,
            }

    benchmark_df = pd.DataFrame(all_results).sort_values(["run", "algorithm"]).reset_index(drop=True)
    benchmark_df.to_csv(output_dir / config["paths"]["all_runs_csv"], index=False)

    summary_df = (
        benchmark_df.groupby("algorithm")
        .agg(
            best_fitness_mean=("best_fitness", "mean"),
            best_fitness_std=("best_fitness", "std"),
            best_fitness_min=("best_fitness", "min"),
            best_fitness_max=("best_fitness", "max"),
            travel_time_mean=("travel_time_hr", "mean"),
            total_cost_mean=("total_cost", "mean"),
            total_co2_mean=("total_co2_kg", "mean"),
            runtime_mean=("runtime_sec", "mean"),
            runtime_std=("runtime_sec", "std"),
        )
        .reset_index()
        .sort_values(by="best_fitness_mean", ascending=True)
    )
    summary_df.to_csv(output_dir / config["paths"]["summary_csv"], index=False)

    plot_summary(summary_df, config, output_dir)
    save_convergence_plots(benchmark_df, results_by_key, config)
    save_representative_routes(benchmark_df, results_by_key, config)

    print("\n========== FINAL BENCHMARK SUMMARY ==========")
    print(summary_df[["algorithm", "best_fitness_mean", "best_fitness_std", "travel_time_mean", "total_cost_mean", "total_co2_mean", "runtime_mean"]])
    return summary_df


def main() -> None:
    config_path = PROJECT_ROOT / "benchmark_config.json"
    config = load_config(config_path)
    run_benchmark(config)
    print("\nBenchmark Complete.")


if __name__ == "__main__":
    main()
