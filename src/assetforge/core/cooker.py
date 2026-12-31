"""Pull-based topological DAG cook engine with pruning, cycle checks, and content-hash cache."""

from __future__ import annotations

import ast
import json
import operator
import re
import time
from dataclasses import dataclass, field
from typing import Any

import xxhash

from assetforge.core.graph import AssetGraph, EdgeSpec, NodeSpec, SubgraphDef
from assetforge.core.registry import EngineRegistry, registry as default_registry
from assetforge.core.rng import PCG32
from assetforge.core.types import SocketType, canonical_float


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_VAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def _safe_eval_math_expr(expr: str, bindings: dict[str, Any]) -> Any:
    """Safely evaluate simple arithmetic expressions containing `$var` references."""
    s = expr.strip()
    # Direct exact reference like "$width" or "$color" preserves any type (list/str/dict/num)
    m_exact = re.fullmatch(r"\$([A-Za-z_][A-Za-z0-9_]*)", s)
    if m_exact:
        name = m_exact.group(1)
        if name in bindings:
            return bindings[name]
        return expr
    if "$" not in s:
        return expr

    # Replace `$name` tokens with valid Python identifiers `v_<name>` for safe AST eval
    local_vars: dict[str, float] = {}
    all_numeric = True

    def repl(m: re.Match[str]) -> str:
        nonlocal all_numeric
        k = m.group(1)
        if k not in bindings:
            all_numeric = False
            return m.group(0)
        val = bindings[k]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            ident = f"__v_{k}"
            local_vars[ident] = float(val)
            return ident
        all_numeric = False
        return str(val)

    transformed = _VAR_RE.sub(repl, s)
    if not all_numeric:
        # String interpolation fallback (e.g. "step_$iter")
        return _VAR_RE.sub(lambda m: str(bindings.get(m.group(1), m.group(0))), s)

    try:
        tree = ast.parse(transformed, mode="eval")
    except SyntaxError:
        return _VAR_RE.sub(lambda m: str(bindings.get(m.group(1), m.group(0))), s)

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in local_vars:
            return local_vars[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return float(_SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
            return float(_SAFE_UNOPS[type(node.op)](_eval(node.operand)))
        raise ValueError("Unsupported expression node")

    try:
        res = _eval(tree)
        if abs(res - round(res)) < 1e-12 and all(
            isinstance(bindings[m.group(1)], int) for m in _VAR_RE.finditer(s) if m.group(1) in bindings
        ) and "/" not in s and "." not in s:
            return int(round(res))
        return res
    except Exception:
        return _VAR_RE.sub(lambda m: str(bindings.get(m.group(1), m.group(0))), s)


def _substitute_params(obj: Any, bindings: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        return _safe_eval_math_expr(obj, bindings)
    if isinstance(obj, list):
        return [_substitute_params(x, bindings) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_params(v, bindings) for k, v in obj.items()}
    return obj


def _resolve_subgraph_def(graph: AssetGraph, params: dict[str, Any], node_id: str) -> SubgraphDef:
    sub_name = params.get("subgraph")
    if sub_name is not None:
        if sub_name not in graph.subgraphs:
            raise CookError(f"Node {node_id!r} references unknown subgraph {sub_name!r}")
        return graph.subgraphs[sub_name]
    if "nodes" in params:
        return SubgraphDef.model_validate(
            {
                "inputs": params.get("inputs", []),
                "outputs": params.get("outputs", []),
                "nodes": params.get("nodes", []),
                "edges": params.get("edges", []),
                "default_params": params.get("default_params", {}),
            }
        )
    raise CookError(f"Meta-node {node_id!r} must specify 'subgraph' name or inline 'nodes'")


def _instantiate_subgraph(
    sub: SubgraphDef,
    prefix: str,
    bindings: dict[str, Any],
) -> tuple[list[NodeSpec], list[EdgeSpec], dict[str, list[tuple[str, str]]], dict[str, tuple[str, str]]]:
    """Instantiate a SubgraphDef with prefixed IDs and substituted params.

    Returns (nodes, internal_edges, input_targets_by_port, output_source_by_port).
    """
    merged_bindings = {**sub.default_params, **bindings}
    inst_nodes: list[NodeSpec] = []
    for n in sub.nodes:
        inst_nodes.append(
            NodeSpec(
                id=f"{prefix}__{n.id}",
                type=n.type,
                params=_substitute_params(n.params, merged_bindings),
                label=n.label,
            )
        )

    inst_edges: list[EdgeSpec] = []
    in_targets: dict[str, list[tuple[str, str]]] = {}
    out_sources: dict[str, tuple[str, str]] = {}

    for e in sub.edges:
        fn, fs = e.from_node, e.from_socket
        tn, ts = e.to_node, e.to_socket
        if fn == "$in":
            in_targets.setdefault(fs, []).append((f"{prefix}__{tn}", ts))
        elif tn == "$out":
            out_sources[ts] = (f"{prefix}__{fn}", fs)
        else:
            inst_edges.append(EdgeSpec(**{"from": f"{prefix}__{fn}:{fs}", "to": f"{prefix}__{tn}:{ts}"}))

    return inst_nodes, inst_edges, in_targets, out_sources


def expand_graph(graph: AssetGraph, max_depth: int = 16) -> AssetGraph:
    """Expand all `graph.call` subgraphs and bounded `graph.repeat` zones into a flat DAG."""
    has_meta = any(n.type in ("graph.call", "graph.repeat") for n in graph.nodes)
    if not has_meta:
        return graph

    current = graph
    for depth in range(max_depth):
        meta_ids = {n.id for n in current.nodes if n.type in ("graph.call", "graph.repeat")}
        if not meta_ids:
            return current

        new_nodes: list[NodeSpec] = []
        new_edges: list[EdgeSpec] = []

        # Collect incoming/outgoing edges for meta nodes
        incoming_by_node: dict[str, list[EdgeSpec]] = {nid: [] for nid in meta_ids}
        outgoing_by_node: dict[str, list[EdgeSpec]] = {nid: [] for nid in meta_ids}
        for e in current.edges:
            if e.to_node in meta_ids:
                incoming_by_node[e.to_node].append(e)
            if e.from_node in meta_ids:
                outgoing_by_node[e.from_node].append(e)
            if e.from_node not in meta_ids and e.to_node not in meta_ids:
                new_edges.append(e)

        # Map (meta_id, port) -> resolved (real_node_id, real_socket) or list for multi-collect
        output_rewrite: dict[tuple[str, str], list[tuple[str, str]]] = {}
        input_rewrite: dict[tuple[str, str], list[tuple[str, str]]] = {}
        new_output_node = current.output_node

        for n in current.nodes:
            if n.type not in ("graph.call", "graph.repeat"):
                new_nodes.append(n)
                continue

            sub = _resolve_subgraph_def(current, n.params, n.id)
            reserved = {"subgraph", "nodes", "edges", "inputs", "outputs", "default_params", "iterations", "carry_in", "carry_out", "collect", "collect_mode"}
            user_bindings = {k: v for k, v in n.params.items() if k not in reserved}

            if n.type == "graph.call":
                i_nodes, i_edges, in_tgts, out_srcs = _instantiate_subgraph(sub, n.id, user_bindings)
                new_nodes.extend(i_nodes)
                new_edges.extend(i_edges)
                for port, tgts in in_tgts.items():
                    input_rewrite[(n.id, port)] = tgts
                for port, src in out_srcs.items():
                    output_rewrite[(n.id, port)] = [src]
                if new_output_node == n.id and out_srcs:
                    new_output_node = next(iter(out_srcs.values()))[0]

            elif n.type == "graph.repeat":
                iters = int(n.params.get("iterations", 1))
                if iters < 1 or iters > 64:
                    raise CookError(f"graph.repeat {n.id!r} iterations must be in [1, 64], got {iters}")
                carry_in = str(n.params.get("carry_in", "mesh"))
                carry_out = str(n.params.get("carry_out", carry_in))
                collect = bool(n.params.get("collect", False))
                collect_mode = str(n.params.get("collect_mode", "mesh")).lower()  # mesh | parts

                prev_out: tuple[str, str] | None = None
                collected_srcs: list[tuple[str, str]] = []
                all_in_ports: dict[str, list[tuple[str, str]]] = {}

                for it in range(iters):
                    iter_bindings = {
                        **user_bindings,
                        "iter": it,
                        "iterations": iters,
                        "iter_norm": float(it) / float(max(1, iters - 1)),
                    }
                    prefix = f"{n.id}__i{it}"
                    i_nodes, i_edges, in_tgts, out_srcs = _instantiate_subgraph(sub, prefix, iter_bindings)
                    new_nodes.extend(i_nodes)
                    new_edges.extend(i_edges)

                    for port, tgts in in_tgts.items():
                        if not collect and port == carry_in and it > 0 and prev_out is not None:
                            for tn, ts in tgts:
                                new_edges.append(
                                    EdgeSpec(**{"from": f"{prev_out[0]}:{prev_out[1]}", "to": f"{tn}:{ts}"})
                                )
                        else:
                            all_in_ports.setdefault(port, []).extend(tgts)

                    if carry_out in out_srcs:
                        prev_out = out_srcs[carry_out]
                        collected_srcs.append(prev_out)
                    elif out_srcs:
                        first_src = next(iter(out_srcs.values()))
                        prev_out = first_src
                        collected_srcs.append(first_src)

                for port, tgts in all_in_ports.items():
                    input_rewrite[(n.id, port)] = tgts

                if collect and collect_mode == "mesh":
                    merge_id = f"{n.id}__merge"
                    new_nodes.append(NodeSpec(id=merge_id, type="mesh.merge"))
                    for src_n, src_s in collected_srcs:
                        new_edges.append(EdgeSpec(**{"from": f"{src_n}:{src_s}", "to": f"{merge_id}:meshes"}))
                    output_rewrite[(n.id, carry_out)] = [(merge_id, "mesh")]
                    if new_output_node == n.id:
                        new_output_node = merge_id
                elif collect and collect_mode == "parts":
                    output_rewrite[(n.id, carry_out)] = collected_srcs
                else:
                    if prev_out is not None:
                        output_rewrite[(n.id, carry_out)] = [prev_out]
                        if new_output_node == n.id:
                            new_output_node = prev_out[0]

        # Rewire all edges touching meta_ids (including meta -> meta!)
        for e in current.edges:
            if e.from_node not in meta_ids and e.to_node not in meta_ids:
                continue
            srcs = (
                output_rewrite.get((e.from_node, e.from_socket), [])
                if e.from_node in meta_ids
                else [(e.from_node, e.from_socket)]
            )
            tgts = (
                input_rewrite.get((e.to_node, e.to_socket), [])
                if e.to_node in meta_ids
                else [(e.to_node, e.to_socket)]
            )
            for sn, ss in srcs:
                for tn, ts in tgts:
                    new_edges.append(EdgeSpec(**{"from": f"{sn}:{ss}", "to": f"{tn}:{ts}"}))

        current = current.model_copy(
            update={"nodes": new_nodes, "edges": new_edges, "output_node": new_output_node}
        )

    raise CookError(f"Subgraph/repeat expansion exceeded max recursion depth ({max_depth})")


class CookError(Exception):
    """Raised on invalid graph structure, socket mismatch, cycle, or node execution failure."""


@dataclass
class CookTraceEntry:
    node_id: str
    node_type: str
    content_hash: str
    cache_hit: bool
    elapsed_ms: float
    input_hashes: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "content_hash": self.content_hash,
            "cache_hit": self.cache_hit,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "input_hashes": self.input_hashes,
            "summary": self.summary,
        }


@dataclass
class CookResult:
    output_node: str
    output: Any
    node_outputs: dict[str, dict[str, Any]]
    trace: list[CookTraceEntry]
    pruned_nodes: list[str]
    total_ms: float
    cache_hits: int
    cache_misses: int

    def trace_to_dict(self) -> dict[str, Any]:
        return {
            "output_node": self.output_node,
            "total_ms": round(self.total_ms, 3),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "pruned_nodes": self.pruned_nodes,
            "nodes": [e.to_dict() for e in self.trace],
        }


class CookCache:
    """Bounded LRU-ish content-hash cache storing pure node outputs."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max_entries
        self._store: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def get(self, key: str) -> dict[str, Any] | None:
        return self._store.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        if key in self._store:
            return
        self._store[key] = value
        self._order.append(key)
        while len(self._order) > self._max_entries:
            oldest = self._order.pop(0)
            self._store.pop(oldest, None)

    def clear(self) -> None:
        self._store.clear()
        self._order.clear()

    def __len__(self) -> int:
        return len(self._store)


def _sockets_compatible(src: SocketType, dst: SocketType) -> bool:
    if src == dst or src == SocketType.ANY or dst == SocketType.ANY:
        return True
    # Convenience: a single PART can feed into a PARTS multi-socket
    if src == SocketType.PART and dst == SocketType.PARTS:
        return True
    return False


def _summarize_value(val: Any) -> dict[str, Any]:
    if val is None:
        return {"kind": "none"}
    if hasattr(val, "num_vertices") and hasattr(val, "num_faces"):
        return {"kind": "EditableMesh", "verts": int(val.num_vertices), "faces": int(val.num_faces)}
    if hasattr(val, "parts") and hasattr(val, "name"):
        return {
            "kind": "Scene",
            "name": str(val.name),
            "parts": len(val.parts),
            "instances": len(getattr(val, "instances", [])),
        }
    if hasattr(val, "prototype_mesh") and hasattr(val, "transforms"):
        return {"kind": "InstanceCollection", "name": str(val.name), "count": int(val.count)}
    if hasattr(val, "positions") and hasattr(val, "count") and not hasattr(val, "faces"):
        return {"kind": "PointCloud", "count": int(val.count)}
    if hasattr(val, "height") and hasattr(val, "size_x_m"):
        return {"kind": "HeightField", "shape": list(val.height.shape)}
    if isinstance(val, list):
        return {"kind": "list", "len": len(val)}
    if isinstance(val, (int, float, str, bool)):
        return {"kind": type(val).__name__, "value": val}
    return {"kind": type(val).__name__}


def _hash_node_call(
    node_type: str,
    params: dict[str, Any],
    input_hashes: dict[str, Any],
    seed: int,
    node_id: str,
) -> str:
    payload = {
        "node_type": node_type,
        "params": canonical_float(params),
        "inputs": input_hashes,
        "seed": int(seed),
        "node_id": node_id,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return xxhash.xxh64_hexdigest(raw)


class Cooker:
    """Validates and lazily evaluates an AssetGraph DAG with caching and tracing."""

    def __init__(self, reg: EngineRegistry | None = None, cache: CookCache | None = None) -> None:
        self.registry = reg if reg is not None else default_registry
        self.cache = cache if cache is not None else CookCache()

    def validate_graph(self, graph: AssetGraph) -> tuple[str, dict[str, NodeSpec], dict[str, list[EdgeSpec]], list[str], list[str]]:
        """Validate node types, socket types, unique IDs, cycles, and find reachable order.

        Automatically expands any `graph.call` / `graph.repeat` meta-nodes before validation.
        Returns (output_node_id, node_map, incoming_edges_by_node, topo_order, pruned_node_ids).
        """
        graph = expand_graph(graph)
        node_map: dict[str, NodeSpec] = {}
        for n in graph.nodes:
            if n.id in node_map:
                raise CookError(f"Duplicate node id: {n.id!r}")
            if n.type not in self.registry.nodes:
                raise CookError(f"Unknown node type {n.type!r} on node {n.id!r}")
            node_map[n.id] = n

        if not node_map:
            raise CookError("AssetGraph contains no nodes")

        # Determine output node
        if graph.output_node is not None:
            if graph.output_node not in node_map:
                raise CookError(f"output_node {graph.output_node!r} not found in graph nodes")
            output_id = graph.output_node
        else:
            scene_outs = [n.id for n in graph.nodes if n.type == "scene.output"]
            if len(scene_outs) == 1:
                output_id = scene_outs[0]
            elif len(scene_outs) > 1:
                raise CookError(f"Multiple scene.output nodes {scene_outs}; specify graph.output_node")
            else:
                output_id = graph.nodes[-1].id

        incoming: dict[str, list[EdgeSpec]] = {nid: [] for nid in node_map}
        single_seen: set[tuple[str, str]] = set()

        for e in graph.edges:
            if e.from_node not in node_map:
                raise CookError(f"Edge references missing source node {e.from_node!r}")
            if e.to_node not in node_map:
                raise CookError(f"Edge references missing target node {e.to_node!r}")
            src_def = self.registry.get_node(node_map[e.from_node].type)
            dst_def = self.registry.get_node(node_map[e.to_node].type)
            src_map = src_def.output_map()
            dst_map = dst_def.input_map()
            if e.from_socket not in src_map:
                raise CookError(
                    f"Node {e.from_node!r} ({src_def.type_name}) has no output socket {e.from_socket!r}"
                )
            if e.to_socket not in dst_map:
                raise CookError(
                    f"Node {e.to_node!r} ({dst_def.type_name}) has no input socket {e.to_socket!r}"
                )
            s_type = src_map[e.from_socket].socket_type
            d_def = dst_map[e.to_socket]
            if not _sockets_compatible(s_type, d_def.socket_type):
                raise CookError(
                    f"Socket type mismatch on edge {e.from_ref} -> {e.to_ref}: "
                    f"{s_type.value} cannot connect to {d_def.socket_type.value}"
                )
            if not d_def.multi:
                key = (e.to_node, e.to_socket)
                if key in single_seen:
                    raise CookError(
                        f"Multiple edges connected to single-input socket {e.to_node}:{e.to_socket}"
                    )
                single_seen.add(key)
            incoming[e.to_node].append(e)

        # Check required input sockets on ALL nodes? Wait: only check reachable nodes after pruning!
        # First detect cycles globally OR via DFS backward from output node (pruning dead branches).
        # Let's check cycles globally so broken graphs are flagged even in unlinked sections,
        # while still pruning reachable vs dead nodes for cooking.
        visit_global: dict[str, int] = {}

        def check_cycle_global(nid: str) -> None:
            state = visit_global.get(nid, 0)
            if state == 1:
                raise CookError(f"Cycle detected involving node {nid!r}")
            if state == 2:
                return
            visit_global[nid] = 1
            for e in incoming[nid]:
                check_cycle_global(e.from_node)
            visit_global[nid] = 2

        for nid in node_map:
            check_cycle_global(nid)

        # Pull-based DFS from output_id gives exact reachable topological order
        reachable: set[str] = set()
        topo_order: list[str] = []

        def dfs_pull(nid: str) -> None:
            if nid in reachable:
                return
            reachable.add(nid)
            # Sort edges deterministically for reproducible order
            for e in incoming[nid]:
                dfs_pull(e.from_node)
            topo_order.append(nid)

        dfs_pull(output_id)

        # Verify required sockets on reachable nodes
        for nid in topo_order:
            n_def = self.registry.get_node(node_map[nid].type)
            connected = {e.to_socket for e in incoming[nid]}
            for sock in n_def.inputs:
                if sock.required and sock.name not in connected:
                    raise CookError(
                        f"Missing required input {sock.name!r} on node {nid!r} ({n_def.type_name})"
                    )

        pruned = sorted(nid for nid in node_map if nid not in reachable)
        return output_id, node_map, incoming, topo_order, pruned

    def cook(self, graph: AssetGraph) -> CookResult:
        t_start = time.perf_counter()
        graph = expand_graph(graph)
        output_id, node_map, incoming, topo_order, pruned = self.validate_graph(graph)

        computed_values: dict[str, dict[str, Any]] = {}
        computed_hashes: dict[str, str] = {}
        trace: list[CookTraceEntry] = []
        hits = 0
        misses = 0

        for nid in topo_order:
            nspec = node_map[nid]
            ndef = self.registry.get_node(nspec.type)
            in_map = ndef.input_map()

            resolved_inputs: dict[str, Any] = {}
            in_hashes: dict[str, Any] = {}
            for sock in ndef.inputs:
                edges_for_sock = [e for e in incoming[nid] if e.to_socket == sock.name]
                if sock.multi:
                    vals = []
                    hs = []
                    for e in edges_for_sock:
                        val = computed_values[e.from_node][e.from_socket]
                        if isinstance(val, list) and sock.socket_type == SocketType.PARTS:
                            vals.extend(val)
                        else:
                            vals.append(val)
                        hs.append(f"{computed_hashes[e.from_node]}:{e.from_socket}")
                    resolved_inputs[sock.name] = vals
                    in_hashes[sock.name] = hs
                elif edges_for_sock:
                    e = edges_for_sock[0]
                    resolved_inputs[sock.name] = computed_values[e.from_node][e.from_socket]
                    in_hashes[sock.name] = f"{computed_hashes[e.from_node]}:{e.from_socket}"
                else:
                    resolved_inputs[sock.name] = None
                    in_hashes[sock.name] = None

            node_hash = _hash_node_call(nspec.type, nspec.params, in_hashes, graph.seed, nid)
            cached = self.cache.get(node_hash)
            t0 = time.perf_counter()
            if cached is not None:
                outputs = cached
                cache_hit = True
                hits += 1
            else:
                node_rng = PCG32.from_key(graph.seed, "node", nid)
                try:
                    raw_out = ndef.fn(
                        inputs=resolved_inputs,
                        params=nspec.params,
                        rng=node_rng,
                        graph=graph,
                        node_id=nid,
                    )
                except CookError:
                    raise
                except Exception as exc:
                    raise CookError(
                        f"Node {nid!r} ({nspec.type}) failed: {type(exc).__name__}: {exc}"
                    ) from exc

                if not isinstance(raw_out, dict):
                    raise CookError(f"Node {nid!r} ({nspec.type}) must return dict of outputs")
                outputs = raw_out
                self.cache.put(node_hash, outputs)
                cache_hit = False
                misses += 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            computed_values[nid] = outputs
            computed_hashes[nid] = node_hash

            primary_summary = {}
            for k, v in outputs.items():
                primary_summary[k] = _summarize_value(v)

            trace.append(
                CookTraceEntry(
                    node_id=nid,
                    node_type=nspec.type,
                    content_hash=node_hash,
                    cache_hit=cache_hit,
                    elapsed_ms=elapsed_ms,
                    input_hashes=in_hashes,
                    summary=primary_summary,
                )
            )

        out_def = self.registry.get_node(node_map[output_id].type)
        out_dict = computed_values[output_id]
        if out_def.outputs:
            primary_key = out_def.outputs[0].name
            primary_output = out_dict.get(primary_key)
        else:
            primary_output = out_dict

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return CookResult(
            output_node=output_id,
            output=primary_output,
            node_outputs=computed_values,
            trace=trace,
            pruned_nodes=pruned,
            total_ms=total_ms,
            cache_hits=hits,
            cache_misses=misses,
        )
