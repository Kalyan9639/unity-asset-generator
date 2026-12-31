"""Unit tests for core engine: PCG32 named streams, lazy Fields, DAG validation, pruning, caching."""

from __future__ import annotations

import numpy as np
import pytest

from assetforge.core.cooker import CookCache, Cooker, CookError
from assetforge.core.fields import (
    AttributeField,
    CompareField,
    FieldContext,
    MapRangeField,
    MathField,
    Noise3DField,
    PositionField,
    field_from_spec,
)
from assetforge.core.graph import AssetGraph, EdgeSpec, NodeSpec
from assetforge.core.rng import PCG32
from assetforge.pipeline import bootstrap_engine

bootstrap_engine()


def test_pcg32_determinism_and_substream_isolation() -> None:
    a = PCG32.from_key(42, "crate")
    b = PCG32.from_key(42, "crate")
    assert [a.next_u32() for _ in range(16)] == [b.next_u32() for _ in range(16)]

    # Calling a sibling fork must never perturb another fork
    p1 = PCG32.from_key(42, "planks")
    seq_clean = [p1.uniform(0.0, 10.0) for _ in range(8)]

    root = PCG32(42)
    bolts = root.fork("bolts")
    _ = [bolts.next_u32() for _ in range(500)]
    p2 = root.fork("planks")
    seq_after_bolts = [p2.uniform(0.0, 10.0) for _ in range(8)]
    assert seq_clean == seq_after_bolts

    # Different keys produce different sequences
    c = PCG32.from_key(42, "lid")
    assert [c.next_u32() for _ in range(4)] != [PCG32.from_key(42, "planks").next_u32() for _ in range(4)]


def test_lazy_fields_evaluation() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [0.5, 1.0, -0.2], [1.0, 2.0, 0.3]], dtype=np.float32)
    ctx = FieldContext(positions=pts, attributes={"wear": np.array([0.1, 0.5, 0.9], dtype=np.float32)}, seed=7)

    f = field_from_spec(
        {
            "type": "math",
            "op": "add",
            "a": {"type": "map_range", "source": {"type": "position", "axis": "y"}, "from_min": 0.0, "from_max": 2.0, "to_min": 0.0, "to_max": 1.0},
            "b": {"type": "attribute", "name": "wear"},
        }
    )
    vals = f.evaluate(ctx)
    assert np.allclose(vals, [0.1, 1.0, 1.9], atol=1e-5)

    cmp_v = CompareField(PositionField("y"), "ge", 1.0).evaluate(ctx)
    assert cmp_v.tolist() == [0.0, 1.0, 1.0]

    n1 = Noise3DField(scale=3.0, octaves=3).evaluate(ctx)
    n2 = Noise3DField(scale=3.0, octaves=3).evaluate(ctx)
    assert np.array_equal(n1, n2)
    assert n1.shape == (3,)


def test_dag_cycle_and_socket_type_rejection() -> None:
    cooker = Cooker()

    # Cycle detection
    cyc = AssetGraph(
        name="cyc",
        nodes=[
            NodeSpec(id="a", type="topo.bevel", params={"width": 0.01}),
            NodeSpec(id="b", type="topo.bevel", params={"width": 0.01}),
        ],
        edges=[
            EdgeSpec(**{"from": "a:mesh", "to": "b:mesh"}),
            EdgeSpec(**{"from": "b:mesh", "to": "a:mesh"}),
        ],
        output_node="b",
    )
    with pytest.raises(CookError, match="Cycle"):
        cooker.cook(cyc)

    # Socket type mismatch (MESH -> PARTS)
    bad_sock = AssetGraph(
        name="bad_sock",
        nodes=[
            NodeSpec(id="box", type="prim.box", params={"size": [1, 1, 1]}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[EdgeSpec(**{"from": "box:mesh", "to": "out:parts"})],
    )
    with pytest.raises(CookError, match="Socket type mismatch"):
        cooker.cook(bad_sock)


def test_dag_dead_branch_pruning_and_hash_cache_hits() -> None:
    cache = CookCache()
    cooker = Cooker(cache=cache)

    ag = AssetGraph(
        name="prune_test",
        nodes=[
            NodeSpec(id="live_box", type="prim.box", params={"size": [0.5, 0.5, 0.5]}),
            NodeSpec(id="dead_rock", type="implicit.rock", params={"size": 1.0, "resolution": 18}),
            NodeSpec(id="p", type="scene.part", params={"name": "b", "material": "aged_wood"}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "live_box:mesh", "to": "p:mesh"}),
            EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
        ],
    )
    r1 = cooker.cook(ag)
    assert "dead_rock" in r1.pruned_nodes
    assert r1.cache_hits == 0
    assert r1.cache_misses == 3

    # Second cook with identical graph hits cache on every node
    r2 = cooker.cook(ag)
    assert r2.cache_hits == 3
    assert r2.cache_misses == 0
