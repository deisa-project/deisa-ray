"""Integration tests for concurrent analytics callback execution.

The Dask backend runs callbacks asynchronously: a slow callback does not stop
the client from receiving later timesteps. These tests check that the Ray
backend has the same property by making one callback block until a *second*
callback has observed a later timestep. Under sequential execution the first
callback would block forever (until its guard timeout) because the second one
could never run.
"""

import os
import asyncio
import threading

import numpy as np
import pytest
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from deisa.ray.window_handler import _run_coroutine_blocking
from tests.utils import pick_free_port, wait_for_head_node

NB_ITERATIONS = 5
SLOW_CALLBACK_TIMEOUT_S = 10


def test_run_coroutine_blocking_without_running_loop() -> None:
    """The normal sync path runs the coroutine in the caller thread."""
    result: list[str] = []

    async def coro() -> None:
        await asyncio.sleep(0.01)
        result.append("done")

    _run_coroutine_blocking(coro())
    assert result == ["done"]


def test_run_coroutine_blocking_with_running_loop() -> None:
    """A caller already inside an event loop must not be deadlocked."""
    result: list[str] = []

    async def inner() -> None:
        await asyncio.sleep(0.01)
        result.append("inner")

    async def outer() -> None:
        _run_coroutine_blocking(inner())
        result.append("after")

    asyncio.run(outer())
    assert result == ["inner", "after"]


def test_run_coroutine_blocking_reraises_with_running_loop() -> None:
    """Errors from the helper-loop thread are re-raised in the caller."""

    async def inner() -> None:
        raise ValueError("boom")

    async def outer() -> None:
        _run_coroutine_blocking(inner())

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(outer())


@ray.remote(max_retries=0)
def head_script(enable_distributed_scheduling: bool) -> tuple[bool, bool]:
    """Run analytics and prove that two callbacks can overlap."""
    from deisa.ray.types import DeisaArray, Window
    from deisa.ray.window_handler import Deisa

    os.environ["DEISA_DISTRIBUTED_SCHEDULING"] = "1" if enable_distributed_scheduling else "0"

    d = Deisa()
    slow_started = threading.Event()
    fast_saw_later_timestep = threading.Event()
    release_slow = threading.Event()

    @d.register(Window("array"))
    def slow_callback(array: list[DeisaArray]) -> None:
        if array[-1].t == 0:
            slow_started.set()
            # Only the second callback, running for a later timestep, can
            # release this one. Sequential execution never gets there.
            assert release_slow.wait(timeout=SLOW_CALLBACK_TIMEOUT_S), (
                "slow callback was not released: callbacks are executing sequentially"
            )

    @d.register(Window("array"))
    def releasing_callback(array: list[DeisaArray]) -> None:
        if array[-1].t >= 1:
            fast_saw_later_timestep.set()
            release_slow.set()

    d.execute_callbacks()
    return slow_started.is_set(), fast_saw_later_timestep.is_set()


@ray.remote(num_cpus=0, max_retries=0)
def bridge_script(*, rank: int, port: int) -> None:
    from deisa.ray.bridge import Bridge
    from tests.comm_utils import init_gloo_comm

    arrays_md = {
        "array": {
            "global_shape": (1, 2),
            "chunk_shape": (1, 1),
            "chunk_position": (0, rank),
        }
    }

    comm = init_gloo_comm(
        2,
        rank,
        "127.0.0.1",
        port,
    )
    bridge = Bridge(arrays_metadata=arrays_md, comm=comm, _node_id=f"node_{rank}")

    array = (rank + 1) * np.ones((1, 1), dtype=np.int32)
    for timestep in range(NB_ITERATIONS):
        bridge.send(array_name="array", chunk=timestep * array, timestep=timestep)

    bridge.close(timestep=NB_ITERATIONS)


@pytest.mark.parametrize("enable_distributed_scheduling", [False, True])
def test_callbacks_run_concurrently(enable_distributed_scheduling: bool, ray_multinode_cluster) -> None:
    cluster = ray_multinode_cluster["cluster"]
    head_node_id = None
    worker_node_ids = []
    for node in cluster.list_all_nodes():
        if node.is_head():
            head_node_id = node.node_id
        else:
            worker_node_ids.append(node.node_id)

    head_ref = head_script.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=head_node_id,
            soft=False,
        ),
    ).remote(enable_distributed_scheduling)
    wait_for_head_node()
    port = pick_free_port()

    worker_refs = [
        bridge_script.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=worker_node_ids[rank],
                soft=False,
            ),
        ).remote(rank=rank, port=port)
        for rank in range(2)
    ]

    results = ray.get([head_ref] + worker_refs)
    slow_started, fast_saw_later = results[0]
    assert slow_started
    assert fast_saw_later
