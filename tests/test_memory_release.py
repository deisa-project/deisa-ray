# TODO fix this with incoming PR on memory handling!
import gc
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import dask
import numpy as np
import pytest
import ray
from ray.cluster_utils import Cluster

from deisa.ray._scheduler import deisa_ray_get
from deisa.ray.head_node import HeadNodeActor
from deisa.ray.scheduling_actor import SchedulingActor
from deisa.ray.types import DeisaArray
from deisa.ray.utils import get_head_actor_options
from tests.utils import pick_free_port, wait_for_head_node

NB_ITERATIONS = 240  # Should be enough to saturate the memory in case the chunks are not released
OBJECT_STORE_MEMORY = 80 * 1024 * 1024
SPILL_MONITOR_INTERVAL_S = 0.01

# Enough large results to exceed OBJECT_STORE_MEMORY several times over.
NB_SCHEDULED_GRAPHS = 8
RESULT_BYTES = 16 * 1024 * 1024


def _spilled_bytes(spilling_path: Path) -> int:
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(spilling_path):
        for filename in filenames:
            filepath = Path(dirpath) / filename
            try:
                if filepath.is_file():
                    total_size += filepath.stat().st_size
            except FileNotFoundError:
                pass

    return total_size


class SpillMonitor:
    def __init__(self, spilling_path: str) -> None:
        self.spilling_path = Path(spilling_path)
        self.max_spilled_bytes = 0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._poll_spilling_path)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop_event.set()
        self._thread.join()
        self.max_spilled_bytes = max(self.max_spilled_bytes, _spilled_bytes(self.spilling_path))

    def _poll_spilling_path(self) -> None:
        while not self._stop_event.is_set():
            self.max_spilled_bytes = max(self.max_spilled_bytes, _spilled_bytes(self.spilling_path))
            time.sleep(SPILL_MONITOR_INTERVAL_S)


@ray.remote(max_retries=0)
def head_script(enable_distributed_scheduling) -> None:
    """The head node checks that the values are correct"""
    from deisa.ray.window_handler import Deisa

    os.environ["DEISA_DISTRIBUTED_SCHEDULING"] = "1" if enable_distributed_scheduling else "0"

    d = Deisa()

    @d.register("array")
    def simulation_callback(array: list[DeisaArray]):
        pass

    d.execute_callbacks()


@ray.remote(num_cpus=0, max_retries=0)
def bridge_script(*, rank: int, port: int) -> None:
    from deisa.ray.bridge import Bridge
    from tests.comm_utils import NoOpComm

    arrays_md = {
        "array": {
            "global_shape": (1024, 1024),
            "chunk_shape": (1024, 1024),
            "chunk_position": (0, 0),
        }
    }

    bridge = Bridge(arrays_metadata=arrays_md, comm=NoOpComm())

    array = (rank + 1) * np.ones((1024, 1024), dtype=np.int32)
    for timestep in range(NB_ITERATIONS):
        bridge.send(array_name="array", chunk=timestep * array, timestep=timestep)

    bridge.close(timestep=NB_ITERATIONS)


@pytest.fixture
def ray_spilling_cluster(monkeypatch, tmp_path):
    spilling_path = tmp_path / "ray_spilling"
    ray_tmp_path = tempfile.mkdtemp(prefix="deisa_ray_")
    cluster = None
    try:
        cluster = Cluster(
            initialize_head=True,
            connect=False,
            head_node_args={
                "num_cpus": 1,
                "object_store_memory": OBJECT_STORE_MEMORY,
                "object_spilling_directory": str(spilling_path),
                "temp_dir": ray_tmp_path,
                "gcs_server_port": pick_free_port(),
                "dashboard_port": pick_free_port(),
            },
        )

        monkeypatch.setenv("DEISA_RAY_ADDRESS", cluster.address)
        monkeypatch.setenv("RAY_ADDRESS", cluster.address)

        ray.init(
            address=cluster.address,
            include_dashboard=False,
            log_to_driver=True,
            ignore_reinit_error=True,
            runtime_env={
                "env_vars": {
                    "DEISA_RAY_ADDRESS": cluster.address,
                    "RAY_ADDRESS": cluster.address,
                }
            },
        )

        yield str(spilling_path)
    finally:
        ray.shutdown()
        if cluster is not None:
            cluster.shutdown()
        shutil.rmtree(ray_tmp_path, ignore_errors=True)


@pytest.mark.parametrize("enable_distributed_scheduling", [True, False])
def test_memory_release(enable_distributed_scheduling, ray_spilling_cluster: str) -> None:
    """
    Perform a long simulation with a small object store spilling to disk. If the
    memory is not released correctly, the test will detect spilled objects on disk and
    fail.
    """
    with SpillMonitor(ray_spilling_cluster) as spill_monitor:
        head_ref = head_script.remote(enable_distributed_scheduling)
        wait_for_head_node()
        port = pick_free_port()

        worker = bridge_script.remote(
            rank=0,
            port=port,
        )

        ray.get([head_ref, worker])

    assert spill_monitor.max_spilled_bytes == 0


def test_distributed_scheduling_releases_scheduled_graph_refs(ray_spilling_cluster: str) -> None:
    """
    The custom distributed scheduler must not pin every graph it schedules.

    ``SchedulingActor.schedule_graph`` stores the refs returned by
    ``ray_dask_get(..., ray_persist=True)`` in ``self.graph_infos[graph_id].refs``
    so cross-actor ``get_value`` calls can resolve. Once the scheduler has
    resolved the requested results, those refs must be dropped; otherwise every
    task result stays alive in Ray's object store for the lifetime of the
    detached actor, and repeated analytics computes spill or OOM.

    This test runs real graphs through ``deisa_ray_get`` (the scheduler selected
    by ``DEISA_DISTRIBUTED_SCHEDULING=1``), drops all driver-side references,
    and checks that the small object store never had to spill.
    """
    head = HeadNodeActor.options(**get_head_actor_options()).remote()
    ray.get(head.ready.remote())

    scheduling_actor = SchedulingActor.options(
        name="memory-release-scheduling-actor",
        namespace="deisa_ray",
        num_cpus=0,
        max_concurrency=1_000_000_000,
    ).remote("memory-release-scheduling-actor")
    ray.get(scheduling_actor.ready.remote())

    nb_elements = RESULT_BYTES // np.dtype(np.float64).itemsize

    with SpillMonitor(ray_spilling_cluster) as spill_monitor:
        for _ in range(NB_SCHEDULED_GRAPHS):
            # Keep a large intermediate result alive in the scheduling actor's
            # graph while computing a small final value.
            big = dask.delayed(np.ones, pure=False)(nb_elements, dtype=np.float64)
            result = dask.compute(big.sum(), scheduler=deisa_ray_get)[0]
            assert result == nb_elements

            # Drop everything the driver holds. Without clear_graph, only the
            # scheduling actor's GraphInfo still keeps the intermediate alive.
            del big, result
            gc.collect()

        time.sleep(SPILL_MONITOR_INTERVAL_S)

    assert spill_monitor.max_spilled_bytes == 0, (
        f"Ray spilled {spill_monitor.max_spilled_bytes} bytes while scheduling "
        f"{NB_SCHEDULED_GRAPHS} independent {RESULT_BYTES}-byte results. "
        "SchedulingActor.graph_infos is retaining refs to completed graphs."
    )
