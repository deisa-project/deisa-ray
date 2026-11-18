"""The global head actor that assembles arrays and buffers feedback.

One head actor exists per cluster. Scheduling actors report their chunk
references to it; once every owner of an array timestep has reported, the head
actor builds the full Dask array and puts it on ``arrays_ready`` for the
analytics loop. It also stores the timestamped feedback values that bridges
read through :meth:`deisa.ray.bridge.Bridge.get`.
"""

import asyncio
from collections import deque
from collections.abc import Hashable
from typing import Any

import dask.array as da
import numpy as np

import ray
from deisa.ray import Timestep
from deisa.ray.types import DaskArrayData, RayActorHandle


@ray.remote
class HeadNodeActor:
    """
    Ray remote actor that coordinates array construction from simulation chunks.

    The head actor manages the construction of Dask arrays from chunks sent by
    scheduling actors. It coordinates multiple scheduling actors, tracks array
    state, and provides arrays to analytics when they are ready.

    Parameters
    ----------
    max_simulation_ahead : int, optional
        Maximum number of timesteps that may be created ahead of the analytics.
        Defaults to 1.

    Attributes
    ----------
    scheduling_actors : dict[str, RayActorHandle]
        Mapping from scheduling actor IDs (Ray node IDs) to their handles.
    new_array_created : dict[str, asyncio.Lock]
        One lock per array, guarding creation of the per-timestep entry in
        :attr:`~deisa.ray.types.DaskArrayData.chunk_refs`.
    max_simulation_ahead : int
        Configured lookahead stored for callers. It is currently not used to
        throttle array creation inside this actor.
    arrays_ready : asyncio.Queue[tuple[str, Timestep, da.Array]]
        Queue of ready arrays waiting to be consumed by analytics, in the
        order they were completed.
    registered_arrays : dict[str, DaskArrayData]
        Metadata holders for each registered array.
    analytics_ready_for_execution : asyncio.Event
        Event set once analytics are ready to consume arrays.
    feedback_queues : dict[Hashable, deque[tuple[Timestep, Any]]]
        Fixed-size per-key feedback queues read by the bridges.
    feedback_queue_size : int
        Maximum number of feedback entries retained per key.

    Notes
    -----
    This is a Ray remote actor that must be created using
    ``HeadNodeActor.options(**get_head_actor_options()).remote(...)``. The
    actor coordinates between simulation nodes (via scheduling actors) and
    analytics that consume the constructed arrays.
    """

    # TODO: Discuss if max_pending_arrays should be here or in register callback. In that case, what
    # should happen when the freqs are diff and max_pending_arrays are diff too? When does the sim
    # stop?''
    def __init__(self, max_simulation_ahead: int = 1, feedback_queue_size: int = 1024) -> None:
        """
        Initialize synchronization primitives and bookkeeping containers.

        Parameters
        ----------
        max_simulation_ahead : int, optional
            How many timesteps may be created ahead of the analytics.
            Defaults to 1.
        feedback_queue_size : int, optional
            Maximum number of timestamped feedback values retained per
            feedback key. Defaults to 1024.

        Raises
        ------
        ValueError
            If ``feedback_queue_size`` is less than or equal to zero.

        Notes
        -----
        No array is registered here. This initializer only creates the shared
        state that lives for the actor's lifetime: the scheduling-actor map,
        per-array locks, registered array metadata, the queue of completed
        arrays, the analytics-ready event, and the feedback queues.
        """
        # For each ID of a actor_handle, the corresponding scheduling actor
        self.scheduling_actors: dict[str, RayActorHandle] = {}

        # One lock per array. It serializes the creation of the per-timestep
        # placeholder in DaskArrayData.chunk_refs so concurrent scheduling
        # actors agree on who creates the timestep.
        self.new_array_created: dict[str, asyncio.Lock] = {}
        self.max_simulation_ahead = max_simulation_ahead

        if feedback_queue_size <= 0:
            raise ValueError(f"feedback_queue_size must be > 0, got {feedback_queue_size}")

        # All the newly created arrays
        self.arrays_ready: asyncio.Queue[tuple[str, Timestep, da.Array]] = asyncio.Queue()
        self.registered_arrays: dict[str, DaskArrayData] = {}
        self.analytics_ready_for_execution: asyncio.Event = asyncio.Event()
        self.feedback_queue_size = feedback_queue_size
        self.feedback_queues: dict[Hashable, deque[tuple[Timestep, Any]]] = {}

    def set_analytics_ready_for_execution(self):
        """
        Signal that analytics is ready to receive arrays.

        Notes
        -----
        Scheduling actors wait for this event before advertising array chunks,
        ensuring the analytics has started execution.
        """
        self.analytics_ready_for_execution.set()
        # self.analytics_ready_for_execution.clear()

    async def wait_until_analytics_ready(self):
        """
        Await the analytics-ready event.

        Returns
        -------
        None
            Unblocks once ``set_analytics_ready_for_execution`` has been called.
        """
        await self.analytics_ready_for_execution.wait()

    def list_scheduling_actors(self) -> dict[str, RayActorHandle]:
        """
        Return the list of scheduling actors.

        Returns
        -------
        dict[str, RayActorHandle]
            Mapping from actor IDs to actor handles for all registered scheduling actors.
        """
        return self.scheduling_actors

    async def register_scheduling_actor(self, actor_id: str, actor_handle: RayActorHandle):
        """
        Register a scheduling actor that has been created.

        Parameters
        ----------
        actor_id : str
            Unique identifier for the scheduling actor.
        actor_handle : RayActorHandle
            Ray actor handle for the scheduling actor.

        Notes
        -----
        If an actor with the same ID is already registered, this method
        does nothing. Scheduling actors register themselves when they are
        created by Bridge instances.
        """
        if actor_id not in self.scheduling_actors:
            self.scheduling_actors[actor_id] = actor_handle

    def register_partial_array(
        self,
        actor_id_who_owns: int,
        array_name: str,
        nb_chunks_per_dim: tuple[int, ...],
        chunks_meta: list[tuple[int, tuple[int, ...], tuple[int, ...]]],  # [(chunk position, chunk size), ...]
    ):
        """
        Register chunk ownership for a single array on behalf of one actor.

        Parameters
        ----------
        actor_id_who_owns : ActorID
            Scheduling actor identifier (a Ray node ID string) that owns the
            provided chunks.
        array_name : str
            Name of the array being registered.
        nb_chunks_per_dim : tuple[int, ...]
            Global chunk grid shape (number of chunks per dimension).
        chunks_meta : list[tuple[int, tuple[int, ...], tuple[int, ...]]]
            Iterable of ``(bridge_id, chunk_position, chunk_size)`` tuples
            describing each owned chunk.

        Notes
        -----
        Called once per scheduling actor per array to let the head actor know
        who owns each chunk. The metadata is forwarded to
        :class:`~deisa.ray.types.DaskArrayData` and later used to build the
        Dask arrays when chunk payloads arrive.
        """

        if array_name not in self.registered_arrays:
            self.registered_arrays[array_name] = DaskArrayData(array_name)
            self.new_array_created[array_name] = asyncio.Lock()

        array = self.registered_arrays[array_name]
        # TODO: verify that every node actor eventually calls this for the
        # array. TODO: verify that the simulation and analytics agree on the
        # array names; otherwise an array can be created with no consumer.

        for bridge_id, position, size in chunks_meta:
            array.update_meta(nb_chunks_per_dim, position, size, actor_id_who_owns, bridge_id)

    def exchange_config(self, config: dict) -> None:
        """
        Store runtime configuration flags for the head actor.

        Parameters
        ----------
        config : dict
            Configuration dictionary expected to contain the key
            ``experimental_distributed_scheduling_enabled``. Additional keys
            are stored unchanged for downstream consumers.

        Notes
        -----
        This method is invoked by the window handler during setup to keep
        the head actor aware of cluster-wide feature flags.
        """
        self.config = config
        self._experimental_distributed_scheduling_enabled = config["experimental_distributed_scheduling_enabled"]

    def set_feedback(self, key: Hashable, timestep: Timestep, value: Any) -> None:
        """
        Store a timestamped feedback value for simulation bridges.

        Parameters
        ----------
        key : Hashable
            Identifier for the feedback stream.
        timestep : Timestep
            Timestep associated with ``value``. Timesteps for the same key
            must be strictly increasing.
        value : Any
            Feedback payload to store.

        Raises
        ------
        TypeError
            If ``timestep`` cannot be compared with previous timesteps for
            the same key.
        ValueError
            If ``timestep`` duplicates or is older than the newest stored
            timestep for ``key``.

        Notes
        -----
        Values are kept in a fixed-size per-key queue. Timesteps for each key
        must be strictly increasing; duplicate or older timesteps are rejected
        so the newest queue element remains the upper bound for future writes.
        """
        queue = self.feedback_queues.setdefault(key, deque(maxlen=self.feedback_queue_size))
        if queue:
            newest_timestep = queue[-1][0]
            if timestep == newest_timestep:
                raise ValueError(
                    f"feedback timestep {timestep!r} for key {key!r} has already been set; "
                    "feedback timesteps must be strictly increasing"
                )
            try:
                is_older = timestep < newest_timestep
            except TypeError as exc:
                raise TypeError(
                    "feedback timesteps for a key must be mutually comparable to enforce strictly increasing order"
                ) from exc
            if is_older:
                raise ValueError(
                    f"feedback timestep {timestep!r} for key {key!r} is older than newest "
                    f"timestep {newest_timestep!r}; feedback timesteps must be strictly increasing"
                )
        queue.append((timestep, value))

    def get_feedback(self, key: Hashable, timestep: Timestep | None = None) -> tuple[bool, Any]:
        """
        Look up feedback for a key.

        Parameters
        ----------
        key : Hashable
            Feedback key to retrieve.
        timestep : Timestep | None, optional
            When provided, retrieve only the value for this timestep. When
            omitted, return the whole fixed-size queue for ``key`` as a list
            of ``(timestep, value)`` pairs. User is expected to react accordingly
            to the presence or absence of the requested timestep in the queue.

        Returns
        -------
        tuple[bool, Any]
            ``(True, value)`` when the requested feedback exists, otherwise
            ``(False, None)``. The explicit flag lets ``None`` be used as a
            legitimate feedback value. When ``timestep`` is omitted, ``value``
            is the full queue converted to a list.

        Warning
        -------
        Feedback timing is asynchronous and not reproducible run to run. The
        queue may be populated at slightly different times, and bridges may
        read it at slightly different times. Callers must treat feedback as an
        opportunistic signal and must not rely on the exact timestep at which
        an analytics event becomes visible for simulation correctness.
        """
        queue = self.feedback_queues.get(key)
        if queue is None:
            return False, None

        if timestep is None:
            return True, list(queue)

        for stored_timestep, value in reversed(queue):
            if stored_timestep == timestep:
                return True, value
        return False, None

    async def chunks_ready(
        self,
        array_name: str,
        timestep: Timestep,
        pos_to_ref: dict[tuple, ray.ObjectRef],
        actor_id: str,
        dtype: np.dtype,
    ) -> None:
        """
        Receive chunk references for a timestep and enqueue the full array when complete.

        Scheduling actors call this once they have prepared their owned
        chunks for ``timestep``. The head actor waits until the timestep is
        registered, records the chunk references, and when all owners have
        reported marks the array as ready for analytics consumption.

        Parameters
        ----------
        array_name : str
            The name of the array these chunks belong to.
        timestep : Timestep
            The timestep these chunks belong to.
        pos_to_ref : dict[tuple, ray.ObjectRef]
            Mapping from chunk position to Ray ObjectRef (double refs) for
            the chunk payloads owned by the calling actor.
        actor_id : str
            Identifier of the scheduling actor reporting ready chunks.
        dtype : numpy.dtype
            NumPy dtype shared by the chunks for this array timestep.

        Notes
        -----
        The first actor to report a timestep installs a placeholder future
        under the array's creation lock and then replaces it with a list; any
        actor that finds the placeholder waits for that future before
        appending its references. When
        :class:`~deisa.ray.types.DaskArrayData` reports the timestep as
        complete, the assembled Dask array (or distributed-scheduling graph)
        is put into ``arrays_ready``. No back-pressure is applied here;
        ``max_simulation_ahead`` is stored but not enforced, so producers are
        not slowed down by a slow analytics consumer.
        """
        array = self.registered_arrays[array_name]
        array.update_dtype(timestep, dtype)
        lock = self.new_array_created[array_name]
        creator = False
        future = None

        async with lock:
            entry = array.chunk_refs.get(timestep)
            if entry is None:
                # Timestep not yet created, become creator here
                future = asyncio.get_event_loop().create_future()
                array.chunk_refs[timestep] = future  # placeholder reservation
                creator = True
            elif isinstance(entry, asyncio.Future):
                # not creator we will wait on the future
                future = entry

        if creator:
            async with lock:
                array.chunk_refs[timestep] = []
                future.set_result(True)
        elif future is not None:  # we wait the creation of the timestep here
            await future

        # NOTE : If future is None -> necesseraly means that the timestep is created and ready
        # `future` is determined by `entry` which can be :
        #   -> None => we are the creator and create the future and timestep
        #   -> future => enter in ` await future`
        #   -> [] => timestep created, can add chunk_refs
        # Collect chunk refs and store them in Ray

        chunks = list(pos_to_ref.values())
        ref_to_list_of_chunks = ray.put(chunks)

        # ``ref_to_list_of_chunks`` resolves to a list of chunk references
        # owned by the reporting actor. Keep the outer reference and pass the
        # position->ref mapping to DaskArrayData.
        is_ready = array.add_chunk_ref(ref_to_list_of_chunks, timestep, pos_to_ref)

        if is_ready:
            self.arrays_ready.put_nowait(
                (
                    array_name,
                    timestep,
                    array.get_full_array(
                        timestep, distributing_scheduling_enabled=self._experimental_distributed_scheduling_enabled
                    ),
                )
            )
            # TODO for now, only used when doing distributed scheduling, but in theory could be
            # used with centralized scheduling too
            if self._experimental_distributed_scheduling_enabled:
                array.fully_defined.set()

    def ready(self):
        """
        Check if the head actor is ready.

        Returns
        -------
        bool
            Always returns True. This method serves as a readiness check
            for the actor.

        Notes
        -----
        This method can be called to verify that the actor has been
        successfully initialized and is ready to receive requests.
        """
        return True

    # TODO there is a single queue for all arrays.
    async def get_next_array(self) -> tuple[str, Timestep, da.Array]:
        """
        Get and return the next ready array from the queue.

        Returns
        -------
        tuple[str, Timestep, da.Array]
            A tuple containing:
            - array_name: The name of the array
            - timestep: The timestep index
            - array: The full Dask array for this timestep

        Notes
        -----
        This method blocks until an array is available in the ``arrays_ready``
        queue and removes it from the queue. It is called by the analytics
        loop to pull work in completion order.
        """
        array = await self.arrays_ready.get()
        return array
