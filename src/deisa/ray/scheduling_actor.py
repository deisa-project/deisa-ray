"""Per-node actors that collect chunks and (optionally) schedule Dask graphs.

Each Ray node that runs simulation bridges hosts one detached
:class:`SchedulingActor`. The actor receives chunk metadata and chunk payload
references from the bridges on its node, reports the node's chunks to the
global head actor, and -- when distributed scheduling is enabled -- executes
Dask graph partitions assigned to it by :mod:`deisa.ray._scheduler`.
"""

import asyncio
import pickle
from collections.abc import Hashable
from typing import Any

import ray
from deisa.ray._async_dict import AsyncDict
from deisa.ray.errors import ContractError
from deisa.ray.types import (
    ActorID,
    ArrayPerTimestep,
    GraphInfo,
    GraphKey,
    GraphValue,
    PartialArray,
    RayActorHandle,
    ScheduledByOtherActor,
)
from deisa.ray.utils import get_ready_actor_with_retry
from ray.util.dask import ray_dask_get


class NodeActorBase:
    """
    Actor responsible for gathering chunks and exchanging data with analytics.

    Each node actor is associated with a specific node and is responsible for:

    - Collecting chunks of arrays sent by simulation nodes (via
      :class:`~deisa.ray.bridge.Bridge`)
    - Registering its owned chunks with the global head actor
    - Waiting for analytics readiness before registration

    Feedback is not stored here: it lives on the head actor. The
    :class:`SchedulingActor` subclass adds graph-scheduling behaviour on top
    of this base functionality.

    Parameters
    ----------
    actor_id : ActorID
        Unique identifier for this node actor. In current use this is the Ray
        node ID string, which keeps the actor (and its name) unique per node.
    arrays_metadata : dict[str, dict], optional
        Reserved for future use; it is accepted but currently ignored.

    Attributes
    ----------
    actor_id : ActorID
        The unique identifier for this node actor.
    actor_handle : RayActorHandle
        Handle to this actor instance, obtained from the Ray runtime.
    head : RayActorHandle
        Handle to the head node (:class:`~deisa.ray.head_node.HeadNodeActor`).
    partial_arrays : AsyncDict[str, PartialArray]
        Per-array containers that capture metadata and chunk references owned
        by this node actor.
    should_persist : dict[Hashable, bool]
        Reserved flag map; it is initialized but not currently used.
    is_finalized : bool
        Whether :meth:`finalize_registration` has already run.
    finalization_lock : asyncio.Lock
        Serializes concurrent finalization calls from bridges on this node.
    local_nb_chunks : dict[str, int]
        Number of chunks of each array owned by this physical node.
    nb_chunks_per_dim : dict[str, tuple[int, ...]]
        Global chunk-grid shape derived from the metadata of each array.
    """

    async def __init__(self, actor_id: int, arrays_metadata: dict[str, dict] = {}) -> None:
        """
        Initialize the base node actor, register with the head, and prime state.

        Parameters
        ----------
        actor_id : ActorID
            Unique identifier for this node actor. Current callers pass the
            Ray node ID string.
        arrays_metadata : dict, optional
            Reserved for future use; currently unused. Default is ``{}``.

        Notes
        -----
        Registers the actor with the head node immediately so it can start
        receiving metadata and chunk notifications.
        """
        self.actor_id = actor_id
        self.actor_handle = ray.get_runtime_context().current_actor

        self.head = await get_ready_actor_with_retry(name="simulation_head", namespace="deisa_ray")
        # Registering with the head is only needed by the distributed
        # scheduler (which asks the head for the actor map), but doing it
        # unconditionally keeps actor discovery uniform and idempotent.
        await self.head.register_scheduling_actor.remote(actor_id, self.actor_handle)

        # Per-array metadata and per-timestep chunk references are currently
        # kept together in PartialArray; splitting them is a possible refactor.
        self.partial_arrays: AsyncDict[str, PartialArray] = AsyncDict()

        self.should_persist: dict[Hashable, bool] = {}
        self.is_finalized = False
        self.finalization_lock = asyncio.Lock()
        # the number of chunks per array that a physical node (and therefore this actor) owns.
        self.local_nb_chunks: dict[str, int] = {}
        self.nb_chunks_per_dim: dict[str, tuple[int, ...]] = {}

    def _create_or_retrieve_partial_array(self, array_name: str) -> PartialArray:
        """
        Return the partial-array container for ``array_name``, creating it if missing.

        Parameters
        ----------
        array_name : str
            Name of the array being assembled on this node.

        Returns
        -------
        PartialArray
            Container tracking metadata and per-timestep chunks.
        """
        if array_name not in self.partial_arrays:
            self.partial_arrays[array_name] = PartialArray()
            self.local_nb_chunks[array_name] = 0
        return self.partial_arrays[array_name]

    def register_chunk_meta(
        self,
        bridge_id: int,
        array_name: str,
        chunk_shape,
        global_shape,
        chunk_position,
    ) -> None:
        """
        Register metadata for a chunk owned by this node actor.

        Parameters
        ----------
        bridge_id : int
            Identifier of the bridge that owns the chunk.
        array_name : str
            Name of the array the chunk belongs to.
        chunk_shape : tuple[int, ...]
            Shape of this bridge's chunk.
        global_shape : tuple[int, ...]
            Full shape of the distributed array.
        chunk_position : tuple[int, ...]
            Position of the chunk in the global chunk grid.

        Raises
        ------
        AssertionError
            If the derived global chunk grid for ``array_name`` is
            inconsistent with earlier registrations.
        """
        partial_array = self._create_or_retrieve_partial_array(array_name)

        # add metadata for this array
        partial_array.chunks_contained_meta.add((bridge_id, chunk_position, chunk_shape))
        partial_array.bid_to_pos[bridge_id] = chunk_position

        # increase the counter of chunks of the node for this array.
        self.local_nb_chunks[array_name] += 1
        nb_chunks_per_dim = tuple(global_dim // chunk_dim for global_dim, chunk_dim in zip(global_shape, chunk_shape))
        if array_name in self.nb_chunks_per_dim:
            assert self.nb_chunks_per_dim[array_name] == nb_chunks_per_dim
        else:
            self.nb_chunks_per_dim[array_name] = nb_chunks_per_dim

    # Blocking for all bridges on this node: only the first caller performs
    # registration with the head actor, while the others wait on the lock and
    # then return immediately once ``is_finalized`` is set.
    async def finalize_registration(
        self,
    ) -> None:
        """
        Publish this node actor's registered chunk ownership to the head actor.

        Returns
        -------
        None
            The method is idempotent; subsequent calls return immediately
            after successful finalization.

        Raises
        ------
        AssertionError
            If the number of registered chunk metadata entries does not match
            the local chunk count collected from bridges.

        Notes
        -----
        The method waits until analytics has signaled readiness before
        registering partial arrays. A lock ensures concurrent calls from
        multiple bridges sharing the same actor perform registration once.
        """
        if self.is_finalized:
            return

        async with self.finalization_lock:
            if self.is_finalized:
                return

            await self.head.wait_until_analytics_ready.remote()

            for name, partial_array in self.partial_arrays._data.items():
                # since this method is called after barrier, we are sure all the chunks have been registered.
                local_chunks = self.local_nb_chunks[name]
                assert len(partial_array.chunks_contained_meta) == local_chunks, (
                    "Sanity check failed: number of registered chunks does not match expected count for this node."
                )

                await self.head.register_partial_array.options(enable_task_events=False).remote(
                    self.actor_id,
                    name,
                    # TODO I could figure this out from the global size and the chunk shape
                    self.nb_chunks_per_dim[name],
                    list(partial_array.chunks_contained_meta),
                )
            self.is_finalized = True

    def ready(self) -> None:
        """
        Check if the node actor is ready.

        Returns
        -------
        None
            Always returns None. This method serves as a readiness check
            for the actor.

        Notes
        -----
        This method can be called to verify that the actor has been
        successfully initialized and is ready to receive requests. It is
        used by `get_ready_actor_with_retry` to ensure the actor is
        operational before returning its handle.
        """

    # ------------------------------------------------------------------ chunk ingestion
    async def add_chunk(
        self,
        bridge_id: int,
        array_name: str,
        chunk_ref: list[ray.ObjectRef],
        dtype,
        timestep: int,
    ) -> None:
        """
        Add a chunk of data to this node actor.

        This method is called by Bridge instances to send chunks of arrays
        to this node actor. When all chunks from a node are received, the
        actor forwards a position->double-ref mapping to the head node.

        Parameters
        ----------
        bridge_id : int
            Identifier of the bridge that owns this chunk.
        array_name : str
            Name of the array receiving the chunk.
        chunk_ref : list[ray.ObjectRef]
            Single-element list containing the Ray ObjectRef to the chunk
            data. The extra list level is kept for Dask compatibility.
        dtype : np.dtype
            NumPy dtype read from the chunk before it was stored in Ray.
        timestep : int
            Timestep index the chunk belongs to.
        Returns
        -------
        None

        Raises
        ------
        ContractError
            If the array has not been registered via
            :meth:`register_chunk_meta` before chunks are added.

        Notes
        -----
        This method manages chunk collection and coordination:

        1. Check array is expected
        2. Stores the ref in the per-timestep structure.
        3. When all local chunks have arrived, builds a
           ``{chunk_position: double_ref}`` mapping and sends it to the head
           actor via :meth:`HeadNodeActor.chunks_ready`.
        4. Pickles stored refs to drop in-memory handles and free memory.
        5. Signals or waits on the per-timestep event so callers block until
           the node's share of chunks for the timestep is complete.
        """
        if array_name not in self.partial_arrays:
            # respect contract at the beginning
            raise ContractError(
                f"User requested to add chunk for {array_name} but this array has "
                f"not been described. Please call register_array({array_name}) before calling"
                "add_chunk()."
            )
        partial_array = self.partial_arrays[array_name]

        if timestep not in partial_array.per_timestep_arrays.keys():
            partial_array.per_timestep_arrays[timestep] = ArrayPerTimestep()
            partial_array.per_timestep_arrays[timestep].chunks_ready_future = asyncio.Future()
        array_timestep = partial_array.per_timestep_arrays[timestep]

        chunk_ref: ray.ObjectRef = chunk_ref[0]
        array_timestep.local_chunks[bridge_id] = chunk_ref
        if array_timestep.dtype is None:
            array_timestep.dtype = dtype
        else:
            assert array_timestep.dtype == dtype

        if len(array_timestep.local_chunks) == self.local_nb_chunks[array_name]:
            pos_to_ref: dict[tuple, ray.ObjectRef] = {}
            assert array_timestep.dtype is not None

            for bridge_id, ref in array_timestep.local_chunks._data.items():
                assert isinstance(ref, ray.ObjectRef)

                pos_to_ref[partial_array.bid_to_pos[bridge_id]] = ref
                array_timestep.local_chunks[bridge_id] = pickle.dumps(ref)

            # The head call is named "chunks_ready" even though this actor is
            # reporting its own chunks; it records them and detects completion.
            await self.head.chunks_ready.options(enable_task_events=False).remote(
                array_name, timestep, pos_to_ref, self.actor_id, array_timestep.dtype
            )

            if not array_timestep.chunks_ready_future.done():
                array_timestep.chunks_ready_future.set_result(True)
        else:
            await array_timestep.chunks_ready_future


@ray.remote
class SchedulingActor(NodeActorBase):
    """
    Node actor with additional Dask graph scheduling behaviour.

    This actor inherits all chunk-collection mechanisms from
    :class:`NodeActorBase` and adds graph scheduling capabilities used by the
    custom Dask-on-Ray scheduler. ``Bridge`` uses this class by default, so
    distributed task graphs can be routed to the actors that own the chunks.
    The plain :class:`NodeActor` variant performs no scheduling and exists as
    a scheduling-free alternative for experiments that only need chunk
    collection.

    Parameters
    ----------
    actor_id : ActorID
        Unique identifier for this scheduling actor. Current callers pass the
        Ray node ID string.
    arrays_metadata : dict[str, dict], optional
        Currently unused but reserved for future extensions where the actor
        may need array-level metadata at construction time.

    Attributes
    ----------
    scheduling_actors : dict[ActorID, RayActorHandle]
        Mapping of actor IDs to scheduling actor handles, populated lazily
        on the first scheduling request.
    graph_infos : AsyncDict[int, GraphInfo]
        Dictionary mapping graph IDs to their :class:`GraphInfo` objects,
        which track graph scheduling state and results.
    """

    async def __init__(self, actor_id: int, arrays_metadata: dict[str, dict] = {}) -> None:
        """
        Initialize a scheduling actor with shared node functionality.

        Parameters
        ----------
        actor_id : ActorID
            Unique identifier for this scheduling actor (the Ray node ID in
            current use).
        arrays_metadata : dict, optional
            Reserved for future extensions requiring array metadata at
            construction time. Default is ``{}``.
        """
        # Delegate initialization to NodeActorBase, which sets up head node
        # registration and the per-array chunk containers.
        await super().__init__(actor_id=actor_id, arrays_metadata=arrays_metadata)

        # Scheduling-specific state (not needed for plain NodeActor)
        self.scheduling_actors: dict[ActorID, RayActorHandle] = {}
        self.graph_infos: AsyncDict[int, GraphInfo] = AsyncDict()

    async def schedule_graph(
        self,
        graph_id: int,
        graph: dict[GraphKey, GraphValue],
        initial_refs: dict[GraphKey, ray.ObjectRef] | None = None,
    ) -> None:
        """
        Schedule a Dask task graph for execution.

        This method processes a Dask task graph, replacing placeholders
        ScheduledByOtherActor with actual ObjectRefs, and
        schedules the graph for execution using Ray's Dask scheduler.

        Parameters
        ----------
        graph_id : int
            Unique identifier for this graph. Used to track the graph state
            and retrieve results later.
        graph : dict
            The Dask task graph dictionary. Keys are task identifiers, and
            values may be:
            - Regular Dask tasks
            - ScheduledByOtherActor objects (replaced with remote calls to
              other actors)
        initial_refs : dict[GraphKey, ray.ObjectRef] or None, optional
            Optional mapping of keys to pre-seeded *double* ObjectRefs. These
            refs are injected into the :class:`GraphInfo` before scheduling
            completes, which can be useful for tests or bootstrapping
            cross-actor dependencies. Default is ``None``.

        Notes
        -----
        This method performs the following operations:
        1. Retrieves the list of all scheduling actors (if not already cached)
        2. Creates a GraphInfo object to track this graph's state
        3. Optionally pre-populates GraphInfo with seeded references
        4. Replaces each ScheduledByOtherActor marker with a remote
           ``get_value`` call to the actor that owns the task
        5. Schedules the graph with ``ray_dask_get`` using ``ray_persist=True``
        6. Stores the resulting *double* ObjectRefs in GraphInfo
        7. Sets ``scheduled_event`` so dependent actors can read the results

        The method handles cross-actor dependencies by delegating tasks to
        the appropriate scheduling actors. Chunk references are resolved
        lazily by those actors and are never fetched inside this method.
        """
        # TODO: I tried moving this in init above, but tests fail, not sure why
        # Find the scheduling actors (lazy initialization)
        if not self.scheduling_actors:
            self.scheduling_actors = await self.head.list_scheduling_actors.options(enable_task_events=False).remote()

        # Create and store graph info for tracking this graph's execution
        info = GraphInfo()
        self.graph_infos[graph_id] = info

        if initial_refs:
            info.refs.update(initial_refs)

        await self.substitute_graph_values_with_refs(graph_id, graph)

        # we need to get result of all these keys to resolve task graph
        keys_needed = list(graph.keys())

        # ``ray_dask_get(..., ray_persist=True)`` returns immediately with one
        # *double* reference per requested key, so the graph can be recorded
        # and the scheduled event set before the values are materialized.
        # ``get_value`` later awaits one level of each ref, which is what lets
        # two actors depend on each other without a blocking ``ray.get`` and
        # therefore without a cluster deadlock.
        #
        # The double-reference shape comes from the patched Dask task wrapper
        # calling itself remotely: for a task key the first call returns a ref
        # to the second call's result. Removing ``ray_persist=True`` would
        # yield single refs and break this invariant.
        refs_to_results: list[ray.ObjectRef] = ray_dask_get(graph, keys_needed, ray_persist=True)

        # store the refs in a dictionary so other actors can retrieve them
        for key, ref in zip(keys_needed, refs_to_results):
            info.refs[key] = ref

        info.scheduled_event.set()

    def clear_graph(self, graph_id: int) -> None:
        """
        Release all references retained for a completed graph.

        ``schedule_graph`` stores the refs produced by
        ``ray_dask_get(..., ray_persist=True)`` in ``GraphInfo.refs`` so other
        scheduling actors can fetch cross-actor dependencies through
        :meth:`get_value`. Once the scheduler has resolved every requested
        result for the graph, those refs are no longer needed. Removing the
        ``GraphInfo`` lets Ray reclaim the task results from the object store
        instead of pinning them for the lifetime of this actor.

        Parameters
        ----------
        graph_id : int
            Identifier of the graph to discard. Unknown IDs are ignored.
        """
        self.graph_infos._data.pop(graph_id, None)

    async def substitute_graph_values_with_refs(self, graph_id: int, graph: dict[GraphKey, GraphValue]):
        """
        Replace placeholders in a graph with concrete Ray ObjectRefs.

        Parameters
        ----------
        graph_id : int
            Identifier of the graph being processed.
        graph : dict[GraphKey, GraphValue]
            Task graph that may contain :class:`ScheduledByOtherActor` placeholders.

        Notes
        -----
        The provided ``graph`` is mutated in place. Each
        ``ScheduledByOtherActor`` marker is rewritten to a remote
        ``get_value(graph_id, key)`` call on the owning scheduling actor.
        Other graph values are left untouched; chunk payloads are resolved
        lazily by that remote call rather than copied here.
        """
        for key, val in graph.items():
            # Adapt external keys
            if isinstance(val, ScheduledByOtherActor):
                actor = self.scheduling_actors[val.actor_id]
                graph[key] = actor.get_value.options(enable_task_events=False).remote(graph_id, key)

    # this function does a 1 level unpacking of a ref of ref among other things.
    # TODO rename this function to something better. It is called by other scheduling actors to retrieve
    # a ref for a dask task that this actor posseses (is supposed to deal with). It does three things
    # 1. waits for the graph to be created (look at method above)
    # 2. waits for the scheduled_event to be set
    # 3. retrieves the ref corresponding to the required key from a dictionary. Since this is a ref
    # it awaits it to unpack one level and return the value to the task.
    async def get_value(self, graph_id: int, key: str) -> Any:
        """
        Get the result value for a specific key from a scheduled graph.

        This method retrieves the Ray ObjectRef for a task key from a
        previously scheduled graph. It waits for the graph to be scheduled
        before returning the reference.

        Parameters
        ----------
        graph_id : int
            The identifier of the graph containing the key.
        key : GraphKey
            The task key to retrieve from the graph. Task keys are normally
            tuples.

        Returns
        -------
        ray.ObjectRef
            A single-level Ray reference that the caller's remote task can
            await. For a normal task key this is the inner reference of the
            stored double reference. For a literal/alias key (a plain value
            rather than a task) a fresh reference wrapping the value is
            returned, because there is no double reference to unwrap.

        Notes
        -----
        This method is called by other scheduling actors when they need to
        retrieve values from graphs scheduled by this actor. It waits until
        the graph entry exists and ``scheduled_event`` is set, then unwraps
        exactly one level of the reference. That single unwrap is what keeps
        cross-actor dependencies non-blocking: the caller awaits the
        reference in its own task instead of calling ``ray.get`` while
        holding a dependency on another actor.

        The 10-second timeout around the await surfaces a deadlocked or
        missing producer as an error instead of hanging the actor forever.
        """
        graph_info = await self.graph_infos.wait_for_key(graph_id)
        await graph_info.scheduled_event.wait()
        ref = graph_info.refs[key]

        # ``ray_dask_get(..., ray_persist=True)`` returns a ref-of-ref for TASK keys, but the PLAIN VALUE for keys that
        # are not tasks -- literals / aliases (Dask ``DataNode`` / ``Alias``), e.g. the array built by
        # ``da.fft.fftfreq`` or any embedded constant. ``await ref`` on such a value raised
        # ``TypeError: object numpy.ndarray can't be used in 'await' expression`` (or stalled) the moment another actor
        # needed that key -- intermittent, depending on where the partitioner placed the literal. A literal has no
        # ref-of-ref to unwrap, so hand back a single ref to the value: that is exactly the shape ``await ref`` yields
        # for a task key, and the caller's own ``.remote()`` re-wraps it into the ref-of-ref every consumer expects.
        if not isinstance(ref, ray.ObjectRef):
            return ray.put(ref)

        async with asyncio.timeout(10.0):
            # Awaiting a Ray reference inside an actor is the non-blocking way
            # to unpack one level: it yields control to the actor's event loop
            # instead of calling ray.get. This matters when Actor1 needs a key
            # from Actor2 while Actor2 needs a key from Actor1; blocking gets
            # would deadlock the cluster, whereas awaiting lets both progress.
            #
            # All task refs stay at the same ref-of-ref depth so the patched
            # Dask task wrapper can treat every task uniformly. The chunk
            # references themselves were pickled when they were forwarded to
            # the head actor, which releases this actor's live handles.
            return await ref


@ray.remote
class NodeActor(NodeActorBase):
    """
    Actor responsible for gathering chunks and exchanging data with analytics.

    This is a Ray actor. Shared logic is implemented in :class:`NodeActorBase`.
    """

    async def __init__(self, actor_id: int, arrays_metadata: dict[str, dict] = {}) -> None:
        """
        Initialize a plain node actor (without scheduling responsibilities).

        Parameters
        ----------
        actor_id : ActorID
            Unique identifier for the node actor (the Ray node ID in current
            use).
        arrays_metadata : dict, optional
            Reserved for future metadata consumption. Default is ``{}``.
        """
        # Initialise the shared base part
        await NodeActorBase.__init__(self, actor_id=actor_id, arrays_metadata=arrays_metadata)
