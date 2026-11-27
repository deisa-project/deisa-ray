"""Distributed Dask scheduler backed by the per-node scheduling actors.

``deisa_ray_get`` is a drop-in Dask scheduler. It partitions a task graph
across the scheduling actors registered with the head actor, sends each
partition to its owner, and collects the requested keys. Chunk placeholders
(:class:`~deisa.ray.types.ChunkRef`) pin chunk-producing tasks to the node
that owns the chunk data; everything else is assigned by a partitioning
strategy.
"""

import random
from collections import Counter
from collections.abc import Callable

from dask._task_spec import DataNode, Task
from dask.core import flatten, get_dependencies

import ray
from deisa.ray.types import ActorID, ChunkRef, GraphKey, GraphValue, RayActorHandle, ScheduledByOtherActor
from ray.util.dask.scheduler_utils import nested_get


def random_partitioning(dsk, scheduling_actors: dict) -> dict[str, int]:
    """
    Partition a Dask task graph randomly across scheduling actors.

    This partitioning strategy assigns tasks randomly to scheduling actors,
    with the exception of leaf tasks which are assigned to their
    designated actor.

    Parameters
    ----------
    dsk : dict
        The Dask task graph dictionary. Keys are task identifiers, values
        are tasks or other Dask objects.
    scheduling_actors : dict
        Dictionary mapping actor IDs to their actor handles. The keys are
        used to assign tasks to actors.

    Returns
    -------
    dict[GraphKey, ActorID]
        Mapping from each task key to the actor ID that will execute it.

    Notes
    -----
    The partitioning process:

    1. Counts tasks and builds a list of actor IDs by cycling through the
       registered actors
    2. Shuffles that list so the assignment order is random
    3. Assigns chunk tasks to the actor named by ``ChunkRef.actorid`` and
       rewrites the graph entry to the underlying chunk reference
    4. Assigns all other tasks to the shuffled actor list

    As a side effect, task graphs containing :class:`ChunkRef` values are
    rewritten in place so the placeholders never reach the actors.

    This strategy provides load balancing but does not consider task
    dependencies or data locality.
    """
    nb_tasks = len({k for k, v in dsk.items()})
    nb_scheduling_actors = len(scheduling_actors)
    actor_names = list(scheduling_actors.keys())

    actors = [actor_names[i % nb_scheduling_actors] for i in range(nb_tasks)]
    random.shuffle(actors)

    partition = {}

    for key, val in dsk.items():
        deps = get_dependencies(dsk, key)
        if isinstance(val, DataNode) and isinstance(val.value, ChunkRef):
            chunkref: ChunkRef = val.value
            partition[key] = chunkref.actorid
            dsk[key] = DataNode(key, chunkref.ref)
        elif deps == set() and isinstance(val, Task) and isinstance(val.args[0], dict):
            # A dependency-free Task whose first argument is a DICT is the array-of-chunks wrapper: its values may be
            # DataNodes holding a ChunkRef, in which case the task belongs to the actor that owns that chunk. Guard on
            # ``args[0]`` being a dict: array CREATION tasks (``da.arange``, ``da.eye``, ``da.full``, ...) are also
            # dependency-free Tasks, but their first argument is a scalar / DataNode, not a dict. Calling ``.items()``
            # on those raised the opaque ``'int' object has no attribute 'items'`` this guard prevents.
            data_item = next(
                ((k, v) for k, v in val.args[0].items() if isinstance(v, DataNode) and isinstance(v.value, ChunkRef)),
                (None, None),
            )
            dict_key, data_node = data_item
            if data_node is not None:
                chunkref: ChunkRef = data_node.value
                partition[key] = chunkref.actorid
                val.args[0][dict_key] = DataNode(key, chunkref.ref)
            else:
                partition[key] = actors.pop()
        else:
            partition[key] = actors.pop()
    return partition


def greedy_partitioning(dsk, scheduling_actors: dict) -> dict[str, int]:
    """
    Partition a Dask task graph greedily based on dependencies.

    This partitioning strategy assigns tasks to scheduling actors based on
    their dependencies. Tasks are assigned to the same actor as their
    dependencies when possible, reducing cross-actor communication.

    Parameters
    ----------
    dsk : dict
        The Dask task graph dictionary. Keys are task identifiers, values
        are tasks or other Dask objects.
    scheduling_actors : dict
        Dictionary mapping actor IDs to their actor handles. The keys are
        used to assign tasks to actors.

    Returns
    -------
    dict[GraphKey, ActorID]
        Mapping from each task key to the actor ID that will execute it.

    Notes
    -----
    The partitioning process uses a greedy recursive algorithm:

    1. Chunk tasks are assigned to their designated actor (from
       ``ChunkRef.actorid``) and the graph entry is rewritten to the chunk
       reference
    2. For other tasks, the algorithm explores dependencies recursively
    3. Tasks are assigned to the actor that appears most frequently among
       their dependencies (using ``Counter.most_common``)
    4. Leaf tasks (no dependencies) that are not chunk tasks are assigned to
       a random actor

    This strategy aims to minimize cross-actor communication by co-locating
    dependent tasks on the same actor. It provides better data locality than
    random partitioning but may not always produce optimal assignments. The
    ``partition`` dictionary uses ``-1`` as an "unassigned" sentinel during the
    recursion.

    Examples
    --------
    If task B depends on task A, and task A is assigned to actor 0, then
    task B will also be assigned to actor 0 (assuming no other dependencies
    suggest a different actor).
    """
    partition = {k: -1 for k in dsk.keys()}

    nb_tasks = len({k for k, v in dsk.items()})
    nb_scheduling_actors = len(scheduling_actors)
    actor_names = list(scheduling_actors.keys())

    actors = [actor_names[i % nb_scheduling_actors] for i in range(nb_tasks)]
    random.shuffle(actors)

    def explore(k) -> int:
        """
        Assign a graph key to an actor, recursively assigning dependencies first.

        Parameters
        ----------
        k : GraphKey
            Dask graph key to assign.

        Returns
        -------
        ActorID
            Identifier of the actor selected for ``k``.
        """
        if partition[k] != -1:
            return partition[k]

        deps = get_dependencies(dsk, k)
        if isinstance(dsk[k], DataNode) and isinstance(dsk[k].value, ChunkRef):
            chunkref: ChunkRef = dsk[k].value
            partition[k] = chunkref.actorid
            dsk[k] = DataNode(k, chunkref.ref)
        elif deps == set() and isinstance(dsk[k], Task) and isinstance(dsk[k].args[0], dict):
            # See ``random_partitioning``: only a dependency-free Task whose first argument is a DICT can carry a
            # ChunkRef. Array-creation tasks (``da.arange`` / ``da.eye`` / ``da.full``) are dependency-free Tasks whose
            # first argument is a scalar or DataNode, so they must NOT be ``.items()``-ed here; they fall through to the
            # dependency branch below, which assigns a random actor for the empty dependency set.
            data_item = next(
                (
                    (k, v)
                    for k, v in dsk[k].args[0].items()
                    if isinstance(v, DataNode) and isinstance(v.value, ChunkRef)
                ),
                (None, None),
            )
            dict_key, data_node = data_item
            if data_node is not None:
                chunkref: ChunkRef = data_node.value
                partition[k] = chunkref.actorid
                dsk[k].args[0][dict_key] = DataNode(k, chunkref.ref)
            else:
                partition[k] = random.choice(actor_names)
        else:
            actors_dependencies = [explore(dep) for dep in get_dependencies(dsk, k)]

            if not actors_dependencies:
                # The task is a leaf, we use a random actor
                partition[k] = random.choice(actor_names)
            else:
                partition[k] = Counter(actors_dependencies).most_common(1)[0][0]
        return partition[k]

    for key in dsk.keys():
        explore(key)
    return partition


def process_keys(keys_needed) -> set:
    """
    Normalize the list of keys requested from the Dask graph.

    Parameters
    ----------
    keys_needed : list
        Keys requested by the caller; may contain nested lists produced by
        non-aggregate operations.

    Returns
    -------
    set
        Flattened set of concrete task keys.
    """

    # Taken directly from ray. Look here:
    # https://github.com/ray-project/ray/blob/261beeba59067af0473bf0f3ae95b674844dc5f5/python/ray/util/dask/scheduler_utils.py#L280
    if isinstance(keys_needed, list):
        result_flat = set(flatten(keys_needed))
    else:
        result_flat = {keys_needed}
    results = set(result_flat)
    return results


def get_scheduling_actors_mapping():
    """
    Retrieve the mapping of scheduling actor IDs to their handles.

    Returns
    -------
    dict[ActorID, RayActorHandle]
        Mapping pulled from the head actor registered under the
        ``deisa_ray`` namespace.
    """
    head_node = ray.get_actor("simulation_head", namespace="deisa_ray")

    # Find the scheduling actors
    scheduling_actor_id_to_handle: dict[ActorID, RayActorHandle] = ray.get(head_node.list_scheduling_actors.remote())
    assert isinstance(scheduling_actor_id_to_handle, dict)

    return scheduling_actor_id_to_handle


def _is_replicable_literal(value: GraphValue) -> bool:
    """Whether a graph value is a dependency-free literal that can be copied into any subgraph.

    Such a node has no owning actor and carries no tabular data, so replicating it avoids routing a plain value through
    ``get_value`` (which expects a ref-of-ref). A ChunkRef data node -- a ``DataNode`` whose value is a ``ray.ObjectRef``
    -- is deliberately NOT replicable: it is real data that lives on its owner and must be fetched cross-actor.
    """
    return isinstance(value, DataNode) and not isinstance(value.value, ray.ObjectRef)


def partition_and_schedule_graph(
    *,
    full_dask_graph: dict,
    graph_key_to_actor_id_map: dict[GraphKey, ActorID],
    scheduling_actor_id_to_handle: dict[ActorID, RayActorHandle],
    graph_id: int,
) -> list[ActorID]:
    """
    Split a full Dask graph into per-actor subgraphs and submit them.

    Parameters
    ----------
    full_dask_graph : dict
        Complete Dask task graph.
    graph_key_to_actor_id_map : dict[GraphKey, ActorID]
        Mapping from task key to owning scheduling actor ID.
    scheduling_actor_id_to_handle : dict[ActorID, RayActorHandle]
        Actor handles keyed by actor ID.
    graph_id : int
        Unique identifier used to correlate per-actor subgraphs.

    Returns
    -------
    list[ActorID]
        IDs of the scheduling actors that received a non-empty subgraph.

    Notes
    -----
    Cross-actor dependencies become :class:`ScheduledByOtherActor` markers, so
    the owning actor fetches the value lazily. Dependency-free literals (for
    example the result of ``da.fft.fftfreq``) have no owner and are copied
    into each consumer's subgraph instead; chunk payloads are never copied.
    """

    partitioned_graphs: dict[ActorID, dict[GraphKey, GraphValue]] = {
        actor_id: {} for actor_id in scheduling_actor_id_to_handle
    }

    for k, v in full_dask_graph.items():
        actor_id = graph_key_to_actor_id_map[k]

        partitioned_graphs[actor_id][k] = v

        for dep in get_dependencies(full_dask_graph, k):
            if graph_key_to_actor_id_map[dep] != actor_id:
                # A dependency-free literal (a ``DataNode`` not holding a chunk ref: an embedded constant, the output
                # of ``da.fft.fftfreq``, ...) has NO owning actor, so copy it into this subgraph instead of routing it
                # through ``ScheduledByOtherActor``/``get_value``. Replicating is both cheaper and correct: there is no
                # ref-of-ref to invent for a plain value, and a consumer task (e.g. dask's ``setitem``) must receive the
                # value itself, not a reference to it. Chunk payloads are ``DataNode`` holding a ``ray.ObjectRef`` and
                # are NOT replicated: they genuinely live on their owner and must be fetched cross-actor.
                if _is_replicable_literal(full_dask_graph[dep]):
                    partitioned_graphs[actor_id][dep] = full_dask_graph[dep]
                else:
                    partitioned_graphs[actor_id][dep] = ScheduledByOtherActor(graph_key_to_actor_id_map[dep])

    scheduled_actor_ids: list[ActorID] = []
    for actorID, actor_handle in scheduling_actor_id_to_handle.items():
        if partitioned_graphs[actorID]:
            # give subgraph to actor for scheduling
            actor_handle.schedule_graph.remote(graph_id, partitioned_graphs[actorID])
            scheduled_actor_ids.append(actorID)
    return scheduled_actor_ids


@ray.remote(num_cpus=0)
def _release_graph_when_ready(
    graph_id: int,
    result_refs: list[ray.ObjectRef],
    actor_handles: list[RayActorHandle],
) -> None:
    """
    Release a persistent graph's refs once its result refs are available.

    Used only for ``ray_persist=True`` results: the caller returns the refs
    immediately, so the scheduling actors must keep ``GraphInfo.refs`` alive
    until those refs have been materialized. ``fetch_local=False`` waits for
    readiness without pulling the result payloads into this helper's worker.
    """
    if result_refs:
        ray.wait(result_refs, num_returns=len(result_refs), fetch_local=False)
    if actor_handles:
        ray.get([handle.clear_graph.remote(graph_id) for handle in actor_handles])


def deisa_ray_get(full_dask_graph: dict, keys_needed: list, **kwargs):
    """
    Custom Dask scheduler that partitions and executes graphs on Ray actors.

    This is the main scheduler function that replaces Dask's default scheduler.
    It partitions the task graph across multiple scheduling actors and
    coordinates their execution to compute the requested keys.

    Parameters
    ----------
    full_dask_graph : Any
        Dask collection to execute (normally a ``dask.array.Array`` or
        ``dask.dataframe.DataFrame``). The implementation reads its ``.dask``
        attribute, so the argument must expose one.
    keys_needed : list
        Keys to compute from the task graph. The list may contain nested
        lists produced by non-aggregate operations; it is flattened with
        :func:`process_keys` before scheduling.
    **kwargs
        Additional keyword arguments. Supported options:

        * ``deisa_ray_partitioning_strategy`` (str, optional): Partitioning
          strategy to use. Options are ``"random"`` or ``"greedy"``.
          Default is ``"greedy"``.
        * ``ray_persist`` (bool, optional): If ``True``, return Ray
          ``ObjectRef`` objects instead of computed values. Default is
          ``False``.

    Returns
    -------
    list or list[list]
        If ``ray_persist`` is ``False``, the computed results in the same
        nested shape as ``keys_needed``. If ``ray_persist`` is ``True``, the
        same structure holding Ray ``ObjectRef`` objects supplied by the
        actors that own the requested keys.

    Raises
    ------
    AssertionError
        If the head actor's scheduling-actor map is not a dictionary.

    Notes
    -----
    The scheduler performs the following steps:

    1. Retrieves the mapping of scheduling actors from the head node
    2. Partitions the graph using the selected strategy (random or greedy)
    3. Creates partitioned graphs for each actor, replacing cross-actor
       dependencies with :class:`ScheduledByOtherActor` placeholders
    4. Submits the partitioned graphs to their respective actors
    5. Retrieves each requested key from the actor that owns it
    6. Returns references or materializes the values with one batched
       ``ray.get``

    Unlike a fully local Dask scheduler, a single call may request several
    keys; there is no one-key restriction.

    Examples
    --------
    >>> # Use greedy partitioning (default)
    >>> result = deisa_ray_get(dsk, ["result_key"])
    >>>
    >>> # Use random partitioning
    >>> result = deisa_ray_get(
    ...     dsk, ["result_key"],
    ...     deisa_ray_partitioning_strategy="random"
    ... )
    >>>
    >>> # Get ObjectRefs instead of computed values
    >>> refs = deisa_ray_get(
    ...     dsk, ["result_key"],
    ...     ray_persist=True
    ... )
    """
    graph_id = random.randint(0, 2**128 - 1)
    partitioning_strategy: Callable = {"random": random_partitioning, "greedy": greedy_partitioning}[
        kwargs.get("deisa_ray_partitioning_strategy", "greedy")
    ]

    scheduling_actor_id_to_handle: dict[ActorID, RayActorHandle] = get_scheduling_actors_mapping()

    full_dask_graph = full_dask_graph.dask
    graph_key_to_actor_id_map: dict[GraphKey, ActorID] = partitioning_strategy(
        full_dask_graph, scheduling_actor_id_to_handle
    )

    scheduled_actor_ids = partition_and_schedule_graph(
        full_dask_graph=full_dask_graph,
        graph_key_to_actor_id_map=graph_key_to_actor_id_map,
        scheduling_actor_id_to_handle=scheduling_actor_id_to_handle,
        graph_id=graph_id,
    )

    flattened_keys = process_keys(keys_needed)

    # repack keys in case of non-aggregate operation

    result_refs: dict[GraphKey, ray.ObjectRef] = {}

    for key in flattened_keys:
        actor_id: ActorID = graph_key_to_actor_id_map[key]
        actor_handle = scheduling_actor_id_to_handle[actor_id]
        result_refs[key] = actor_handle.get_value.remote(graph_id, key)

    scheduled_actor_handles = [scheduling_actor_id_to_handle[actor_id] for actor_id in scheduled_actor_ids]

    # With ray_persist=True the caller receives references; otherwise the
    # values are materialized below with one batched ray.get.
    if kwargs.get("ray_persist"):
        # The caller receives refs, not values. Keep GraphInfo.refs alive until
        # those refs are ready, then drop them in the background so the object
        # store does not retain every scheduled graph forever.
        _release_graph_when_ready.remote(graph_id, list(result_refs.values()), scheduled_actor_handles)
        # Used to return results in same shape as keys_needed
        return nested_get(keys_needed, result_refs)

    # unwrap once using batched ray.get and repack into dict
    keys = list(result_refs.keys())
    refs = list(result_refs.values())  # materialize once, preserves order
    try:
        vals = ray.get(refs)  # 1st batched get
    finally:
        # The requested results are resolved (or failed), so no worker will call
        # get_value for this graph anymore. Drop GraphInfo.refs so Ray can free
        # all task results associated with this graph.
        if scheduled_actor_handles:
            ray.get([handle.clear_graph.remote(graph_id) for handle in scheduled_actor_handles])

    results = dict(zip(keys, vals))

    # Used to return results in same shape as keys_needed
    return nested_get(keys_needed, results)
