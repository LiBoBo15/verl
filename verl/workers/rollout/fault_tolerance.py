# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rollout-side fault tolerance: engine-agnostic lifecycle core.

This module itself imports neither vllm, sglang nor torch, so its semantics stay
CPU-testable. (Importing it as ``verl.workers.rollout.fault_tolerance`` still runs the
package init, which imports torch; see :data:`_NODE_TASK_STARTUP_ALLOWANCE_S`.)
Nothing here runs unless ``rollout.fault_tolerance.enabled`` is true.

Design invariant — fault tolerance must never stall the flows it watches. The manager
actor's event loop also serves the embedded load balancer (a high-frequency, latency-sensitive
path that predates this module). Rules for any change to this module:
- The supervisor never blocks the load balancer. Its waits run on its own tasks (the polling
  loop and one task per recovery), and a call into the balancer is a constant-time,
  in-process one; nothing on the request path waits on the supervisor.
- Keep the event loop free of blocking calls, awaiting whatever can be awaited (a Ray
  object ref) directly. A thread is for the calls that have no form to await (``ray.kill``,
  actor-state queries, worker-group or actor construction), and a bounded wait never runs
  on one: a thread cannot be cancelled, so it would outlive the wait.
- Bound every remote wait this module adds, so a wedged peer fails the affected replica
  instead of freezing the loop.
- Stay inside the rollout side. The module neither calls into the trainer nor hooks its
  loops; what a weight update needs from it (the syncable replicas, the fencing
  generation, the fatal flag) travels with the pool's weight-transfer targets. Reading a
  documented trainer config key is fine: the cold start takes its checkpoint directory
  from ``trainer.default_local_dir``.
"""

import asyncio
import functools
import glob
import inspect
import logging
import math
import os
import sys
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import psutil
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.model_merger.output_validation import validate_hf_model_output
from verl.workers.rollout.infra_control_plane import InfraControlPlane, NoOpInfraControlPlane

logger = logging.getLogger(__name__)


# ── Internal tunables (exposed knobs live in RolloutFaultToleranceConfig) ──────────

# Bound for the replica call that does not reach the engine: the best-effort abort of an
# isolated replica.
PROBE_TIMEOUT_S = 10.0

# Bound for the step of one process-death probe sent to a replica's node (see
# confirm_process_dead); the wait for it can run longer by the node-task startup allowance.
_NODE_PROBE_TIMEOUT_S = 5.0

# Startup allowance on top of every node-task bound (see run_on_node). A fresh task worker on the
# node imports this module by reference, and the package init of ``verl.workers.rollout`` imports
# torch: about 4 s on an idle machine, 14 s measured on a loaded one. The bounds callers pass are
# for the step itself, so the startup must not eat them: a first probe that times out on a slow
# import fails the restart closed and spends restart budget on a healthy node. A starting worker
# cannot be told apart from a hung step, so a hung step gets the allowance as well.
_NODE_TASK_STARTUP_ALLOWANCE_S = 30.0

# Window within which the process-death probe has to confirm the death: it absorbs the
# lag between Ray reporting an actor dead and its process leaving the node. A probe still
# running when the window ends is awaited for its own bound before the restart fails closed.
_PROCESS_DEATH_CONFIRM_WINDOW_S = 30.0

# A probe failure that proves nothing (a timeout, an engine that stopped generating) convicts
# only after this many consecutive polling rounds; a healthy round clears the count. Proven
# deaths (the classes below) convict on the spot: the request-path replay waits one polling
# round for exactly that removal.
_CONVICTION_ROUNDS = 2
_AUTHORITATIVE_DEATH_CLASSES = frozenset({"ActorGCSDead", "EngineDeadError"})

# Maximum age of a NodeView for its entries to still count as node-level evidence. The view
# is refreshed once per detection round; a view older than this is unknown, never "dead".
_NODE_VIEW_TTL_S = 30.0

# Bound for the generation-readiness probe (probe_generation): vLLM's default for its
# ``/health_generate``. The engine core answers between two of its scheduler steps, so a
# healthy engine is reported only once a single step overruns this bound.
_GENERATE_PROBE_TIMEOUT_S = 20.0

# Bound for ``check_health`` (the detection poll and the VERIFYING gate): above the
# generation-readiness probe, so the probe's classified error reaches the supervisor
# instead of the manager-side wait reporting a generic timeout, and below
# ``_ENTRY_ROUND_TIMEOUT_S`` so the update-entry round still records it.
_HEALTH_PROBE_TIMEOUT_S = _GENERATE_PROBE_TIMEOUT_S + 5.0

# Bound for the update_weights-entry detection round (see
# ReplicaFaultSupervisor.probe_syncable_replicas): a round that overruns falls
# back to the last replica states; a replica that died meanwhile fails the sync itself.
_ENTRY_ROUND_TIMEOUT_S = 30.0

# Bound for re-pointing the metrics targets after a recovery (``_refresh_metrics``). The
# refresh is not part of the recovery: a stalled write or reload must not keep the replica's
# key in ``_recovering``, or a later failure of the replica could never schedule its recovery.
_METRICS_REFRESH_TIMEOUT_S = 30.0

# Upper bound for the step of the checkpoint cold-start locate (a hung shared FS must not stall
# the cold start); like every node task it may run longer by the startup allowance.
_LOCATE_TIMEOUT_S = 30.0

# Request-path bounded replay (replay is inherent to fault_tolerance.enabled=true —
# there is deliberately no disable switch). The replay count is the user knob
# ``max_request_replays``; the recovery window is internal.
ENGINE_RECOVERY_TIMEOUT_S = 300.0

# Checkpoint engines rollout fault tolerance refuses, each with its reason: an update under fault
# tolerance has to reach a changed set of replicas, and these engines cannot. Every other engine
# is admitted as it is; the vLLM-native transfers are refused by their class attribute
# (``is_vllm_native``) instead, and only nccl (the name the hccl engine registers under on Ascend)
# is fault-injection verified.
FT_UNSUPPORTED_BACKENDS = {
    "naive": "it transfers weights in process between a colocated trainer and rollout, "
    "so it has no transfer for a standalone pool",
    "delta_sharded": "it sends sparse deltas after the first full sync, "
    "so a rebuilt replica would silently install wrong weights",
    "kimi_ckpt_engine": "it does not rebuild its process group after a failed sync (rebuild_group "
    "does so only after a completed one), so it cannot follow a changed membership",
}


# ── Error taxonomy ────────────────────────────────────────────────────────────


class ReplicaRestartError(RuntimeError):
    """Restart primitive failed (cleanup/fence/probe). Fail-closed: keep ISOLATED."""


class ReplicaTeardownError(ReplicaRestartError):
    """Teardown could not be verified (shutdown refused/timed out or process survived).
    Fail-closed: mark replica DEAD instead of retrying teardown on the same devices."""


# Exception classes that mean "the engine/actor died" (as opposed to a bad
# request): matched by class name anywhere on the cause chain.
ENGINE_FAILURE_CLASSES = {"EngineDeadError", "ActorDiedError", "RayActorError", "WorkerCrashedError"}


def _iter_exception_causes(exc: BaseException):
    """Yield ``exc`` and each successive ``__cause__``/``cause`` node, stopping at
    the first node without an inner cause (cycle-safe)."""
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        inner = getattr(current, "__cause__", None)
        if inner is None:
            inner = getattr(current, "cause", None)
        if inner is None:
            return
        current = inner


def _unwrap_ray_exception(exc: BaseException) -> BaseException:
    """Ray wraps task exceptions; classify on the innermost cause."""
    last = exc
    for node in _iter_exception_causes(exc):
        last = node
    if getattr(last, "__cause__", None) is not None or getattr(last, "cause", None) is not None:
        # A cycle means no natural end: classify on the outermost exception.
        return exc
    return last


def is_engine_failure(exc: BaseException) -> bool:
    """Engine/actor death classes only; request-parameter errors propagate untouched."""
    for node in _iter_exception_causes(exc):
        if type(node).__name__ in ENGINE_FAILURE_CLASSES:
            return True
    return False


# ── Replica runtime state and evidence ────────────────────────────────────────


class ReplicaRuntimeState(str, Enum):
    SERVING = "serving"
    DRAINING = "draining"
    ISOLATED = "isolated"
    RESTARTING = "restarting"
    COLD_START = "cold_start"
    VERIFYING = "verifying"
    REMOVED = "removed"
    DEAD = "dead"


@dataclass(frozen=True)
class FaultEvidence:
    """One observation of a (suspected) fault; frozen so it is safe across retries."""

    source: str
    """Where the evidence came from: "detect_faults" | "actor_state"."""

    error_class: str
    """Normalized failure class, e.g. "EngineDeadError" | "ActorDiedError" | "check_health_failed"."""

    node_id: Optional[str] = None
    """Ray node id of the replica the evidence is about (``replica.server_node_id``), when known.
    The round groups evidence by it to tell a node-level fault from a process-level one."""


# ── Node-level fault classification ───────────────────────────────────────────


class NodeFaultState(str, Enum):
    """What the supervisor currently knows about one node hosting rollout replicas.

    HEALTHY: no node-level evidence.
    SUSPECTED: a soft signal (a single replica convicted while the node view is unknown):
        the process-level path still owns the replica; node-level escalation follows if that
        rebuild fails.
    DEAD: authoritative node-level evidence (the GCS node table says the node is not alive,
        or every supervised replica on the node was convicted in the same round): in-place
        rebuilds on this node cannot help; node-level removal/relocation owns its replicas.
    DRAINING: planned removal of a still-healthy node (a platform DRAIN event): its replicas
        are drained in order rather than waiting for a failure.
    """

    HEALTHY = "healthy"
    SUSPECTED = "suspected"
    DEAD = "dead"
    DRAINING = "draining"


def _record_alive(record: Mapping[str, Any]) -> Optional[bool]:
    """Liveness out of a ``ray.nodes()`` entry (``Alive``) or a state-API node entry (``state``)."""
    alive = record.get("Alive")
    if alive is not None:
        return bool(alive)
    state = record.get("state", record.get("State"))
    if state is None:
        return None
    return str(state).upper() == "ALIVE"


@dataclass(frozen=True)
class NodeView:
    """The Ray GCS node table as the supervisor last read it.

    The GCS node table is the whole-node-death outlet of the design (the Ray node death
    notification of the FT design spec): an entry that says a node is not alive is
    authoritative. A node missing from the table, or an expired view, is *unknown* (``None``),
    never dead: a partial or failed query must not convict healthy replicas.
    """

    refreshed_at: float
    alive: dict[str, bool] = field(default_factory=dict)
    ttl_s: float = _NODE_VIEW_TTL_S

    @classmethod
    def from_ray_records(
        cls, records: Optional[list[Mapping[str, Any]]], *, now: Optional[float] = None
    ) -> Optional["NodeView"]:
        """Build a view from ``ray.nodes()`` / state-API node records; ``None`` records stay unknown."""
        if records is None:
            return None
        alive: dict[str, bool] = {}
        for record in records:
            node_id = record.get("NodeID") or record.get("node_id")
            value = _record_alive(record)
            if node_id and value is not None:
                alive[str(node_id)] = value
        return cls(refreshed_at=time.monotonic() if now is None else now, alive=alive)

    def is_alive(self, node_id: Optional[str], *, now: Optional[float] = None) -> Optional[bool]:
        """``True``/``False`` from the GCS table; ``None`` when the node is absent or the view expired."""
        if not node_id:
            return None
        now = time.monotonic() if now is None else now
        if now - self.refreshed_at > self.ttl_s:
            return None
        return self.alive.get(node_id)


def _query_ray_node_records() -> Optional[list[dict]]:
    """One read of the GCS node table (``ray.nodes()``): the node-death authority.

    Returns ``None`` when the query itself failed or Ray is not initialized here (CPU tests
    without a cluster): an unavailable view is unknown, never "every node dead".
    """
    if not ray.is_initialized():
        return None
    try:
        return list(ray.nodes())
    except Exception:
        logger.warning(
            "Ray node-table query failed; node-level evidence falls back to convicted replicas", exc_info=True
        )
        return None


@dataclass(frozen=True)
class NodeFaultVerdict:
    """One node this detection round classifies above HEALTHY."""

    node_id: str
    severity: NodeFaultState
    reason: str
    """Why: "ray_node_dead" | "all_replicas_convicted" | "single_replica_node_unconfirmed"."""
    replicas: tuple[str, ...]
    """Every supervised replica key on the node (sorted): a node-level verdict affects the whole
    node, whether or not each replica's probe convicted it in this round."""


@dataclass
class NodeFaultRecord:
    """Persisted node fault state: what the supervisor knows, why, and since when.

    The timestamps let later node-level work (the cooldown before escalating a SUSPECTED
    node, or telling a recovered node from the one that failed) read the state without a
    second map.
    """

    state: NodeFaultState = NodeFaultState.HEALTHY
    reason: str = ""
    since: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)


def classify_node_faults(
    confirmed: Mapping[str, FaultEvidence],
    node_ids_by_replica: Mapping[str, Optional[str]],
    *,
    node_view: Optional[NodeView] = None,
) -> list[NodeFaultVerdict]:
    """Classify one round's convicted replicas into node-level verdicts.

    ``confirmed`` maps each replica key convicted this round to its evidence; the
    single-replica conviction rules of the polling round apply unchanged (a proven death
    convicts on its first round, any other failure on its second consecutive round).
    ``node_ids_by_replica`` names the node of every supervised replica, so a node is called
    dead by aggregation only when *all* of its replicas were convicted in the same round —
    one failing engine on a healthy node stays a process-level fault.

    Rules, in order (every node hosting a supervised replica is checked):
    - The GCS node view says the node is not alive: DEAD, whatever else was probed (the GCS
      record can flip before the actor-state query catches up, so a replica whose probe
      still passed is named in the verdict as well).
    - The view does not say the node is alive and every supervised replica on the node was
      convicted this round: DEAD with two or more replicas on the node; SUSPECTED with
      exactly one (the process-level rebuild gets its try first, escalation follows if it
      fails).
    - Everything else stays process-level: no verdict.
    """
    replicas_by_node: dict[str, set[str]] = {}
    for key, node_id in node_ids_by_replica.items():
        if node_id:
            replicas_by_node.setdefault(node_id, set()).add(key)
    convicted_by_node: dict[str, set[str]] = {}
    for key, evidence in confirmed.items():
        node_id = evidence.node_id or node_ids_by_replica.get(key)
        if node_id:
            replicas_by_node.setdefault(node_id, set()).add(key)
            convicted_by_node.setdefault(node_id, set()).add(key)
    verdicts: list[NodeFaultVerdict] = []
    for node_id in sorted(replicas_by_node):
        node_replicas = tuple(sorted(replicas_by_node[node_id]))
        convicted = convicted_by_node.get(node_id, set())
        view_alive = node_view.is_alive(node_id) if node_view is not None else None
        if view_alive is False:
            verdicts.append(NodeFaultVerdict(node_id, NodeFaultState.DEAD, "ray_node_dead", node_replicas))
        elif convicted and view_alive is not True and convicted >= set(node_replicas):
            if len(node_replicas) >= 2:
                verdicts.append(NodeFaultVerdict(node_id, NodeFaultState.DEAD, "all_replicas_convicted", node_replicas))
            else:
                verdicts.append(
                    NodeFaultVerdict(
                        node_id, NodeFaultState.SUSPECTED, "single_replica_node_unconfirmed", node_replicas
                    )
                )
    return verdicts


# ── Recovery budgets ──────────────────────────────────────────────────────────


class RestartBudget:
    """Per-replica anti-flapping budget: sliding-window count plus a forced
    cooldown so a crash-looping engine cannot burn it in one burst."""

    def __init__(self, max_restarts: int = 3, window_s: float = 3600.0, cooldown_s: float = 30.0):
        self.max_restarts = max_restarts
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self._events: list[float] = []

    def try_acquire_state(self) -> str:
        """Return "acquired", "cooldown" or "exhausted".

        A cooldown rejection is pacing, not exhaustion: the caller keeps the
        replica ISOLATED and retries on the next polling round.
        """
        now = time.monotonic()
        self._events = [ts for ts in self._events if now - ts <= self.window_s]
        if self._events and now - self._events[-1] < self.cooldown_s:
            return "cooldown"
        if len(self._events) >= self.max_restarts:
            return "exhausted"
        self._events.append(now)
        return "acquired"


@dataclass
class EngineRecovery:
    """Bounded-replay budget for one ``generate()`` call. The deadline starts
    lazily at the first engine failure — the window exists to cover the rebuild."""

    timeout: float
    max_retries: int
    poll_interval_s: float
    retries: int = 0
    deadline: float | None = None

    def failed(self) -> None:
        """Count one engine failure; raises RuntimeError past the retry limit (stop-loss)."""
        if self.deadline is None:
            self.deadline = time.monotonic() + self.timeout
        self.retries += 1
        if self.retries > self.max_retries:
            raise RuntimeError(f"engine recovery gave up after {self.retries - 1} failed replays")

    def replay_backoff_s(self) -> float:
        """Wait before the next replay: one poll interval after the first failure, doubling per
        failed replay. The manager's poll is the load balancer's only writer, so a replay sent
        sooner would be routed back to the failed server (sticky session) and spend budget for
        nothing."""
        return self.poll_interval_s * 2 ** (self.retries - 1)

    def remaining(self) -> float:
        """Time left in the recovery window; TimeoutError once exhausted."""
        if self.deadline is None:
            return self.timeout
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("engine recovery window exhausted")
        return remaining


def make_engine_recovery(fault_tolerance_cfg: Any) -> EngineRecovery:
    """Request-path replay budget: replay count and poll interval from the
    fault-tolerance config, recovery window from the module's internal tunable."""
    return EngineRecovery(
        timeout=ENGINE_RECOVERY_TIMEOUT_S,
        max_retries=int(getattr(fault_tolerance_cfg, "max_request_replays", 3)),
        poll_interval_s=float(getattr(fault_tolerance_cfg, "probe_interval_s", 5.0)),
    )


# ── Engine-process identity and cleanup ───────────────────────────────────────


def verify_process_dead(pid: int, create_time: float) -> bool:
    """Whether the process identified by ``(pid, create_time)`` is dead.

    ``create_time`` pins the identity so a recycled PID cannot impersonate the
    original; a zombie counts as dead.
    """
    try:
        proc = psutil.Process(int(pid))
    except (psutil.NoSuchProcess, ValueError):
        return True
    try:
        if abs(proc.create_time() - float(create_time)) > 1e-6:
            return True  # PID was recycled; the original process is gone.
        return proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@ray.remote(num_cpus=0)
def _run_on_node_task(fn, *args):
    return fn(*args)


async def run_on_node(node_id: str, fn, *args, timeout: float):
    """Run ``fn(*args)`` once on ``node_id`` and return what it returns.

    The manager actor that hosts the supervisor can be scheduled on any node,
    so whatever has to observe a replica's node (its processes, its files, its
    mounts) runs on that node. The task takes no CPU, so it starts even when
    the node's CPUs are fully reserved by the replicas. The pin is hard: the
    task never runs on another node.

    The wait is bounded by ``timeout`` plus a fixed startup allowance
    (:data:`_NODE_TASK_STARTUP_ALLOWANCE_S`), because a fresh worker on the
    node first imports this module. A task that overruns is cancelled and the
    wait raises ``asyncio.TimeoutError``:
    one that has not started is dropped, one that is running ends when its
    current call returns. Nothing stays behind on the node.

    A node that is not in the cluster any more, never seen or gone since the
    replica was launched, makes Ray refuse the task with
    ``TaskUnschedulableError``; it is reported here as
    :class:`ReplicaRestartError` and the submitting process stays alive
    (checked on Ray 2.41 for a node that died, from a driver and from an
    actor, and on 2.60 for an unknown node id).
    """
    if not node_id:
        raise ReplicaRestartError("the node of the replica is unknown, so no task can be run on it")
    task = _run_on_node_task.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    ).remote(fn, *args)
    try:
        return await asyncio.wait_for(task, timeout=timeout + _NODE_TASK_STARTUP_ALLOWANCE_S)
    except ray.exceptions.TaskUnschedulableError as exc:
        raise ReplicaRestartError(f"cannot run a task on node {node_id}: it is not part of the Ray cluster") from exc
    except asyncio.TimeoutError:
        ray.cancel(task)
        raise


def unlink_stale_weight_transfer_sockets(replica_rank: int) -> None:
    """Remove the weight-transfer IPC sockets a previous server of ``replica_rank``
    left on this node.

    The path embeds the Ray job id, which does not protect against a
    same-job restart: a stale file makes the new receiver fail. Meant to run
    on the replica's node through :func:`run_on_node`, where the sockets were
    created.
    """
    # Imported here to keep this module free of the engine packages.
    from verl.workers.rollout.vllm.utils.weight_transfer_sockets import weight_transfer_socket_path

    job_id = ray.get_runtime_context().get_job_id()
    for path in glob.glob(weight_transfer_socket_path(job_id, replica_rank, "*")):
        try:
            os.remove(path)
        except OSError:
            logger.warning("failed to unlink stale IPC socket %s", path, exc_info=True)


async def confirm_process_dead(node_id: str, pid: int, create_time: float) -> None:
    """Wait until ``node_id`` no longer runs the process ``(pid, create_time)``.

    Ray can report an actor dead before its process has left the node, and the
    replacement is about to use the same devices. The process is inspected
    from its own node; the check is retried within a bounded window because
    the process may take a moment to exit, and a window that ends without a
    confirmation fails closed.
    """
    deadline = time.monotonic() + _PROCESS_DEATH_CONFIRM_WINDOW_S
    while True:
        try:
            dead = await run_on_node(node_id, verify_process_dead, pid, create_time, timeout=_NODE_PROBE_TIMEOUT_S)
            if dead:
                return
        except Exception as exc:
            logger.debug("process-death probe on node %s did not answer (pid=%s): %s", node_id, pid, exc)
        if time.monotonic() >= deadline:
            raise ReplicaRestartError(
                f"could not confirm that process {pid} left node {node_id} in time "
                f"(window {_PROCESS_DEATH_CONFIRM_WINDOW_S:g}s); refusing to relaunch"
            )
        await asyncio.sleep(1.0)


class EngineProcessAccounting:
    """Track — and verified-cleanup — the engine-owned child processes of one server actor (direct
    children minus the construction-time baseline, so pre-existing children are never touched).
    :meth:`shutdown_owned` is the verified cleanup ladder: bounded wait -> SIGTERM -> SIGKILL; any
    survivor raises, since it would fight its replacement for the same devices."""

    def __init__(self):
        self._pid = os.getpid()
        snapshot = self._snapshot_children()
        self._scan_failed = snapshot is None
        self._baseline: Optional[set[int]] = {child.pid for child in snapshot} if snapshot is not None else None
        self._owned: list[psutil.Process] = []

    def _snapshot_children(self) -> Optional[list[psutil.Process]]:
        try:
            return psutil.Process(self._pid).children(recursive=False)
        except psutil.Error:
            return None

    def record(self) -> list[psutil.Process]:
        """Refresh the owned set: current direct children minus the baseline."""
        if self._baseline is None:
            # Construction-time baseline scan failed: do not adopt unknown
            # pre-existing children into _owned; keep _scan_failed latched so
            # shutdown refuses to issue a witness.
            self._scan_failed = True
            return list(self._owned)
        snapshot = self._snapshot_children()
        if snapshot is None:
            self._scan_failed = True
            return list(self._owned)
        self._scan_failed = False
        current = {child.pid: child for child in snapshot}
        self._owned = [child for pid, child in current.items() if pid not in self._baseline]
        return list(self._owned)

    @staticmethod
    def _is_running_alive(proc: psutil.Process) -> bool:
        try:
            return proc.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def shutdown_owned(self, wait_s: float = 5.0, term_s: float = 2.0, kill_s: float = 2.0) -> None:
        """Bounded wait -> SIGTERM -> SIGKILL over the owned children; any
        survivor raises (the engine's own graceful shutdown is the caller's
        business and may fail without blocking this ladder)."""
        owned = [proc for proc in self._owned if self._is_running_alive(proc)]
        if owned:
            _, alive = psutil.wait_procs(owned, timeout=wait_s)
            if alive:
                for proc in alive:
                    try:
                        proc.terminate()
                    except psutil.NoSuchProcess:
                        pass
                _, alive = psutil.wait_procs(alive, timeout=term_s)
            if alive:
                for proc in alive:
                    try:
                        proc.kill()
                    except psutil.NoSuchProcess:
                        pass
                _, alive = psutil.wait_procs(alive, timeout=kill_s)

            survivors = [proc for proc in alive if self._is_running_alive(proc)]
            if survivors:
                raise ReplicaRestartError(
                    f"{len(survivors)} owned engine process(es) survived the cleanup ladder "
                    f"(pids={[p.pid for p in survivors]}); refusing to restart — a surviving "
                    "engine would contend with its replacement for the same devices"
                )
        if self._scan_failed:
            raise ReplicaRestartError("process enumeration failed during shutdown; child cleanup cannot be verified")


# ── Checkpoint cold start ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class WeightSourceOverride:
    """Checkpoint cold start: the replacement engine cold-loads this checkpoint HF export at
    startup and its version stamp is set to ``global_steps``. Rides the restart chain explicitly
    (``replica.restart(weight_source=...)`` -> ``launch_servers(weight_source=...)`` -> server
    constructor)."""

    model_path: str
    global_steps: Optional[int] = None


class CheckpointUnavailable(FileNotFoundError):
    """No checkpoint usable for a cold start under the given root."""


class CheckpointRootMissing(CheckpointUnavailable):
    """The checkpoint root does not exist where it was looked up.

    Raised when the lookup runs on a rollout node: either nothing has been
    saved yet, or the node does not see the directory the trainer saves to.
    """


def _hf_export_ready(hf_dir: str) -> bool:
    """An engine-cold-startable HF export: tokenizer files and a complete weight set.

    Completeness is the merger's own rule (``validate_hf_model_output``: a readable config, every
    indexed shard present and nonempty). An export with a missing or empty shard cannot be loaded,
    so it is no cold-start source: the replica defers to the next weight sync instead of spending a
    restart attempt on a load bound to fail."""
    if not os.path.isdir(hf_dir):
        return False
    names = os.listdir(hf_dir)
    if not any(name.endswith(".safetensors") for name in names):
        return False
    if not any(name.startswith("tokenizer") for name in names):
        return False
    try:
        validate_hf_model_output(hf_dir)
    except RuntimeError:
        return False
    return True


def _locate_cold_start_checkpoint(root: str) -> tuple[str, int]:
    """Locate the tracker-pointed checkpoint's HF export directory.

    ``latest_checkpointed_iteration.txt`` is the trainer's commit pointer (written last, after the
    save completes), so the tracked step is the cold-start candidate; the only other gate is an HF
    export an engine can boot from (Megatron (v2) nests it under ``model/huggingface``, FSDP writes
    ``huggingface`` directly). A torn tracker or half-written step raises — no scan, no fallback;
    the caller defers the replica to the next weight sync.

    Returns:
        ``(model_path, global_step)``: the HF export directory and its step number.

    Raises:
        CheckpointUnavailable: no usable cold-start source under ``root``.
    """
    if not root or not os.path.isdir(root):
        raise CheckpointRootMissing(f"checkpoint root does not exist or is not a directory: {root!r}")

    tracker = os.path.join(root, "latest_checkpointed_iteration.txt")
    tracked_step = None
    if os.path.isfile(tracker):
        try:
            with open(tracker) as f:
                tracked_step = int(f.read().strip())
        except (OSError, ValueError):
            logger.warning("unreadable tracker file %s; no checkpoint to cold start from", tracker)
    if tracked_step is None:
        raise CheckpointUnavailable(f"no readable tracker under {root!r}")

    step_dir = os.path.join(root, f"global_step_{tracked_step}", "actor")
    for hf_dir in (os.path.join(step_dir, "model", "huggingface"), os.path.join(step_dir, "huggingface")):
        if _hf_export_ready(hf_dir):
            return hf_dir, tracked_step
    raise CheckpointUnavailable(f"step {tracked_step} carries no engine-cold-startable HF export")


# ── Graceful removal (Level 2) ────────────────────────────────────────────────


@dataclass(frozen=True)
class MembershipView:
    """Partition of the supervised replicas by lifecycle phase, as sorted replica keys.

    ``serving`` is registered with the load balancer, ``draining`` is being gracefully
    removed, ``rebuilding`` covers fault recovery (ISOLATED, RESTARTING, COLD_START,
    VERIFYING), ``removed`` is deregistered and returned to the pool, and ``dead`` is the
    terminal fail-closed state.
    """

    serving: tuple[str, ...] = ()
    draining: tuple[str, ...] = ()
    rebuilding: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    dead: tuple[str, ...] = ()


@dataclass(frozen=True)
class DrainReceipt:
    """Outcome of one graceful-removal request for a replica.

    ``outcome`` is one of ``"drained"`` (in-flight requests finished within the drain
    budget, then the replica was torn down and REMOVED), ``"aborted"`` (the drain budget
    expired, the bounded abort cancelled what was left, and the replica was REMOVED),
    ``"removed"`` (passive removal after node loss, or an idempotent observation),
    ``"held"`` (a weight sync stayed in flight past the hold budget; the replica stays
    DRAINING and a later request or the end of that sync resumes), ``"pending"`` (the
    replica was rebuilding; the drain runs when the rebuild finishes), ``"dead"``
    (terminal), ``"not_found"`` (no supervised replica matched the key), or ``"failed"`` /
    ``"state_changed"`` (teardown failed fail-closed or the fault path took over).
    """

    replica_key: str
    state: Optional[ReplicaRuntimeState] = None
    operation_id: Optional[str] = None
    outcome: str = "drained"
    drained: bool = False
    aborted: bool = False
    pending: bool = False
    held: bool = False
    aborted_count: int = 0
    request_ids: tuple[str, ...] = ()
    server_results: tuple[Any, ...] = ()
    error: Optional[str] = None


@dataclass(frozen=True)
class _DrainRequest:
    """Parameters of one graceful-removal request, kept while its transition runs.

    ``deadline_s`` overrides the configured natural-drain budget for this request
    (``None`` uses ``graceful_removal.drain_timeout_s``).
    """

    operation_id: Optional[str] = None
    deadline_s: Optional[float] = None
    skip_node_local: bool = False


_GRACEFUL_REMOVAL_DEFAULTS = {
    "drain_timeout_s": 60.0,
    "abort_timeout_s": 10.0,
    "sync_hold_timeout_s": 600.0,
}


def _config_value(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a dataclass config, SimpleNamespace, OmegaConf node, or plain mapping."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        try:
            value = getattr(obj, name, default)
        except Exception:
            value = default
        if value is None:
            getter = getattr(obj, "get", None)
            if callable(getter):
                try:
                    value = getter(name, default)
                except Exception:
                    value = default
    return default if value is None else value


def _parse_abort_result(result: Any) -> tuple[int, tuple[str, ...], tuple[Any, ...]]:
    """Normalize the abort receipt of a replica into ``(aborted_count, request_ids, server_results)``."""
    if not result:
        return 0, (), ()
    if isinstance(result, Mapping):
        count = int(result.get("aborted_count", 0) or 0)
        request_ids = tuple(str(request_id) for request_id in (result.get("request_ids") or ()))
        server_results = tuple(result.get("server_results") or ())
        return count, request_ids, server_results
    if isinstance(result, (list, tuple)):
        count = sum(int(item.get("aborted_count", 0) or 0) for item in result if isinstance(item, Mapping))
        request_ids = tuple(
            str(request_id)
            for item in result
            if isinstance(item, Mapping)
            for request_id in (item.get("request_ids") or ())
        )
        return count, request_ids, tuple(result)
    return 0, (), ()


# ── Supervisor ────────────────────────────────────────────────────────────────


_SYNCABLE_STATES = (ReplicaRuntimeState.SERVING, ReplicaRuntimeState.COLD_START)


def _query_actor_state(handle) -> tuple[bool, Optional[dict]]:
    """Query an actor's state through Ray's state API.

    Returns ``(ok, state_dict)`` where ``ok=False`` means the state query itself
    raised an error (unavailable), distinct from ``(True, None)`` (not found).

    Every actor-state query of this module goes through here. The state API is an
    HTTP call to the head node's dashboard, and the rollout manager actor is not
    pinned to a node, so on more than one node the dashboard has to be reachable
    from every node (start the head with ``--dashboard-host=0.0.0.0``, as
    ``docs/start/multinode.rst`` does). Where it is not, detection still works: a
    failed query reads as unknown and the engine probe decides. A restart does
    not: it cannot confirm that the old actors are gone, and the replica goes DEAD.
    """
    try:
        from ray.experimental.state.api import get_actor

        return True, get_actor(handle._actor_id.hex())
    except Exception:
        return False, None


def _get_actor_state_dict(handle) -> Optional[dict]:
    """Actor state through Ray's state API (the ``_is_worker_alive`` pattern);
    ``None`` when the actor is not found or the query itself failed."""
    ok, state = _query_actor_state(handle)
    return state if ok else None


class ReplicaFaultSupervisor:
    """Detection + orchestration state machine owned by the actorized ``LLMServerManager``.

    The manager keeps its replicas in pools; this supervisor watches one of
    them and reaches everything through the manager: the pool's replicas
    (``supervised_replicas()``), the embedded load balancer, and the fencing
    state the weight sync reads back (``invalidate_group()`` /
    ``mark_fatal()``).

    The poll is the single detection path (no client-to-manager report channel) and the supervisor
    is the load balancer's only writer: the request path never removes a server, it spaces its
    replays by ``probe_interval_s`` instead. ``start()`` spawns the periodic polling task; recovery
    runs as on-demand asyncio tasks, so a restart never blocks the manager's other RPCs.
    """

    def __init__(
        self,
        manager: Any,
        config: Any,
        rollout_config: Any,
        model_config: Any = None,
        *,
        hybrid: bool = False,
        control_plane: Optional[InfraControlPlane] = None,
    ):
        self._ensure_logger_handler()
        self._manager = manager
        self._config = config
        self._rollout_config = rollout_config
        self._model_config = model_config
        self._hybrid = hybrid
        self._control_plane = control_plane if control_plane is not None else NoOpInfraControlPlane()
        self._states: dict[str, ReplicaRuntimeState] = {}
        self._node_view: Optional[NodeView] = None
        """GCS node table read in the current detection round (None when the query failed)."""
        self._node_records: dict[str, NodeFaultRecord] = {}
        """Node-level fault state by node id, persisted across rounds (see NodeFaultRecord)."""
        self._budgets: dict[str, RestartBudget] = {}
        self._failed_rounds: dict[str, int] = {}
        self._recovering: set[str] = set()
        self._recovery_tasks: set[asyncio.Task] = set()  # strong refs so rebuilds are not GC-ed
        self._incarnations: dict[str, int] = {}
        """Bumped whenever a recovery is scheduled for a replica: a probe that began before
        the bump answers about the incarnation that was replaced (see _probe_and_classify)."""
        self._poll_task: asyncio.Task | None = None
        self._last_issued_syncable_keys: set[str] | None = None
        self._synced_version: int | None = None
        """Version of the last weight sync that completed with a version stamp."""
        self._pending_promotions: dict[str, int] = {}
        """A COLD_START replica that was not promoted to a version it may hold, by key, with
        that version: the polling rounds retry it (see _promote)."""
        self._promoting: set[str] = set()
        self._drain_tasks: dict[str, asyncio.Task] = {}
        """In-flight graceful-removal task per replica key: one transition at a time."""
        self._pending_drains: dict[str, _DrainRequest] = {}
        """Drains requested while their replica was rebuilding, run when the rebuild settles."""
        self._drain_params: dict[str, _DrainRequest] = {}
        """Request parameters of a DRAINING replica, kept across a mid-sync hold for resumption."""
        self._drain_progress: dict[str, dict[str, Any]] = {}
        """Accumulated drain/abort receipt parts of a DRAINING replica, reused on resumption."""
        self._drain_receipts: dict[str, DrainReceipt] = {}
        """Final receipt per removed (or failed) replica, returned by idempotent re-requests."""
        self._sync_in_flight: bool = False
        """A weight sync is between its update-entry target probe and its completion notice."""
        self._sync_idle: asyncio.Event = asyncio.Event()
        self._sync_idle.set()

    def _replicas(self) -> list:
        """The replicas of the supervised pool, as the manager holds them now."""
        return list(self._manager.supervised_replicas() or [])

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def replica_key(replica) -> str:
        """The supervisor's key of a replica: its rank plus its name suffix."""
        return f"{replica.replica_rank}{getattr(replica, 'name_suffix', '') or ''}"

    _replica_key = replica_key
    """Internal alias kept for the supervisor's own call sites."""

    def _graceful_timeout(self, name: str) -> float:
        """One graceful-removal timeout from ``fault_tolerance.graceful_removal`` (with defaults)."""
        graceful = getattr(self._config, "graceful_removal", None)
        value = _config_value(graceful, name, _GRACEFUL_REMOVAL_DEFAULTS[name])
        try:
            return float(value)
        except (TypeError, ValueError):
            return _GRACEFUL_REMOVAL_DEFAULTS[name]

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Validate applicability, then start the periodic polling task on the
        manager actor's event loop (must be called from a coroutine context)."""
        self._validate_applicability()
        self._poll_task = asyncio.create_task(self._poll_loop())

    @staticmethod
    def _ensure_logger_handler() -> None:
        """Emit detection/recovery markers regardless of root-logger state:
        a dedicated stdout handler with propagation disabled, immune to
        later root-handler swaps. The root logger itself is left alone: the manager
        process's other loggers report as they do without fault tolerance."""
        if logger.handlers:
            return
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s:%(lineno)d] => %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    async def _poll_loop(self):
        interval = float(getattr(self._config, "probe_interval_s", 5.0))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.detect_faults()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Same discipline as every detection round: a broken round must
                # never take the supervisor (or the manager actor) down.
                logger.warning("fault detection round failed (non-fatal)", exc_info=True)

    # ── detection ─────────────────────────────────────────────────────────────

    async def detect_faults(self, *, proven_deaths_only: bool = False) -> None:
        """One polling round: probe every registered replica concurrently, classify the
        round's convictions at node level, and reconcile runtime states. Never raises: a
        broken detection channel must not break the sync or the actor.

        The GCS node table is read once per round (the node-death authority of the design):
        a node whose entry is not alive, or whose every supervised replica was convicted in
        this round while the view is not available, yields a node-level verdict recorded in
        ``_node_records`` (see :func:`classify_node_faults`). Node-level removal and
        relocation consume those verdicts; the per-replica recovery path of this milestone
        still runs for each conviction.

        A round with ``proven_deaths_only`` runs outside the polling cadence
        (the update-weights entry): it convicts a proven death at once and
        leaves an unproven failure to the periodic poll, so that two rounds
        seeing one failure never pass for the two polling rounds a conviction
        needs."""
        replicas = self._replicas()
        self._node_view = await self._refresh_node_view()
        confirmed = await asyncio.gather(
            *(self._probe_and_classify(replica, self._replica_key(replica), proven_deaths_only) for replica in replicas)
        )
        convictions = [item for item in confirmed if item is not None]
        node_ids = {self._replica_key(replica): getattr(replica, "server_node_id", None) for replica in replicas}
        verdicts = classify_node_faults(
            {key: evidence for _, key, evidence in convictions}, node_ids, node_view=self._node_view
        )
        for verdict in verdicts:
            self._record_node_verdict(verdict)
        self._reconcile_suspected_nodes(verdicts)
        for replica, key, evidence in convictions:
            self._on_confirmed(replica, key, evidence)

    async def _refresh_node_view(self) -> Optional[NodeView]:
        """Read the GCS node table once for this detection round.

        A failed read leaves the view unknown (``None``): node classification then falls
        back to the replicas convicted in the round, never to an assumed dead node."""
        try:
            records = await asyncio.to_thread(_query_ray_node_records)
            return NodeView.from_ray_records(records)
        except Exception:
            logger.warning(
                "Ray node-table query failed; node-level evidence falls back to convicted replicas", exc_info=True
            )
            return None

    def _record_node_verdict(self, verdict: NodeFaultVerdict) -> None:
        """Persist a node verdict; log the transition once, not on every round repeating it."""
        now = time.monotonic()
        previous = self._node_records.get(verdict.node_id)
        if previous is None or previous.state is not verdict.severity:
            logger.warning(
                "node %s classified %s (%s; replicas=%s)",
                verdict.node_id,
                verdict.severity.value,
                verdict.reason,
                ", ".join(verdict.replicas),
            )
            self._node_records[verdict.node_id] = NodeFaultRecord(
                state=verdict.severity, reason=verdict.reason, since=now, updated_at=now
            )
        else:
            previous.reason = verdict.reason
            previous.updated_at = now

    def _reconcile_suspected_nodes(self, verdicts: list[NodeFaultVerdict]) -> None:
        """A SUSPECTED node the GCS table now shows alive, and that raised no verdict this
        round, is healthy again (the transient signal cleared)."""
        if self._node_view is None:
            return
        judged = {verdict.node_id for verdict in verdicts}
        for node_id, record in self._node_records.items():
            if (
                record.state is NodeFaultState.SUSPECTED
                and node_id not in judged
                and self._node_view.is_alive(node_id) is True
            ):
                record.state = NodeFaultState.HEALTHY
                record.reason = "node_view_alive"
                record.updated_at = time.monotonic()

    async def _probe_replica(self, replica) -> Optional[FaultEvidence]:
        """One health pass: actor states from Ray's state API (authoritative) + engine probe."""
        node_id = getattr(replica, "server_node_id", None)
        actors = list(getattr(replica, "servers", []) or []) + list(getattr(replica, "workers", []) or [])
        for actor in actors:
            # Blocking state-API query — keep it off the manager actor's event loop.
            state_dict = await asyncio.to_thread(_get_actor_state_dict, actor)
            if state_dict is not None and state_dict.get("state") != "ALIVE":
                return FaultEvidence(source="actor_state", error_class="ActorGCSDead", node_id=node_id)
        try:
            await asyncio.wait_for(replica.check_health(), timeout=_HEALTH_PROBE_TIMEOUT_S)
        except asyncio.TimeoutError:
            return FaultEvidence(source="detect_faults", error_class="probe_timeout", node_id=node_id)
        except Exception as exc:
            inner = _unwrap_ray_exception(exc)
            return FaultEvidence(source="detect_faults", error_class=type(inner).__name__, node_id=node_id)
        return None

    async def _probe_and_classify(
        self, replica, key: str, proven_deaths_only: bool = False
    ) -> Optional[tuple[Any, str, FaultEvidence]]:
        """Probe one replica; return ``(replica, key, evidence)`` when this round convicts it.

        The conviction is returned rather than acted on here so the round can group the
        convictions by node first (see :func:`classify_node_faults`)."""
        if key in self._promoting:
            # A promotion retry is in flight; it owns the replica until it settles.
            return None
        state = self._states.get(key, ReplicaRuntimeState.SERVING)
        if state in (
            ReplicaRuntimeState.RESTARTING,
            ReplicaRuntimeState.VERIFYING,
            ReplicaRuntimeState.DRAINING,
            ReplicaRuntimeState.REMOVED,
            ReplicaRuntimeState.DEAD,
        ):
            # RESTARTING / VERIFYING are driven by their own recovery task; DRAINING owns
            # the replica's teardown; REMOVED and DEAD are terminal for this pool.
            return None
        if state == ReplicaRuntimeState.COLD_START and key in self._pending_drains:
            # A drain was requested while this replica was rebuilding; do not wait for a
            # promotion that would register it, remove it now.
            self._handoff_pending_drain(replica, key)
            return None
        if state == ReplicaRuntimeState.ISOLATED:
            # Conviction is irreversible in v1: once isolated (e.g. a restart deferred by the
            # anti-flap cooldown, or one that failed), retry recovery on the next regular poll
            # without requiring another failed probe.
            if proven_deaths_only or key in self._recovering:
                return None
            if key in self._pending_drains:
                # A drain arrived while the replica was isolated; the fault path has settled,
                # so the drain takes over instead of restarting a replica about to be removed.
                self._handoff_pending_drain(replica, key)
                return None
            return replica, key, FaultEvidence(
                source="detect_faults",
                error_class="deferred_recovery_retry",
                node_id=getattr(replica, "server_node_id", None),
            )
        # SERVING, or COLD_START awaiting promotion — if it died meanwhile,
        # the poll is the backstop that convicts it.
        incarnation = self._incarnations.get(key, 0)
        evidence = await self._probe_replica(replica)
        if self._incarnations.get(key, 0) != incarnation:
            # A recovery was scheduled while the probe ran: the evidence is about the
            # replica that was replaced and must not convict the replacement.
            return None
        if self._states.get(key, ReplicaRuntimeState.SERVING) not in (
            ReplicaRuntimeState.SERVING,
            ReplicaRuntimeState.COLD_START,
        ):
            return None
        if evidence is None:
            self._failed_rounds.pop(key, None)
            if (
                not proven_deaths_only
                and key in self._pending_promotions
                and self._states.get(key) == ReplicaRuntimeState.COLD_START
            ):
                self._schedule_promotion_retry(replica, key)
            return None
        if evidence.error_class not in _AUTHORITATIVE_DEATH_CLASSES:
            # Not a proven death: convict only if the next polling round fails too.
            if proven_deaths_only:
                return None
            rounds = self._failed_rounds.get(key, 0) + 1
            self._failed_rounds[key] = rounds
            if rounds < _CONVICTION_ROUNDS:
                logger.info(
                    "replica %s: probe failure %s (round %d of %d) — waiting for the next polling round",
                    key,
                    evidence.error_class,
                    rounds,
                    _CONVICTION_ROUNDS,
                )
                return None
        self._failed_rounds.pop(key, None)
        return replica, key, evidence

    # ── orchestration ─────────────────────────────────────────────────────────

    def _on_confirmed(self, replica, key: str, evidence: FaultEvidence) -> None:
        logger.warning(
            "replica %s confirmed dead (source=%s, error=%s, node=%s) — scheduling recovery",
            key,
            evidence.source,
            evidence.error_class,
            evidence.node_id,
        )
        self._states[key] = ReplicaRuntimeState.ISOLATED
        self._pending_promotions.pop(key, None)  # whatever it held is gone with its engine
        self._schedule_recovery(replica, key, evidence)

    def _schedule_recovery(self, replica, key: str, evidence: FaultEvidence) -> None:
        if key in self._recovering:
            logger.info("recovery already in flight for replica %s", key)
            return
        self._recovering.add(key)
        self._incarnations[key] = self._incarnations.get(key, 0) + 1
        task = asyncio.create_task(self._recover_replica(replica, key, evidence))
        self._recovery_tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            self._recovering.discard(key)
            self._recovery_tasks.discard(finished)

        task.add_done_callback(_done)

    async def _recover_replica(self, replica, key: str, evidence: FaultEvidence) -> None:
        try:
            await self._handle_confirmed_fault(replica, key, evidence)
        except Exception:
            logger.exception("recovery pipeline failed for replica %s; staying ISOLATED", key)
            self._states[key] = ReplicaRuntimeState.ISOLATED

    async def _handle_confirmed_fault(self, replica, key: str, evidence: FaultEvidence) -> None:
        """ISOLATED -> (budget) -> restart -> weight-source pick -> VERIFYING -> SERVING/DEAD.

        With a checkpoint weight source the rebuilt replica cold-loads it, stamps the version,
        verifies and re-registers at once, trailing the trainer by at most the save interval.
        Without one it lands on COLD_START: the next weight sync installs its weights and the
        sync-succeeded notification finishes recovery."""
        # Fences before any budget decision: the dead replica leaves the LB and
        # the next sync rebuilds under a new group name (also holds on DEAD).
        await self._isolate(replica, key)
        self._manager.invalidate_group()
        if self._pending_drains.get(key) is not None:
            # A drain was requested while this recovery was being set up: remove the replica
            # instead of restarting it, and let the drain own it from here on.
            if self._handoff_pending_drain(replica, key):
                logger.info("replica %s isolated with a drain pending; removing instead of restarting", key)
            return

        budget = self._budgets.get(key)
        if budget is None:
            budget = RestartBudget(max_restarts=int(getattr(self._config, "max_restarts", 3)))
            self._budgets[key] = budget
        verdict = budget.try_acquire_state()
        if verdict == "exhausted":
            logger.error("restart budget exhausted for replica %s — going DEAD", key)
            self._states[key] = ReplicaRuntimeState.DEAD
            self._forget_drain(key)
            self._check_all_dead()
            return
        if verdict == "cooldown":
            # Pin the state: a direct caller may reach this branch without a
            # prior ISOLATED conviction.
            self._states[key] = ReplicaRuntimeState.ISOLATED
            logger.info(
                "restart for replica %s deferred by the anti-flap cooldown; staying ISOLATED (retry on next poll)",
                key,
            )
            return

        self._states[key] = ReplicaRuntimeState.RESTARTING
        override = await self._plan_weight_source(replica)
        try:
            await replica.restart(weight_source=override)
        except ReplicaTeardownError:
            logger.exception("teardown verification failed for replica %s — going DEAD", key)
            self._states[key] = ReplicaRuntimeState.DEAD
            self._forget_drain(key)
            self._check_all_dead()
            return
        except Exception:
            logger.exception("restart failed for replica %s; staying ISOLATED (retry on next polling round)", key)
            self._states[key] = ReplicaRuntimeState.ISOLATED
            return

        if override is None:
            self._states[key] = ReplicaRuntimeState.COLD_START
            if self._handoff_pending_drain(replica, key):
                logger.info("replica %s finished rebuilding into a pending drain", key)
                return
            # Deferred weight sync: wait for the next weight sync; its
            # completion notification (weight_sync_succeeded) finishes recovery.
            logger.warning(
                "replica %s relaunched without a checkpoint weight source (deferred to the next weight sync)", key
            )
            return

        # A failure here falls back to the deferred-weight-sync semantics: the
        # rebuild is up, so stranding it ISOLATED would fence a healthy
        # replica forever; as COLD_START a polling round retries the promotion
        # and otherwise the next sync finishes recovery.
        self._states[key] = ReplicaRuntimeState.VERIFYING
        try:
            new_server = replica.servers[0]
            await asyncio.wait_for(
                new_server.set_global_steps.remote(override.global_steps), timeout=_HEALTH_PROBE_TIMEOUT_S
            )
        except Exception:
            logger.exception(
                "could not stamp replica %s with its checkpoint version; deferring to the next weight sync", key
            )
            self._states[key] = ReplicaRuntimeState.COLD_START
            if self._handoff_pending_drain(replica, key):
                logger.info("replica %s finished rebuilding into a pending drain", key)
                return
            return
        if await self._promote(replica, key, override.global_steps):
            logger.info("replica %s recovered via checkpoint cold start at version %s", key, override.global_steps)
            await self._refresh_metrics()

    async def _refresh_metrics(self) -> None:
        """A restarted replica reports its metrics under a new address: point the
        metrics targets at the pool again. Recovery is complete at this point, so
        a failed refresh is logged instead of raised."""
        try:
            await asyncio.wait_for(self._manager.refresh_pool_metrics(), timeout=_METRICS_REFRESH_TIMEOUT_S)
        except Exception:
            logger.warning("could not refresh the metrics targets after a recovery", exc_info=True)

    async def weight_sync_succeeded(self, global_steps: Optional[int] = None) -> None:
        """A weight sync installing ``global_steps`` completed: promote every COLD_START replica that
        now reports exactly that version (verified, then re-registered).

        The version check keeps out replicas the sync did not cover — one that landed on
        COLD_START while a sync was already in flight, or one a failed checkpoint cold start left
        stamped with an older version. Without a version nothing is promoted; a failed promotion
        returns the replica to COLD_START, to be retried by the polling rounds."""
        # Clear the in-flight marker before anything else: a drain holding on this sync
        # has to resume even when the notification carries no version stamp.
        self._sync_in_flight = False
        self._sync_idle.set()
        if global_steps is None:
            logger.info(
                "weight sync without a version stamp completed; COLD_START replicas wait for the next versioned sync"
            )
            return
        self._synced_version = global_steps
        promoted = False
        for replica in self._replicas():
            key = self._replica_key(replica)
            if key in self._promoting:
                # A retry in flight is left to finish; it passes on the version recorded above. It
                # may be a stale one that found this version already installed and dropped its
                # pending entry: queue it again, or nothing would promote the replica before the
                # next sync. A retry that then succeeds clears the entry itself.
                if self._states.get(key) == ReplicaRuntimeState.COLD_START:
                    self._pending_promotions[key] = global_steps
                continue
            if self._states.get(key) != ReplicaRuntimeState.COLD_START:
                continue
            self._states[key] = ReplicaRuntimeState.VERIFYING
            promoted = await self._promote(replica, key, global_steps) or promoted
        if promoted:
            await self._refresh_metrics()

    def _remove_from_load_balancer(self, replica) -> None:
        """LB CAS fence of the replica's request endpoints, then sync the pool registry.

        The balancer is embedded in the manager actor (the supervisor's host), so these
        are in-process calls — no cross-actor RPC. ``remove_server_if_current`` is
        ABA-safe: an endpoint re-bound to a replacement server is left in place."""
        lb = self._manager.global_load_balancer
        for address, handle in replica.get_request_server_endpoints():
            if address is None:
                continue
            try:
                lb.remove_server_if_current(address, handle)
            except Exception:
                logger.warning("CAS removal unavailable; falling back to remove_servers", exc_info=True)
                try:
                    lb.remove_servers([address])
                except Exception:
                    logger.warning("remove_servers fallback failed (non-fatal)", exc_info=True)
        self._manager.refresh_pool_registry()

    async def _isolate(self, replica, key: str) -> None:
        """LB CAS fence + best-effort abort of the dead replica."""
        self._remove_from_load_balancer(replica)
        try:
            await asyncio.wait_for(replica.abort_all_requests(reject_request=True), timeout=PROBE_TIMEOUT_S)
        except Exception:
            # Expected when the actor is already gone — best-effort by design.
            logger.debug("best-effort abort on dead replica %s failed (expected)", key, exc_info=True)

    async def _plan_weight_source(self, replica) -> Optional[WeightSourceOverride]:
        """Locate a checkpoint for a cold start; on any miss defer the
        replica to the next weight sync. The result rides the restart chain
        explicitly (``replica.restart(weight_source=...)``).

        The checkpoint is looked up from the replica's node, because that is
        where the rebuilt engine loads it from: a directory the node cannot
        read is no cold-start source, whatever the manager's node sees."""
        if str(getattr(self._config, "weight_source", "checkpoint")) != "checkpoint":
            return None
        trainer_cfg = getattr(getattr(self._manager, "config", None), "trainer", None)
        checkpoint_dir = getattr(trainer_cfg, "default_local_dir", None)
        if not checkpoint_dir:
            logger.warning(
                "no checkpoint root for the cold start (trainer.default_local_dir unset) "
                "— deferring to the next weight sync"
            )
            return None
        node_id = replica.server_node_id

        try:
            model_path, global_steps = await run_on_node(
                node_id, _locate_cold_start_checkpoint, str(checkpoint_dir), timeout=_LOCATE_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            logger.warning(
                "checkpoint locate on node %s did not finish within its bound of %ss (plus the node-task "
                "startup allowance) — deferring to the next weight sync",
                node_id,
                _LOCATE_TIMEOUT_S,
            )
            return None
        except CheckpointRootMissing:
            logger.warning(
                "checkpoint cold start unavailable on node %s: no checkpoint directory at %s — deferring to "
                "the next weight sync. Either no checkpoint has been saved yet, or the directory is not "
                "visible from that node; with rollout replicas on several nodes it has to be on storage "
                "shared with every rollout node (see rollout.fault_tolerance.weight_source)",
                node_id,
                checkpoint_dir,
            )
            return None
        except Exception as exc:
            logger.warning(
                "checkpoint cold start unavailable on node %s (%s: %s) — deferring to the next weight sync",
                node_id,
                type(exc).__name__,
                exc,
            )
            return None
        logger.info("checkpoint cold start from %s (version %s)", model_path, global_steps)
        return WeightSourceOverride(model_path=model_path, global_steps=global_steps)

    async def _promote(self, replica, key: str, version: int) -> bool:
        """Register a COLD_START replica that holds ``version`` and answers; it is SERVING
        then, and COLD_START again otherwise.

        The version check keeps out replicas the sync did not cover — one that landed on
        COLD_START while a sync was already in flight, or one a failed checkpoint cold start
        left stamped with an older version: they wait for the sync that installs their version
        and are not retried. A replica that may hold ``version`` but failed its check is
        retried: with a single replica the trainer cannot reach the next sync, so the next
        sync's notification is no retry. The polling rounds re-run this for it
        (``_retry_promotion``). A version read that differs but is the last completed sync's
        also passes: a sync can complete while a retry of the previous version is in flight.
        The health check is repeated here although a polling round has just probed the
        replica: the retry is its own task and registers on this result. A probe can convict
        the replica while these checks run (a retry keeps it COLD_START): nothing is registered
        or reset then, its recovery takes over."""
        self._pending_promotions[key] = version
        # A conviction schedules a replacement and drops the pending entry: from then on the
        # replica's state and routing are the recovery's to set, whatever these checks yield.
        incarnation = self._incarnations.get(key, 0)

        def convicted() -> bool:
            return self._incarnations.get(key, 0) != incarnation

        try:
            server = replica.servers[0]
            actual = await asyncio.wait_for(server.get_global_steps.remote(), timeout=_HEALTH_PROBE_TIMEOUT_S)
            if actual != version and actual != self._synced_version:
                if not convicted():
                    self._pending_promotions.pop(key, None)
                    logger.info("replica %s holds version %s, not %s: it waits for its own sync", key, actual, version)
                    self._states[key] = ReplicaRuntimeState.COLD_START
                    if self._handoff_pending_drain(replica, key):
                        logger.info("replica %s waits for a sync with a drain pending; draining instead", key)
                return False
            await asyncio.wait_for(replica.check_health(), timeout=_HEALTH_PROBE_TIMEOUT_S)
            if convicted():
                return False  # an answer from before the conviction registers nothing
            if self._pending_drains.get(key) is not None:
                # A drain arrived while this replica was rebuilding. It passed the
                # verification gate with no traffic yet, so take it out instead of
                # registering it (a registration would have to be undone right away).
                self._pending_promotions.pop(key, None)
                if self._handoff_pending_drain(replica, key):
                    logger.info("replica %s verified with a drain pending; draining instead of registering", key)
                return False
            await self._register(replica, key)
        except Exception as exc:
            if not convicted():
                logger.warning(
                    "replica %s not promoted to version %s (%s: %s); a polling round retries",
                    key,
                    version,
                    type(exc).__name__,
                    exc,
                )
                self._states[key] = ReplicaRuntimeState.COLD_START
                if self._handoff_pending_drain(replica, key):
                    logger.info("replica %s failed verification with a drain pending; draining instead", key)
            return False
        self._pending_promotions.pop(key, None)
        logger.info("replica %s recovered at version %s (verified, registered)", key, actual)
        return True

    def _schedule_promotion_retry(self, replica, key: str) -> None:
        """One promotion retry at a time per replica. The replica stays COLD_START while it
        runs."""
        self._promoting.add(key)
        task = asyncio.create_task(self._retry_promotion(replica, key))
        self._recovery_tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            self._promoting.discard(key)
            self._recovery_tasks.discard(finished)

        task.add_done_callback(_done)

    async def _retry_promotion(self, replica, key: str) -> None:
        version = self._pending_promotions.get(key)
        if version is not None and await self._promote(replica, key, version):
            # Refreshed in a task of its own: the retry ends once the promotion settles, so that
            # a slow refresh does not keep the probes off the replica (they skip one in _promoting).
            metrics = asyncio.create_task(self._refresh_metrics())
            self._recovery_tasks.add(metrics)
            metrics.add_done_callback(self._recovery_tasks.discard)

    async def _register(self, replica, key: str) -> None:
        """Re-register with the LB — strictly the last step of recovery.
        In-process calls into the embedded balancer (same actor)."""
        endpoints = dict(endpoint for endpoint in replica.get_request_server_endpoints() if endpoint[0] is not None)
        if not endpoints:
            # The replica has no server (a restart reset it meanwhile); registering it would route
            # requests to nothing.
            raise ReplicaRestartError(f"replica {key} has no server to register")
        lb = self._manager.global_load_balancer
        lb.add_servers(endpoints)
        lb.clear_sticky_cache()
        self._states[key] = ReplicaRuntimeState.SERVING
        self._manager.refresh_pool_registry()

    # ── graceful removal (Level 2) ────────────────────────────────────────────

    def _forget_drain(self, key: str) -> None:
        """Drop the drain bookkeeping of a replica that reached DEAD: the fault path
        owns it from then on, so a pending request can no longer remove it."""
        self._pending_drains.pop(key, None)
        self._drain_params.pop(key, None)
        self._drain_progress.pop(key, None)
        self._drain_receipts.pop(key, None)

    def _handoff_pending_drain(self, replica, key: str) -> bool:
        """Turn a drain that was requested while the replica was rebuilding into a
        DRAINING transition now that the rebuild has settled (or failed to verify).

        Called after a rebuild finishes and before a promotion registers the replica:
        the pending request replaces registration, so the rebuilt engine goes from
        the verification gate straight into the drain's teardown."""
        request = self._pending_drains.pop(key, None)
        if request is None:
            return False
        self._states[key] = ReplicaRuntimeState.DRAINING
        self._drain_params[key] = request
        self._drain_progress.pop(key, None)
        self._drain_receipts.pop(key, None)
        self._schedule_drain(replica, key, request)
        return True

    def _schedule_drain(self, replica, key: str, request: _DrainRequest) -> asyncio.Task:
        """One drain transition at a time per replica: a second request awaits the
        task already in flight instead of starting a competing transition."""
        existing = self._drain_tasks.get(key)
        if existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(self._run_drain_task(replica, key, request))
        self._drain_tasks[key] = task

        def _done(finished: asyncio.Task) -> None:
            if self._drain_tasks.get(key) is finished:
                self._drain_tasks.pop(key, None)
            if not finished.cancelled():
                error = finished.exception()
                if error is not None:
                    logger.warning(
                        "drain task for replica %s raised",
                        key,
                        exc_info=(type(error), error, error.__traceback__),
                    )

        task.add_done_callback(_done)
        return task

    async def _run_drain_task(self, replica, key: str, request: _DrainRequest) -> DrainReceipt:
        """Run one drain transition; any failure keeps the replica fenced in DRAINING
        (fail-closed) and is reported as a ``failed`` receipt."""
        incarnation = self._incarnations.get(key, 0)
        try:
            return await self._drain_replica(replica, key, request, incarnation)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("graceful removal of replica %s failed", key)
            progress = self._drain_progress.get(key, {})
            state = self._states.get(key)
            receipt = self._build_receipt(
                key,
                request,
                state=state,
                outcome="failed",
                progress=progress,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._drain_receipts[key] = receipt
            return receipt

    def _drain_still_owned(self, key: str, incarnation: int) -> bool:
        """Whether the drain still owns the replica: DRAINING and not re-incarnated by
        a recovery that took the replica over (the fault path always wins)."""
        return (
            self._states.get(key, ReplicaRuntimeState.SERVING) is ReplicaRuntimeState.DRAINING
            and self._incarnations.get(key, 0) == incarnation
        )

    def _build_receipt(
        self,
        key: str,
        request: _DrainRequest,
        *,
        state: Optional[ReplicaRuntimeState],
        outcome: str,
        progress: Optional[Mapping[str, Any]] = None,
        operation_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> DrainReceipt:
        progress = progress or {}
        operation_id = operation_id or progress.get("operation_id") or request.operation_id
        return DrainReceipt(
            replica_key=key,
            state=state,
            operation_id=operation_id,
            outcome=outcome,
            drained=bool(progress.get("drained", False)),
            aborted=bool(progress.get("aborted_path", False)),
            pending=outcome == "pending",
            held=outcome == "held",
            aborted_count=int(progress.get("aborted_count", 0) or 0),
            request_ids=tuple(progress.get("request_ids", ()) or ()),
            server_results=tuple(progress.get("server_results", ()) or ()),
            error=error if error is not None else progress.get("error"),
        )

    def _finish_state_changed(
        self, key: str, request: _DrainRequest, progress: Mapping[str, Any]
    ) -> DrainReceipt:
        """The replica left DRAINING while the transition was in flight (the fault
        path took over): report it, drop this transition's progress, tear nothing down."""
        state = self._states.get(key)
        self._drain_progress.pop(key, None)
        self._drain_params.pop(key, None)
        return self._build_receipt(key, request, state=state, outcome="state_changed", progress=progress)

    def _drain_timeout(self, request: _DrainRequest) -> float:
        if request.deadline_s is not None:
            return float(request.deadline_s)
        return self._graceful_timeout("drain_timeout_s")

    def _resume_drain_request(self, key: str, request: _DrainRequest) -> _DrainRequest:
        """Merge a new request into the parameters of a held drain (the first operation
        id wins; a later deadline or skip flag can still tighten the resume)."""
        stored = self._drain_params.get(key)
        if stored is None:
            merged = request
        else:
            merged = _DrainRequest(
                operation_id=stored.operation_id or request.operation_id,
                deadline_s=request.deadline_s if request.deadline_s is not None else stored.deadline_s,
                skip_node_local=stored.skip_node_local or request.skip_node_local,
            )
        self._drain_params[key] = merged
        return merged

    async def _drain_replica(
        self, replica, key: str, request: _DrainRequest, incarnation: int
    ) -> DrainReceipt:
        """The four steps of graceful removal, resumable after a mid-sync hold.

        1. LB CAS removal: stop new requests, leave in-flight requests running.
        2. Bounded ``drain_requests``; on timeout (or error) abort-only
           ``abort_all_requests`` with a receipt of what was cancelled.
        3. Leave the weight-sync set and hold while a weight sync is in flight.
        4. Verified teardown + release of owned placement groups -> REMOVED.

        Each completed step is recorded in ``_drain_progress`` so a drain that was
        held waiting for a weight sync resumes at the teardown once the sync ends
        (or on a later request), never repeating the drain/abort accounting."""
        progress = self._drain_progress.setdefault(key, {})
        progress["operation_id"] = progress.get("operation_id") or request.operation_id or uuid.uuid4().hex
        if not self._drain_still_owned(key, incarnation):
            return self._finish_state_changed(key, request, progress)

        # Step 1: stop routing new requests to the replica (ABA-safe, in-process LB).
        if not progress.get("lb_removed"):
            self._remove_from_load_balancer(replica)
            progress["lb_removed"] = True

        # Step 2: let in-flight requests finish within the drain budget, then abort
        # what is left (abort_only: admission is irrelevant, the replica left the LB).
        if not progress.get("drain_done"):
            drain_timeout_s = self._drain_timeout(request)
            try:
                await asyncio.wait_for(replica.drain_requests(), timeout=drain_timeout_s)
                progress["drained"] = True
            except asyncio.TimeoutError:
                logger.warning(
                    "replica %s did not finish its in-flight requests within %.1fs; aborting them",
                    key,
                    drain_timeout_s,
                )
                progress["drained"] = False
            except Exception:
                logger.warning("drain_requests failed on replica %s; aborting its requests", key, exc_info=True)
                progress["drained"] = False
            progress["drain_done"] = True
            if not self._drain_still_owned(key, incarnation):
                return self._finish_state_changed(key, request, progress)
        if not progress["drained"] and not progress.get("abort_done"):
            progress["aborted_path"] = True
            abort_timeout_s = self._graceful_timeout("abort_timeout_s")
            try:
                result = await asyncio.wait_for(
                    replica.abort_all_requests(reject_request=True, abort_only=True),
                    timeout=abort_timeout_s,
                )
                aborted_count, request_ids, server_results = _parse_abort_result(result)
                progress["aborted_count"] = aborted_count
                progress["request_ids"] = request_ids
                progress["server_results"] = server_results
                if aborted_count:
                    logger.warning(
                        "replica %s: aborted %d in-flight request(s) after the drain budget expired",
                        key,
                        aborted_count,
                    )
            except asyncio.TimeoutError:
                progress["error"] = f"abort_all_requests timed out after {abort_timeout_s}s"
                logger.warning("abort_all_requests on replica %s timed out after %.1fs", key, abort_timeout_s)
            except Exception as exc:
                progress["error"] = f"abort_all_requests failed: {type(exc).__name__}: {exc}"
                # The replica may already be gone; the teardown ladder decides fail-closed.
                logger.warning("abort_all_requests failed on replica %s", key, exc_info=True)
            progress["abort_done"] = True
            if not self._drain_still_owned(key, incarnation):
                return self._finish_state_changed(key, request, progress)

        # Step 3: the replica is DRAINING, so it is no longer syncable; compare the
        # issued membership to re-fence the weight-sync group (generation bump).
        if not progress.get("sync_notified"):
            self.syncable_replicas()
            progress["sync_notified"] = True

        # Mid-sync hold: never tear down an engine that is receiving weights.
        if self._sync_in_flight:
            sync_hold_timeout_s = self._graceful_timeout("sync_hold_timeout_s")
            deadline = time.monotonic() + sync_hold_timeout_s
            while self._sync_in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(self._sync_idle.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
            if not self._drain_still_owned(key, incarnation):
                return self._finish_state_changed(key, request, progress)
            if self._sync_in_flight:
                logger.warning(
                    "replica %s held in DRAINING: a weight sync is still in flight after %.1fs",
                    key,
                    sync_hold_timeout_s,
                )
                return self._build_receipt(
                    key, request, state=ReplicaRuntimeState.DRAINING, outcome="held", progress=progress
                )

        # Step 4: verified teardown and resource release; fail-closed on any failure.
        if not self._drain_still_owned(key, incarnation):
            return self._finish_state_changed(key, request, progress)
        try:
            await replica.teardown(skip_node_local=request.skip_node_local)
        except Exception as exc:
            logger.exception("teardown failed for replica %s; keeping it DRAINING (fail-closed)", key)
            receipt = self._build_receipt(
                key,
                request,
                state=ReplicaRuntimeState.DRAINING,
                outcome="failed",
                progress=progress,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._drain_receipts[key] = receipt
            return receipt

        self._states[key] = ReplicaRuntimeState.REMOVED
        self._manager.refresh_pool_registry()
        outcome = "drained" if progress.get("drained") else "aborted"
        receipt = self._build_receipt(
            key, request, state=ReplicaRuntimeState.REMOVED, outcome=outcome, progress=progress
        )
        self._drain_receipts[key] = receipt
        self._drain_progress.pop(key, None)
        self._drain_params.pop(key, None)
        logger.info(
            "replica %s gracefully removed (outcome=%s, aborted_count=%d)", key, outcome, receipt.aborted_count
        )
        return receipt

    async def _drain_one(self, key: str, replica, request: _DrainRequest) -> DrainReceipt:
        """Idempotent entry of one replica: route by its current state."""
        if replica is None:
            return DrainReceipt(replica_key=key, outcome="not_found", operation_id=request.operation_id)
        state = self._state_of(replica)
        if state is ReplicaRuntimeState.DEAD:
            return DrainReceipt(
                replica_key=key, state=state, operation_id=request.operation_id, outcome="dead"
            )
        if state is ReplicaRuntimeState.REMOVED:
            return self._drain_receipts.get(key) or DrainReceipt(
                replica_key=key, state=state, operation_id=request.operation_id, outcome="removed"
            )
        if state is ReplicaRuntimeState.DRAINING:
            task = self._drain_tasks.get(key)
            if task is not None and not task.done():
                return await asyncio.shield(task)
            # Held or failed before: resume from the recorded progress.
            merged = self._resume_drain_request(key, request)
            task = self._schedule_drain(replica, key, merged)
            return await asyncio.shield(task)
        if state in (
            ReplicaRuntimeState.ISOLATED,
            ReplicaRuntimeState.RESTARTING,
            ReplicaRuntimeState.VERIFYING,
        ):
            if state is ReplicaRuntimeState.ISOLATED and key not in self._recovering:
                # The fault path already settled (or was deferred): take the replica over
                # now instead of waiting for the next polling round.
                self._pending_drains.setdefault(key, request)
                self._handoff_pending_drain(replica, key)
                task = self._drain_tasks.get(key)
                if task is not None:
                    return await asyncio.shield(task)
            pending = self._pending_drains.get(key)
            if pending is None:
                pending = request
                self._pending_drains[key] = pending
            return DrainReceipt(
                replica_key=key,
                state=state,
                operation_id=pending.operation_id,
                outcome="pending",
                pending=True,
            )
        # SERVING or COLD_START: enter DRAINING and run the transition.
        self._states[key] = ReplicaRuntimeState.DRAINING
        self._drain_params[key] = request
        self._drain_progress.pop(key, None)
        self._drain_receipts.pop(key, None)
        task = self._schedule_drain(replica, key, request)
        return await asyncio.shield(task)

    async def request_drain(
        self,
        replica_keys: Optional[Iterable[str]] = None,
        *,
        node_ids: Optional[Iterable[str]] = None,
        deadline_s: Optional[float] = None,
        operation_id: Optional[str] = None,
        skip_node_local: bool = False,
    ) -> list[DrainReceipt]:
        """Gracefully remove supervised replicas (Level 2), idempotently.

        Targets are the given replica keys and/or the replicas on the given node ids;
        with neither, every supervised replica. Each matched replica yields one
        receipt (a requested key that matches no supervised replica yields
        ``outcome="not_found"``). A replica already DRAINING joins the transition in
        flight, REMOVED/DEAD return their state, and a replica that is rebuilding
        records a pending drain that takes effect when the rebuild settles instead of
        registering it. The drain steps are the four of the design: LB CAS removal,
        bounded drain/abort with a receipt, removal from the weight sync with a
        mid-sync hold, and verified teardown with resource release."""
        replicas = self._replicas()
        by_key = {self._replica_key(replica): replica for replica in replicas}
        selected: list[str] = []
        if replica_keys is None and node_ids is None:
            selected = list(by_key)
        else:
            if replica_keys is not None:
                selected.extend(str(key) for key in replica_keys)
            if node_ids is not None:
                wanted_nodes = {str(node_id) for node_id in node_ids if node_id}
                for key, replica in by_key.items():
                    if getattr(replica, "server_node_id", None) in wanted_nodes and key not in selected:
                        selected.append(key)
        deduped = list(dict.fromkeys(selected))
        request = _DrainRequest(operation_id=operation_id, deadline_s=deadline_s, skip_node_local=skip_node_local)
        receipts = await asyncio.gather(
            *(self._drain_one(key, by_key.get(key), request) for key in deduped)
        )
        return list(receipts)

    async def notify_node_drain(
        self,
        node_ids: Iterable[str],
        *,
        deadline_s: Optional[float] = None,
        operation_id: Optional[str] = None,
        skip_node_local: bool = False,
    ) -> list[DrainReceipt]:
        """Node-level entry: fan ``request_drain`` out to every supervised replica on
        ``node_ids`` (a planned node removal, or passive removal of a lost node with
        ``skip_node_local=True``). Unknown nodes yield no receipts."""
        node_id_set = {str(node_id) for node_id in node_ids if node_id}
        if not node_id_set:
            return []
        return await self.request_drain(
            node_ids=node_id_set,
            deadline_s=deadline_s,
            operation_id=operation_id,
            skip_node_local=skip_node_local,
        )

    def _check_all_dead(self) -> None:
        replica_keys = {self._replica_key(r) for r in self._replicas()}
        removed_keys = {k for k, s in self._states.items() if s is ReplicaRuntimeState.REMOVED}
        dead_keys = {k for k, s in self._states.items() if s is ReplicaRuntimeState.DEAD}
        # REMOVED replicas were intentionally removed: a pool whose remaining
        # replicas are all DEAD is fatal, but a pool that is only REMOVED is not.
        live_keys = replica_keys - removed_keys
        if live_keys and dead_keys >= live_keys:
            message = "all rollout replicas are DEAD"
            logger.critical(message)
            # Fatal lives on the manager (the membership authority); the
            # pulled snapshot propagates it and the next update_weights
            # fails closed.
            self._manager.mark_fatal(message)

    # ── membership authority ──────────────────────────────────────────────────

    def register_member(self, replica) -> str:
        """Admit a replica that joined the supervised pool after the pool was created
        (elastic scale out).

        The replica starts COLD_START: it is syncable, so the next weight update
        installs the current weights on it, and it only enters the load balancer
        through the promotion gate (``_promote`` -> ``_register``) once that sync
        completed and the replica verified holding the synced version. Stale per-key
        state is dropped first; ranks are never reused, but a fresh member must not
        inherit an earlier member's receipts or restart budget.
        """
        key = self.replica_key(replica)
        self._forget_member_state(key)
        self._states[key] = ReplicaRuntimeState.COLD_START
        return key

    def forget_member(self, replica) -> str:
        """Drop every per-key lifecycle entry of a replica that left the supervised
        pool (elastic scale in, after the graceful removal completed and the manager
        removed it from the pool).

        Called only for replicas already REMOVED: an intentional removal carries no
        recovery state to keep, and a stale key would resurface if the supervisor
        ever looked it up again. Fencing the weight-sync group generation is the
        manager's call (``invalidate_group``).
        """
        key = self.replica_key(replica)
        self._forget_member_state(key)
        return key

    def _forget_member_state(self, key: str) -> None:
        """Drop all per-key lifecycle state of a replica key (registration / removal)."""
        self._states.pop(key, None)
        self._pending_drains.pop(key, None)
        self._drain_params.pop(key, None)
        self._drain_progress.pop(key, None)
        self._drain_receipts.pop(key, None)
        self._pending_promotions.pop(key, None)
        self._budgets.pop(key, None)
        self._failed_rounds.pop(key, None)
        self._incarnations.pop(key, None)
        self._recovering.discard(key)

    def _state_of(self, replica) -> ReplicaRuntimeState:
        return self._states.get(self._replica_key(replica), ReplicaRuntimeState.SERVING)

    def is_serving(self, replica) -> bool:
        """Whether the replica is registered with the load balancer."""
        return self._state_of(replica) is ReplicaRuntimeState.SERVING

    def is_syncable(self, replica) -> bool:
        """Whether a weight update has to reach the replica: it is serving, or it is
        rebuilt and waits for the update to install its weights."""
        return self._state_of(replica) in _SYNCABLE_STATES

    def is_draining(self, replica) -> bool:
        """Whether the replica is in the middle of graceful removal."""
        return self._state_of(replica) is ReplicaRuntimeState.DRAINING

    def is_removed(self, replica) -> bool:
        """Whether the replica has been gracefully removed from the pool."""
        return self._state_of(replica) is ReplicaRuntimeState.REMOVED

    def get_membership(self) -> MembershipView:
        """Sorted replica keys of the supervised pool by lifecycle phase."""
        phases = ("serving", "draining", "rebuilding", "removed", "dead")
        buckets: dict[str, list[str]] = {name: [] for name in phases}
        for replica in self._replicas():
            key = self._replica_key(replica)
            state = self._state_of(replica)
            if state is ReplicaRuntimeState.SERVING:
                buckets["serving"].append(key)
            elif state is ReplicaRuntimeState.DRAINING:
                buckets["draining"].append(key)
            elif state is ReplicaRuntimeState.REMOVED:
                buckets["removed"].append(key)
            elif state is ReplicaRuntimeState.DEAD:
                buckets["dead"].append(key)
            else:
                buckets["rebuilding"].append(key)
        return MembershipView(**{name: tuple(sorted(keys)) for name, keys in buckets.items()})

    def syncable_replicas(self) -> list:
        """The replicas the next weight sync has to reach: those in SERVING or
        COLD_START. Every other replica is fenced out of the weight-sync group.

        Any change of the set re-fences the group: a replica joining or
        leaving changes the next sync's world_size/ranks, and the survivors'
        cached fenced group (same fence value, stale layout) would trip the
        engines' idempotent-reuse asserts and stall the fresh worker's group
        rendezvous. A conviction raises the generation itself, but only after
        its own awaited steps, so the set is compared here as well, at the
        only point it is issued."""
        replicas = [replica for replica in self._replicas() if self.is_syncable(replica)]
        syncable_keys = {self._replica_key(replica) for replica in replicas}
        if self._last_issued_syncable_keys is not None and syncable_keys != self._last_issued_syncable_keys:
            generation = self._manager.invalidate_group()
            logger.info("membership change re-fenced: weight-sync group generation -> %s", generation)
        self._last_issued_syncable_keys = syncable_keys
        return replicas

    async def probe_syncable_replicas(self) -> list:
        """Fresh membership for the ``update_weights`` entry: run one
        detection round now (bounded), then return the syncable replicas.

        The periodic poll's view can be up to ``probe_interval_s`` stale: a
        replica that died inside that window would otherwise enter the sync
        group as SERVING and stall the transfer until the backend's own
        timeout fails it. One fresh round convicts a proven death here, so
        the survivors sync without waiting for the rebuild (which rejoins at
        the following sync); an unproven failure stays with the periodic poll.
        A round that overruns or raises falls back to the last replica states.

        This call is the update's entry: from here until ``weight_sync_succeeded``
        the supervisor knows a weight sync is in flight, so a graceful removal
        arriving mid-sync holds instead of tearing down a replica that is receiving
        weights."""
        self._sync_in_flight = True
        self._sync_idle.clear()
        try:
            await asyncio.wait_for(self.detect_faults(proven_deaths_only=True), timeout=_ENTRY_ROUND_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                "update_weights-entry detection round did not finish within %.0fs; using the last replica states",
                _ENTRY_ROUND_TIMEOUT_S,
            )
        except Exception:
            logger.warning("update_weights-entry detection round failed (non-fatal)", exc_info=True)
        return self.syncable_replicas()

    # ── applicability gate ────────────────────────────────────────────────────

    def _validate_applicability(self) -> None:
        """Fail-loud applicability gate."""
        self.validate_applicability(self._rollout_config, self._model_config, hybrid=self._hybrid)

    @staticmethod
    def validate_applicability(rollout_cfg: Any, model_cfg: Any = None, *, hybrid: bool = False) -> None:
        """Fail-loud applicability gate for ``rollout.fault_tolerance``: a pure config
        check with no supervisor state, so ``LLMServerManager`` runs it before
        it launches the engines of a pool and :meth:`ReplicaFaultSupervisor.start`
        re-runs it unchanged.

        Args:
            rollout_cfg: ``actor_rollout_ref.rollout``.
            model_cfg: ``actor_rollout_ref.model``.
            hybrid: the manager also holds a hybrid pool, whose replicas
                share GPUs with the training workers; replica restart is only
                implemented for standalone replicas.
        """
        if hybrid:
            raise NotImplementedError(
                "rollout.fault_tolerance requires standalone rollout replicas: colocated/hybrid rollout "
                "(trainer.v1.trainer_mode=sync|colocate_async, or separate_async with "
                "hybrid_rollout.enable_switch=True) is not supported; use trainer.v1.trainer_mode=separate_async "
                "with hybrid_rollout.enable_switch=False"
            )
        disaggregation = getattr(rollout_cfg, "disaggregation", None)
        if disaggregation is not None and getattr(disaggregation, "enabled", False):
            raise NotImplementedError("rollout.fault_tolerance is not supported with PD disaggregation")
        rollout_name = str(getattr(rollout_cfg, "name", ""))
        if rollout_name != "vllm":
            # restart needs the server-side FT contract (check_health /
            # shutdown / receipt-aware generate) — only vllm ships it.
            raise NotImplementedError(f"rollout.fault_tolerance does not support rollout.name={rollout_name!r} yet")
        replica_world_size = (
            int(getattr(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
            * int(getattr(rollout_cfg, "data_parallel_size", 1) or 1)
            * int(getattr(rollout_cfg, "pipeline_model_parallel_size", 1) or 1)
        )
        gpus_per_node = int(getattr(rollout_cfg, "n_gpus_per_node", 1) or 0)
        if replica_world_size > gpus_per_node:
            # restart() tears down and relaunches one single-node replica; a replica
            # that spans nodes needs a coordinated restart of every node's part.
            raise NotImplementedError(
                "rollout.fault_tolerance requires single-node rollout replicas: tensor_model_parallel_size * "
                f"data_parallel_size * pipeline_model_parallel_size (= {replica_world_size}) must not exceed "
                f"rollout.n_gpus_per_node (= {gpus_per_node}). The replicas themselves may be spread over any "
                "number of nodes (rollout.nnodes)."
            )
        lora_cfg = getattr(model_cfg, "lora", None)
        nested_lora_rank = getattr(lora_cfg, "get", lambda *_: None)("rank", None)
        lora_rank = int(nested_lora_rank or getattr(model_cfg, "lora_rank", 0) or 0)
        lora_merged = bool(getattr(lora_cfg, "get", lambda *_: False)("merge", False))
        if lora_rank > 0 and not lora_merged:
            raise NotImplementedError(
                "rollout.fault_tolerance requires merged full weights (unmerged LoRA is not supported)"
            )
        engine_cfg = getattr(rollout_cfg, "checkpoint_engine", None)
        backend = str(getattr(engine_cfg, "backend", "") or "")
        from verl.checkpoint_engine.base import CheckpointEngineRegistry

        if backend in FT_UNSUPPORTED_BACKENDS:
            # An update under fault tolerance has to reach a changed set of replicas. Every other
            # engine is admitted as it is: only nccl (the name the hccl engine registers under on
            # Ascend) is fault-injection verified.
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: "
                f"{FT_UNSUPPORTED_BACKENDS[backend]}"
            )
        from verl.utils.misc.import_utils import import_external_libs

        # Whatever class sits behind the name is looked up only after a plugin module had its
        # chance to register, as the manager and the workers arrange before their own lookups.
        import_external_libs(getattr(engine_cfg, "custom_backend_module", None) or None)
        engine_cls = CheckpointEngineRegistry.get(backend)
        if getattr(engine_cls, "is_vllm_native", False):
            # The vLLM-native transfer path bypasses the fenced weight sync
            # (no completion notification, so a rebuilt replica is never
            # promoted back into service).
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support the vLLM-native weight-transfer backends yet "
                f"(checkpoint_engine.backend={backend})"
            )
        # An engine asks for the fencing generation with needs_group_generation, and the manager
        # sends it from the first build after the membership changed. An engine that
        # asks without a way to take it, or takes it without asking, would show that only there.
        parameters = inspect.signature(engine_cls.init_process_group).parameters
        takes_generation = "group_generation" in parameters
        takes_any_keyword = any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())
        needs_generation = bool(getattr(engine_cls, "needs_group_generation", False))
        if needs_generation and not (takes_generation or takes_any_keyword):
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: it asks "
                "for the fencing generation (needs_group_generation) but its init_process_group takes none"
            )
        if takes_generation and not needs_generation:
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: its "
                "init_process_group takes group_generation but it does not set needs_group_generation"
            )
        vllm_engine_kwargs = getattr(getattr(rollout_cfg, "engine_kwargs", None), "get", lambda *_: None)("vllm") or {}
        underscore_executor = vllm_engine_kwargs.get("distributed_executor_backend")
        dashed_executor = vllm_engine_kwargs.get("distributed-executor-backend")
        if underscore_executor is not None and dashed_executor is not None and underscore_executor != dashed_executor:
            raise ValueError(
                "conflicting engine_kwargs.vllm keys: "
                f"distributed_executor_backend={underscore_executor!r} vs "
                f"distributed-executor-backend={dashed_executor!r}"
            )
        executor_backend = dashed_executor if dashed_executor is not None else underscore_executor
        transfer_backend = (vllm_engine_kwargs.get("weight_transfer_config") or {}).get("backend")
        # The verified shutdown only accounts for the 'mp' engine process tree;
        # sharded_rdt forces the 'ray' executor.
        if executor_backend not in (None, "mp") or transfer_backend == "sharded_rdt":
            raise NotImplementedError(
                "rollout.fault_tolerance requires the vLLM 'mp' executor: leave engine_kwargs.vllm."
                "distributed_executor_backend unset or 'mp' (sharded_rdt forces 'ray')"
            )
        # ``enabled`` is a property of the dataclass config and is absent on the Hydra DictConfig the
        # manager receives at runtime: read the fields it is derived from.
        quantization = getattr(rollout_cfg, "quantization", None)
        # vLLM also takes the method from engine_kwargs.vllm.quantization; a quantization the
        # HF model config declares itself is not seen here.
        quantized = bool(vllm_engine_kwargs.get("quantization")) or (
            quantization is not None
            and any(getattr(quantization, field, None) for field in ("linear", "moe", "config_file"))
        )
        if quantized:
            raise NotImplementedError(
                "rollout.fault_tolerance does not support quantized rollout (refit × HF cold start unverified)"
            )
        fault_tolerance_cfg = getattr(rollout_cfg, "fault_tolerance", None)
        if fault_tolerance_cfg is not None and getattr(fault_tolerance_cfg, "enabled", False):
            probe_interval_s = float(getattr(fault_tolerance_cfg, "probe_interval_s", 5.0))
            if not (math.isfinite(probe_interval_s) and probe_interval_s > 0):
                raise ValueError("rollout.fault_tolerance.probe_interval_s must be a finite number of seconds > 0")
            weight_source = str(getattr(fault_tolerance_cfg, "weight_source", "checkpoint"))
            if weight_source not in ("checkpoint", "next_weight_sync"):
                raise ValueError(
                    f"rollout.fault_tolerance.weight_source must be 'checkpoint' or 'next_weight_sync', "
                    f"got {weight_source!r}"
                )
            graceful = getattr(fault_tolerance_cfg, "graceful_removal", None)
            if graceful is not None:
                for name in ("drain_timeout_s", "abort_timeout_s", "sync_hold_timeout_s"):
                    value = _config_value(graceful, name, _GRACEFUL_REMOVAL_DEFAULTS[name])
                    try:
                        seconds = float(value)
                    except (TypeError, ValueError):
                        seconds = float("nan")
                    if not (math.isfinite(seconds) and seconds > 0):
                        raise ValueError(
                            f"rollout.fault_tolerance.graceful_removal.{name} must be a finite number of seconds > 0"
                        )

    # ── observability ─────────────────────────────────────────────────────────

    def get_state(self, replica_key: str) -> ReplicaRuntimeState:
        return self._states.get(replica_key, ReplicaRuntimeState.SERVING)

    def get_node_state(self, node_id: Optional[str]) -> NodeFaultState:
        """The persisted node fault state of ``node_id`` (HEALTHY when never classified)."""
        record = self._node_records.get(node_id) if node_id else None
        return record.state if record is not None else NodeFaultState.HEALTHY

    def get_node_record(self, node_id: Optional[str]) -> Optional[NodeFaultRecord]:
        """The persisted node fault record (state, reason, timestamps), or ``None``."""
        return self._node_records.get(node_id) if node_id else None


async def probe_generation(engine: Any, *, paused: bool) -> None:
    """Generation-readiness probe behind the server's ``check_health``: asks the engine whether it
    can still run the model (vLLM >= 0.35: ``check_health_generate``, which includes the liveness
    check), so an engine that is alive but wedged is reported instead of passing the liveness-only
    check forever.

    Engines without the call (older vLLM) are silently liveness-only, and so is a server whose
    generation is paused: a weight sync pauses the engine on purpose. A probe that could not run
    the model at all (``probe_failed``) is logged, not raised: it also covers platforms without
    the forward probe, where a restart can never help, while a hang surfaces as ``probe_timeout``.
    """
    generate_probe = getattr(engine, "check_health_generate", None)
    if generate_probe is None or paused:
        return
    try:
        await generate_probe(_GENERATE_PROBE_TIMEOUT_S)
    except Exception as exc:
        if getattr(exc, "reason", None) != "probe_failed":
            raise
        _warn_inconclusive_probe(str(exc))


@functools.lru_cache(maxsize=4)
def _warn_inconclusive_probe(detail: str) -> None:
    logger.warning("generation-readiness probe could not run the model (%s); treated as inconclusive", detail)
