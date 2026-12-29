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
"""Thin, optional control-plane contract for node-level rollout fault tolerance.

This module is a local shim of the ``InfraControlPlane`` contract proposed in
verl PR #9612 (``verl/experimental/infra/contracts.py``). That PR is not part of the
rollout fault-tolerance baseline yet, so rollout fault tolerance keeps the same names
and semantics here and imports the upstream contract once it lands. Nothing here has to
be configured for rollout fault tolerance to work: :class:`NoOpInfraControlPlane` is the
default and does no I/O.

The boundary the contract draws, which callers must keep:

- The control plane restores machine capacity after verl has verified the cleanup of
  the old allocation. Allocation cleanup stays in verl; the provider does not decide
  which replicas exist or where traffic goes.
- A successful recovery (``REPAIRED`` / ``REPLACED``) does not activate traffic. The
  rollout side still walks its own verification gate before re-registering a replica.
- An intentional scale-down is not a machine recovery: it must not call
  :meth:`InfraControlPlane.recover_machine`.
- Recovery is idempotent by operation id. Retrying a recovery replays the same
  :class:`OperationContext`; ``get_recovery_status`` returning ``None`` does not prove
  that the operation did not run, so a caller must never open a new operation because
  of it.
"""

import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable


class NodeEventType(str, Enum):
    """Why the platform is reporting a node event.

    The rollout side acts on the known kinds and lets an unknown kind pass through
    untouched (a provider may add one before this enum does).
    """

    DRAIN = "drain"
    """Planned removal: the node is still healthy, drain its replicas in order."""
    PREEMPTED = "preempted"
    """Capacity has already been reclaimed under the job."""
    NOT_READY = "not_ready"
    """Readiness lost; may be transient, so it is a soft signal until it persists."""


class MachineState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class RecoveryStrategy(str, Enum):
    AUTO = "auto"
    REPAIR = "repair"
    REPLACE = "replace"


class RecoveryState(str, Enum):
    PENDING = "pending"
    REPAIRED = "repaired"
    REPLACED = "replaced"
    FAILED = "failed"
    REFUSED = "refused"
    UNKNOWN = "unknown"


class InfraControlPlaneError(RuntimeError):
    """Base class for control-plane contract errors."""


class NodeEventGap(InfraControlPlaneError):
    """The event stream missed events; the caller must reconcile against platform state."""


class StaleMachine(InfraControlPlaneError):
    """The node record no longer names the worker the operation was granted for."""


class UnknownOutcome(InfraControlPlaneError):
    """The outcome of a recovery call is unknown; retry with the same operation id."""


@dataclass(frozen=True)
class MachineCapacity:
    """Capacity a recovered machine offers, in the provider's own profile terms."""

    profile: str
    device_count: int


@dataclass(frozen=True)
class OperationContext:
    """Idempotency key of one recovery request: resending it replays the operation."""

    operation_id: str
    submitted_at: Optional[float] = None


@dataclass(frozen=True)
class NodeEvent:
    """One platform event about a node, in the shape the provider reports it."""

    node_id: str
    event_type: NodeEventType | str
    """A :class:`NodeEventType` value, or the provider's raw kind passed through."""
    observed_at: float
    deadline_unix_s: Optional[float] = None
    """For ``DRAIN``: when the drain has to be finished by, if the platform sets one."""
    detail: str = ""


@dataclass(frozen=True)
class MachineHealth:
    """A point-in-time health report for one machine; ``valid_until`` bounds its age.

    ``query_machine_health`` returns the enum plus timestamps. A report that is expired,
    or whose state is ``UNKNOWN`` / ``NOT`` ``HEALTHY``, is not evidence of a healthy
    node: only a fresh ``HEALTHY`` report is.
    """

    state: MachineState
    observed_at: float
    valid_until: float
    detail: str = ""
    capacity: Optional[MachineCapacity] = None

    def is_healthy(self, *, now: Optional[float] = None) -> bool:
        """Whether this report still proves the machine healthy at ``now``."""
        now = time.time() if now is None else now
        return self.state is MachineState.HEALTHY and now <= self.valid_until

    def is_fresh(self, *, now: Optional[float] = None) -> bool:
        """Whether the report is within its validity window at ``now``."""
        now = time.time() if now is None else now
        return now <= self.valid_until


@dataclass(frozen=True)
class RecoveryOperation:
    """The state of one machine recovery, keyed by :attr:`operation_id`."""

    operation_id: str
    state: RecoveryState
    strategy: RecoveryStrategy = RecoveryStrategy.AUTO
    machine_id: Optional[str] = None
    result_capacity: Optional[MachineCapacity] = None
    retry_after_s: Optional[float] = None
    """When ``state`` is ``PENDING``: the backoff the provider asks the caller to honor."""
    detail: str = ""


@runtime_checkable
class InfraControlPlane(Protocol):
    """Optional provider contract for node events, machine health and recovery.

    Every method is async and bounded by its caller: the rollout supervisor never blocks
    its event loop on a control-plane call.
    """

    def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, Any]], *, timeout_s: float = 30.0
    ) -> AsyncIterator[NodeEvent]:
        """Stream node events for the given Ray node records (an async iterator)."""
        ...

    async def query_machine_health(
        self, ray_node_record: Mapping[str, Any], *, timeout_s: float = 30.0
    ) -> MachineHealth:
        """Query the current health of the machine behind one Ray node record."""
        ...

    async def recover_machine(
        self,
        ray_node_record: Mapping[str, Any],
        operation: OperationContext,
        *,
        strategy: RecoveryStrategy = RecoveryStrategy.AUTO,
        timeout_s: float = 30.0,
    ) -> RecoveryOperation:
        """Ask the provider to restore the machine's capacity.

        The request carries the idempotency key in ``operation``; retrying it replays the
        same operation. A provider that cannot take the request says so with
        ``RecoveryState.REFUSED`` or ``FAILED``, never by leaving the caller to guess.
        """
        ...

    async def get_recovery_status(self, operation_id: str) -> Optional[RecoveryOperation]:
        """Current state of a previously submitted operation, or ``None`` if unknown.

        ``None`` does not mean the operation never ran. A caller that already submitted
        ``operation_id`` must reconcile with the same id rather than open a new one.
        """
        ...


class NoOpInfraControlPlane:
    """The default provider: no I/O, no state, and no recovery.

    It is a valid :class:`InfraControlPlane` whose health answer is ``UNKNOWN``, whose
    event stream is empty and whose recovery request is refused as
    ``provider_not_configured``. Rollout fault tolerance then falls back to its own
    Ray-only node evidence and recovery path.
    """

    async def subscribe_node_events(
        self, ray_node_records: Sequence[Mapping[str, Any]] = (), *, timeout_s: float = 30.0
    ) -> AsyncIterator[NodeEvent]:
        for event in ():
            yield event

    async def query_machine_health(
        self, ray_node_record: Mapping[str, Any], *, timeout_s: float = 30.0
    ) -> MachineHealth:
        now = time.time()
        return MachineHealth(
            state=MachineState.UNKNOWN,
            observed_at=now,
            valid_until=now,
            detail="provider_not_configured",
        )

    async def recover_machine(
        self,
        ray_node_record: Mapping[str, Any],
        operation: OperationContext,
        *,
        strategy: RecoveryStrategy = RecoveryStrategy.AUTO,
        timeout_s: float = 30.0,
    ) -> RecoveryOperation:
        return RecoveryOperation(
            operation_id=operation.operation_id,
            state=RecoveryState.REFUSED,
            strategy=strategy,
            detail="provider_not_configured",
        )

    async def get_recovery_status(self, operation_id: str) -> Optional[RecoveryOperation]:
        return None
