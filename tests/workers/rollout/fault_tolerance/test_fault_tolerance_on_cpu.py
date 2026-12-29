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

"""CPU tests for the rollout-side fault tolerance (verl/workers/rollout/).

Long-term guards only: the owned-process identity probe and cleanup ladder,
the engine failure receipt, the replica restart relaunch, its shutdown witness and its
fail-closed refusal, ABA-safe load-balancer updates, the polling round's conviction rules, the
supervisor's recovery and promotion retry (with its fence against a mid-flight conviction), its
terminal and startup-gate rules, the generation-readiness probe, and the client replay bounds.
"""

import asyncio
import json
import time
from types import SimpleNamespace

import psutil
import pytest
import ray

import verl.checkpoint_engine.base as base_mod
import verl.workers.rollout.fault_tolerance as ft_module
import verl.workers.rollout.replica as replica_module
from verl.workers.rollout.fault_tolerance import (
    EngineProcessAccounting,
    FaultEvidence,
    NodeFaultState,
    NodeFaultVerdict,
    NodeView,
    ReplicaFaultSupervisor,
    ReplicaRestartError,
    ReplicaRuntimeState,
    RestartBudget,
    WeightSourceOverride,
    classify_node_faults,
    verify_process_dead,
)
from verl.workers.rollout.infra_control_plane import (
    InfraControlPlane,
    MachineState,
    NoOpInfraControlPlane,
    OperationContext,
    RecoveryState,
    RecoveryStrategy,
)
from verl.workers.rollout.llm_server import LLMServerClient, LLMServerManager
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput
from verl.workers.rollout.router import GlobalRequestLoadBalancer


def _spawn_child(lifetime: int = 300) -> psutil.Popen:
    return psutil.Popen(["sleep", str(lifetime)])


def test_process_identity_probe_and_owned_cleanup_ladder():
    child = _spawn_child()
    pid, create_time = child.pid, child.create_time()
    assert not verify_process_dead(pid, create_time)  # a live process is never dead
    assert verify_process_dead(pid, create_time + 999.0)  # recycled pid: the identity is gone
    child.kill()
    child.wait()
    assert verify_process_dead(pid, create_time)

    accounting = EngineProcessAccounting()
    children = [_spawn_child() for _ in range(2)]
    accounting.record()
    identities = [(c.pid, c.create_time()) for c in children]
    accounting.shutdown_owned(wait_s=1.0, term_s=1.0, kill_s=1.0)
    for owned_pid, owned_ct in identities:
        assert verify_process_dead(owned_pid, owned_ct)


def _fake_rollout_config(tp=1):
    return SimpleNamespace(
        tensor_model_parallel_size=tp,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        prefix_cache_namespace=None,
    )


@ray.remote
class _FakeServerActor:
    async def shutdown(self):
        proc = psutil.Process()
        return proc.pid, proc.create_time()

    async def check_health(self):
        return None


@ray.remote
class _FakeWorkerActor:
    pass


class _RespawningWorkerGroup:
    """Stands in for RayWorkerGroup: hands out the next batch of fake checkpoint-engine workers."""

    spawn_calls: list[dict] = []

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        type(self).spawn_calls.append(dict(kwargs))
        self.workers = [_FakeWorkerActor.remote(), _FakeWorkerActor.remote()]


class _FakeReplica(RolloutReplica):
    """Minimal concrete replica: records the relaunch instead of starting engines."""

    def __init__(self, **kwargs):
        super().__init__(config=_fake_rollout_config(), model_config=SimpleNamespace(), **kwargs)
        self.relaunch_calls: list[dict] = []

    async def launch_servers(self, weight_source=None):
        self.relaunch_calls.append({"weight_source": weight_source})
        self.servers = [_FakeServerActor.remote()]
        self._server_handle = self.servers[0]
        self._server_address = f"fake-{self.replica_rank}"
        self.server_node_id = ray.get_runtime_context().get_node_id()


@pytest.fixture()
def replica():
    ray.init(ignore_reinit_error=True)
    instance = _FakeReplica(replica_rank=0, gpus_per_node=2)
    instance.rollout_mode = RolloutMode.STANDALONE
    instance.resource_pool = SimpleNamespace(pgs=["pool-pg"])
    instance.workers = [_FakeWorkerActor.remote() for _ in range(2)]
    instance.servers = [_FakeServerActor.remote()]
    instance.server_node_id = ray.get_runtime_context().get_node_id()
    return instance


@pytest.fixture()
def master_lookup(monkeypatch):
    """The lookup of the pool's master address, answered without Ray."""

    def resolved(**kwargs):
        future = asyncio.get_running_loop().create_future()
        future.set_result(("master", 29500))
        return future

    monkeypatch.setattr(
        replica_module,
        "get_master_addr_port",
        SimpleNamespace(options=lambda **options: SimpleNamespace(remote=resolved)),
    )


def test_restart_replaces_workers_and_servers(replica, master_lookup, monkeypatch):
    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    old_workers = list(replica.workers)
    old_server = replica.servers[0]

    asyncio.run(replica.restart())

    assert replica.relaunch_calls == [{"weight_source": None}]
    assert replica.workers != old_workers
    assert replica.servers != [old_server]
    assert replica._restart_in_progress is False
    assert _RespawningWorkerGroup.spawn_calls[-1]["name_prefix"] == "rollout_standalone_0"
    respawn = _RespawningWorkerGroup.spawn_calls[-1]
    assert (respawn["master_addr"], respawn["master_port"]) == ("master", 29500)

    # The weight source rides restart -> launch_servers (checkpoint cold start).
    override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
    asyncio.run(replica.restart(weight_source=override))
    assert replica.relaunch_calls[-1] == {"weight_source": override}


def test_restart_fails_when_the_server_shutdown_is_refused(replica, master_lookup, monkeypatch):
    """Fail-closed: a shutdown() that raises (the cleanup ladder refused: an engine process
    survived it) fails the restart; the old server stays registered for the retry, the workers
    are not killed and nothing relaunches."""

    @ray.remote
    class _RefusingServerActor:
        async def shutdown(self):
            raise ReplicaRestartError("owned engine process survived the cleanup ladder")

        async def check_health(self):
            return None

    monkeypatch.setattr(replica_module, "RayWorkerGroup", _RespawningWorkerGroup)
    server = _RefusingServerActor.remote()
    replica.servers = [server]
    old_workers = list(replica.workers)
    spawns = len(_RespawningWorkerGroup.spawn_calls)

    with pytest.raises(ReplicaRestartError, match="survived the cleanup ladder"):
        asyncio.run(replica.restart())

    assert replica.servers == [] and replica.workers == old_workers
    assert ray.get(server.check_health.remote(), timeout=30) is None
    assert replica.relaunch_calls == []
    assert len(_RespawningWorkerGroup.spawn_calls) == spawns
    assert replica._restart_in_progress is False


def test_restart_refuses_when_server_process_survives(replica, monkeypatch):
    """Fail-closed: the shutdown() identity never dies -> no relaunch."""
    monkeypatch.setattr(ft_module, "_PROCESS_DEATH_CONFIRM_WINDOW_S", 2.0)

    @ray.remote
    class _IdentityActor:
        def identity(self):
            proc = psutil.Process()
            return proc.pid, proc.create_time()

    @ray.remote
    class _UndyingServerActor:
        def __init__(self, foreign_identity):
            self._foreign_identity = foreign_identity  # a live foreign process

        async def shutdown(self):
            return self._foreign_identity

    buddy = _IdentityActor.remote()
    foreign = ray.get(buddy.identity.remote())
    replica.servers = [_UndyingServerActor.remote(foreign)]

    async def must_not_relaunch():
        raise AssertionError("relaunch must not happen after a failed witness")

    replica.launch_servers = must_not_relaunch
    with pytest.raises(ReplicaRestartError, match="could not be confirmed dead"):
        asyncio.run(replica.restart())
    assert replica.servers == []  # no half-registered state survives a failed restart


def test_plan_weight_source_locates_the_checkpoint_on_the_replica_node(tmp_path, monkeypatch):
    ray.init(ignore_reinit_error=True)
    node_id = ray.get_runtime_context().get_node_id()
    # Record where each lookup is sent: on a one-node cluster the manager's node and the
    # replica's node are the same, so only the request tells them apart.
    asked = []
    run = ft_module.run_on_node

    async def _recording_run_on_node(node_id, fn, *args, timeout):
        asked.append((node_id, fn))
        return await run(node_id, fn, *args, timeout=timeout)

    monkeypatch.setattr(ft_module, "run_on_node", _recording_run_on_node)
    manager = SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None)))
    supervisor = ReplicaFaultSupervisor(
        manager,
        SimpleNamespace(weight_source="checkpoint"),
        rollout_config=SimpleNamespace(),
        model_config=SimpleNamespace(),
    )
    replica = SimpleNamespace(server_node_id=node_id)

    # No checkpoint root configured: defer to the next weight sync.
    assert asyncio.run(supervisor._plan_weight_source(replica)) is None

    # A root the replica's node cannot see: defer to the next weight sync.
    manager.config.trainer.default_local_dir = str(tmp_path / "missing")
    assert asyncio.run(supervisor._plan_weight_source(replica)) is None

    # A committed checkpoint: cold start from its sharded HF export.
    root = tmp_path / "ckpt"
    export = root / "global_step_3" / "actor" / "huggingface"
    export.mkdir(parents=True)
    (root / "latest_checkpointed_iteration.txt").write_text("3")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    weight_map = {"a": shards[0], "b": shards[1]}
    (export / "config.json").write_text("{}")
    (export / "tokenizer.json").write_text("{}")
    (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for name in shards:
        (export / name).write_text("weights")
    manager.config.trainer.default_local_dir = str(root)
    assert asyncio.run(supervisor._plan_weight_source(replica)) == WeightSourceOverride(
        model_path=str(export), global_steps=3
    )
    # Two lookups were sent, each to the replica's node.
    assert asked == [(node_id, ft_module._locate_cold_start_checkpoint)] * 2

    # An indexed shard that is empty or missing makes the export unloadable: defer to the next
    # weight sync instead of spending a restart attempt on it.
    shard = export / shards[1]
    shard.write_text("")
    assert asyncio.run(supervisor._plan_weight_source(replica)) is None
    shard.unlink()
    assert asyncio.run(supervisor._plan_weight_source(replica)) is None


@pytest.fixture(scope="module")
def ray_ctx():
    ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


@ray.remote
class _DummyServer:
    def ping(self):
        return "pong"


def _make_lb(servers: dict) -> "ray.actor.ActorHandle":
    return ray.remote(GlobalRequestLoadBalancer).remote(servers=servers)


def test_remove_server_if_current_rejects_foreign_handle(ray_ctx):
    old_server, replacement = _DummyServer.remote(), _DummyServer.remote()
    lb = _make_lb({"s1": replacement})
    # A late removal issued against the OLD actor at the same address must not
    # remove the replacement.
    assert ray.get(lb.remove_server_if_current.remote("s1", old_server)) is False
    assert ray.get(lb.get_all_servers.remote()) == ["s1"]


def _receipt_output():
    return TokenOutput(
        token_ids=[7],
        log_probs=None,
        stop_reason="engine_failed",
        extra_fields={"engine_failed": True, "global_steps": 5},
    )


def _client_config(enabled=True, probe_interval_s=0.5, max_request_replays=3):
    fault_tolerance = SimpleNamespace(
        enabled=enabled, probe_interval_s=probe_interval_s, max_request_replays=max_request_replays
    )
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(
                fault_tolerance=fault_tolerance, name="vllm", trace=SimpleNamespace(enable_otel=False)
            ),
            model=SimpleNamespace(),
        )
    )


@ray.remote
class _FlakyServer:
    def __init__(self, script, hang_s=0.0):
        self.script = list(script)
        self.hang_s = hang_s
        self.recover_flags = []

    async def generate(self, *, request_id, prompt_ids, sampling_params, session_id=None, **kwargs):
        self.recover_flags.append(kwargs.get("recover_engine_failure", "absent"))
        await asyncio.sleep(self.hang_s)
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def get_recover_flags(self):
        return list(self.recover_flags)


def test_replay_budget_from_config_stops_the_replay():
    ray.init(ignore_reinit_error=True)
    interval = 0.05
    max_request_replays = 2

    async def scenario():
        # Three distinct failing servers rotated into routing after each failure so
        # each replay hits a fresh actor and exhausts max_request_replays cleanly.
        s0 = _FlakyServer.remote([_receipt_output()])
        s1 = _FlakyServer.remote([_receipt_output()])
        s2 = _FlakyServer.remote([_receipt_output()])
        lb = _make_lb({"s0": s0})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=interval, max_request_replays=max_request_replays),
            load_balancer_handle=lb,
        )

        async def rotate_servers():
            for old_name, new_name, new_srv in [("s0", "s1", s1), ("s1", "s2", s2)]:
                # Wait until the current server has been hit once, then swap it out.
                while not ray.get((s0 if old_name == "s0" else s1).get_recover_flags.remote()):
                    await asyncio.sleep(0.02)
                ray.get(lb.remove_servers.remote([old_name]))
                ray.get(lb.add_servers.remote({new_name: new_srv}))

        rotator = asyncio.create_task(rotate_servers())
        raised = None
        try:
            await asyncio.wait_for(client.generate("req-3", prompt_ids=[1], sampling_params={}), timeout=30)
        except RuntimeError as exc:
            raised = exc
        finally:
            rotator.cancel()  # a regression that stops the replays leaves s1 unanswered
            await asyncio.gather(rotator, return_exceptions=True)

        assert raised is not None and f"after {max_request_replays} failed replays" in str(raised)
        assert len(ray.get(s0.get_recover_flags.remote())) == 1
        assert len(ray.get(s1.get_recover_flags.remote())) == 1
        assert len(ray.get(s2.get_recover_flags.remote())) == 1

    asyncio.run(scenario())


def test_fault_tolerance_disabled_keeps_current_behavior():
    ray.init(ignore_reinit_error=True)

    async def scenario():
        server = _FlakyServer.remote([_receipt_output()])
        lb = _make_lb({"solo": server})
        client = LLMServerClient(config=_client_config(enabled=False), load_balancer_handle=lb)

        output = await client.generate("req-5", prompt_ids=[1], sampling_params={})
        assert output.stop_reason == "engine_failed"
        # Fault tolerance disabled: no receipt flag, no interception, no fencing.
        assert ray.get(server.get_recover_flags.remote()) == ["absent"]
        assert ray.get(lb.get_all_servers.remote()) == ["solo"]

    asyncio.run(scenario())


def test_a_fatal_pool_fails_a_request_at_once():
    """Once rollout fault tolerance has given up on every replica, a request fails with the
    reason as soon as it asks for a server, instead of spending its recovery window on a
    server that cannot come back."""
    ray.init(ignore_reinit_error=True)

    class _Manager(LLMServerManager):
        rollout_replica_class = object  # already set: no engine class is resolved

    async def scenario():
        manager = await _Manager.create(config=_client_config())
        client = LLMServerClient(config=_client_config(), load_balancer_handle=manager)
        ray.get(manager.mark_fatal.remote("all rollout replicas are DEAD"))

        with pytest.raises(RuntimeError, match="fatal state: all rollout replicas are DEAD"):
            await asyncio.wait_for(client.generate("req", prompt_ids=[1], sampling_params={}), timeout=30)
        ray.kill(manager)

    asyncio.run(scenario())


def test_raised_engine_failure_is_replayed_like_the_receipt():
    """A server that raises its engine's death instead of returning the receipt gets the same
    treatment: the request is replayed under the same budget."""

    class EngineDeadError(Exception):
        """Named like vLLM's error class, which is what the failure classes match on."""

    ray.init(ignore_reinit_error=True)

    async def scenario():
        output = TokenOutput(token_ids=[7], log_probs=None, stop_reason="stop", extra_fields={})
        failed = _FlakyServer.remote([EngineDeadError("engine core died")])
        replacement = _FlakyServer.remote([output])
        lb = _make_lb({"s0": failed})
        client = LLMServerClient(
            config=_client_config(probe_interval_s=0.05, max_request_replays=2), load_balancer_handle=lb
        )

        async def swap_to_healthy():
            while not ray.get(failed.get_recover_flags.remote()):
                await asyncio.sleep(0.02)
            ray.get(lb.remove_servers.remote(["s0"]))
            ray.get(lb.add_servers.remote({"s1": replacement}))

        swapper = asyncio.create_task(swap_to_healthy())
        replayed = await asyncio.wait_for(client.generate("req-7", prompt_ids=[1], sampling_params={}), timeout=30)
        await swapper

        assert replayed.token_ids == [7]
        assert ray.get(failed.get_recover_flags.remote()) == [True]
        assert ray.get(replacement.get_recover_flags.remote()) == [True]

    asyncio.run(scenario())


def _supervisor_with_fake_manager(config=None, rollout_config=None):
    rollout_config = rollout_config or SimpleNamespace(
        name="vllm",
        nnodes=1,
        disaggregation=SimpleNamespace(enabled=False),
        checkpoint_engine=SimpleNamespace(backend="nccl"),
        quantization=SimpleNamespace(enabled=False),
    )
    manager = SimpleNamespace(
        replicas=[],
        config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=None)),
        global_load_balancer=None,
        _group_generation=0,
        _fatal_error=None,
        refreshed=0,
    )
    manager.supervised_replicas = lambda: list(manager.replicas)
    manager.invalidate_group = lambda: manager.__setattr__("_group_generation", manager._group_generation + 1)
    manager.mark_fatal = lambda message: manager.__setattr__("_fatal_error", message)
    manager.refresh_pool_registry = lambda: manager.__setattr__("refreshed", manager.refreshed + 1)
    manager.metrics_refreshed = 0

    async def _refresh_pool_metrics():
        manager.metrics_refreshed += 1

    manager.refresh_pool_metrics = _refresh_pool_metrics
    supervisor = ReplicaFaultSupervisor(
        manager=manager,
        config=config or SimpleNamespace(),
        rollout_config=rollout_config,
        model_config=SimpleNamespace(lora_rank=0),
    )
    return supervisor, manager


class _FakeRolloutReplica:
    def __init__(self, rank, suffix=""):
        self.replica_rank = rank
        self.name_suffix = suffix
        self.workers = [SimpleNamespace()]
        self.server_node_id = None

    def get_request_server_endpoints(self):
        return []


async def _async_value(value):
    return value


def _stub_recovery_steps(supervisor):
    """Fence the LB/register/verify edges; keep the real recovery sequencing."""
    supervisor._isolate = lambda replica, key: _async_value(None)
    supervisor._register = lambda replica, key: _async_value(None)


class TestSupervisor:
    def test_cold_start_fallback_stays_syncable_and_promotes_on_sync(self):
        """The checkpoint cold-start walk: restart(weight_source) -> stamp ->
        verify. The rebuild is up but VERIFYING fails — the replica falls back
        to the deferred-weight-sync semantics (COLD_START) rather than staying
        ISOLATED: its server answers the health probe, so it would not be
        convicted again, and an unverified engine must not be re-registered as
        it is. A polling round retries the promotion, as does the next sync's
        notification — and only for a version the replica actually holds."""
        supervisor, manager = _supervisor_with_fake_manager()
        override = WeightSourceOverride(model_path="/ckpt/global_step_8/actor/huggingface", global_steps=8)
        supervisor._plan_weight_source = lambda replica: _async_value(override)
        _stub_recovery_steps(supervisor)
        replica = _FakeRolloutReplica(0)
        sources = []
        stamp = {"version": None}
        healthy = {"now": False}

        async def _restart(*, weight_source=None):
            sources.append(weight_source)
            return None

        async def _check_health():
            if not healthy["now"]:
                raise RuntimeError("not healthy yet")

        async def _stamp(version):
            stamp["version"] = version

        replica.restart = _restart
        replica.check_health = _check_health
        replica.servers = [
            SimpleNamespace(
                set_global_steps=SimpleNamespace(remote=_stamp),
                get_global_steps=SimpleNamespace(remote=lambda: _async_value(stamp["version"])),
            )
        ]
        manager.replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert sources == [override]
        assert manager._group_generation == 1  # fencing generation bumped at conviction
        assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
        # Back on the syncable set: the next weight update has to reach it.
        assert supervisor.syncable_replicas() == [replica]

        registered = []

        def _fake_register(replica, key):
            registered.append(key)
            supervisor._states[key] = ReplicaRuntimeState.SERVING  # the real _register owns this flip
            return _async_value(None)

        supervisor._register = _fake_register
        healthy["now"] = True
        assert stamp["version"] == 8  # the cold start stamped the checkpoint version
        # A sync this replica was not part of (a different version) must not
        # promote it: it would serve without the trainer's weights.
        asyncio.run(supervisor.weight_sync_succeeded(global_steps=12))
        assert registered == []
        assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
        # Without a version to compare nothing is promoted either.
        asyncio.run(supervisor.weight_sync_succeeded())
        assert registered == []

        # The next sync installs version 12 on it; its notification finishes recovery.
        stamp["version"] = 12
        asyncio.run(supervisor.weight_sync_succeeded(global_steps=12))
        assert registered == ["0"]
        assert supervisor.get_state("0") is ReplicaRuntimeState.SERVING
        # The restarted replica reports its metrics under a new address.
        assert manager.metrics_refreshed == 1

    def test_a_failed_promotion_is_retried_by_the_polling_rounds(self):
        """A rebuilt replica that may hold a synced version but failed its promotion — here one
        slow health answer — is promoted by a later polling round, and stays COLD_START until
        then: with a single replica the next weight sync is reachable only through its samples."""
        supervisor, manager = _supervisor_with_fake_manager()
        replica = _FakeRolloutReplica(0)
        stamp, slow, registered, calls = {"version": 12}, {"now": True}, [], []

        async def check_health():
            calls.append(1)
            if slow["now"]:
                raise asyncio.TimeoutError

        async def register(replica, key):
            registered.append(key)
            supervisor._states[key] = ReplicaRuntimeState.SERVING  # the real _register owns this flip

        def stamp_rpc():
            return _async_value(stamp["version"])

        replica.check_health = check_health
        replica.servers = [SimpleNamespace(get_global_steps=SimpleNamespace(remote=stamp_rpc))]
        supervisor._register = register
        manager.replicas = [replica]

        async def after_polls():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)
            return registered, supervisor.get_state("0")

        async def scenario():
            supervisor._states["0"] = ReplicaRuntimeState.COLD_START
            await supervisor.weight_sync_succeeded(12)
            assert (registered, supervisor.get_state("0")) == ([], ReplicaRuntimeState.COLD_START)
            slow["now"] = False
            assert await after_polls() == (["0"], ReplicaRuntimeState.SERVING)
            assert manager.metrics_refreshed == 1

            # Another version is not this replica's sync: it is not asked again until the sync
            # that installed it — also one that completed while a retry was in flight.
            supervisor._states["0"] = ReplicaRuntimeState.COLD_START
            await supervisor.weight_sync_succeeded(20)
            assert await after_polls() == (["0"], ReplicaRuntimeState.COLD_START)
            assert supervisor._pending_promotions == {}
            stamp["version"] = 20
            supervisor._promoting.add("0")  # a retry of version 12 is in flight ...
            supervisor._pending_promotions["0"] = 12
            await supervisor.weight_sync_succeeded(20)  # ... when the notification comes
            assert supervisor._pending_promotions == {"0": 20}  # queued for it, whatever it read
            probed = len(calls)
            await supervisor.detect_faults()  # and a polling round leaves the replica to it
            assert (len(calls), len(supervisor._recovery_tasks)) == (probed, 0)
            supervisor._promoting.clear()
            assert supervisor.get_state("0") == ReplicaRuntimeState.COLD_START
            assert await after_polls() == (["0", "0"], ReplicaRuntimeState.SERVING)

            # The retry in flight may be a stale one that found version 20 already installed and
            # dropped its entry: the notification queues the replica again, and the next polling
            # round promotes it.
            supervisor._states["0"] = ReplicaRuntimeState.COLD_START
            supervisor._promoting.add("0")
            await supervisor.weight_sync_succeeded(20)
            assert supervisor._pending_promotions == {"0": 20}
            supervisor._promoting.clear()
            assert await after_polls() == (["0", "0", "0"], ReplicaRuntimeState.SERVING)

        asyncio.run(scenario())

    def test_a_promotion_convicted_midway_registers_nothing(self):
        """A retry keeps its replica on COLD_START, so a probe can convict it while the
        promotion's checks are in flight. Whatever they then yield — a healthy answer, a
        failing one, or a version that is not the synced one — nothing is registered and
        the state is left to the recovery."""

        async def scenario(convicted_in: str, failing: bool = False):
            supervisor, manager = _supervisor_with_fake_manager()
            replica = _FakeRolloutReplica(0)
            registered, parked = [], asyncio.Event()

            def convict():  # lands while the check named by the scenario is in flight
                supervisor._on_confirmed(
                    replica, "0", FaultEvidence(source="detect_faults", error_class="probe_timeout")
                )

            async def check_health():
                if convicted_in == "health check":
                    convict()
                if failing:
                    raise ConnectionError("dead")

            def stamp_rpc():
                if convicted_in == "version read":
                    convict()
                    return _async_value(11)  # not the promoted version: the replica is not retried
                return _async_value(12)

            async def isolate(replica, key):  # the recovery parks here, before it touches the state
                await parked.wait()

            async def register(replica, key):
                registered.append(key)

            replica.check_health = check_health
            replica.servers = [SimpleNamespace(get_global_steps=SimpleNamespace(remote=stamp_rpc))]
            supervisor._register, supervisor._isolate = register, isolate
            manager.replicas = [replica]
            supervisor._states["0"] = ReplicaRuntimeState.COLD_START
            supervisor._pending_promotions["0"] = 12
            supervisor._schedule_promotion_retry(replica, "0")
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (registered, supervisor._pending_promotions) == ([], {})
            assert supervisor.get_state("0") == ReplicaRuntimeState.ISOLATED

        for convicted_in, failing in (("health check", False), ("health check", True), ("version read", False)):
            asyncio.run(scenario(convicted_in, failing))

    def test_any_change_of_the_syncable_set_fences_the_group_once(self):
        """A replica that is rebuilt and waits for its weights rejoins the set the
        next sync has to reach, and one that is convicted leaves it; either changes
        the group's layout, so the group is re-fenced. Asking again without a change
        does not fence again."""
        supervisor, manager = _supervisor_with_fake_manager()
        serving, rebuilt = _FakeRolloutReplica(0), _FakeRolloutReplica(1)
        manager.replicas = [serving, rebuilt]
        supervisor._states["1"] = ReplicaRuntimeState.RESTARTING

        assert supervisor.syncable_replicas() == [serving]
        assert manager._group_generation == 0

        supervisor._states["1"] = ReplicaRuntimeState.COLD_START
        assert supervisor.syncable_replicas() == [serving, rebuilt]
        assert manager._group_generation == 1
        assert supervisor.syncable_replicas() == [serving, rebuilt]
        assert manager._group_generation == 1

        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED
        assert supervisor.syncable_replicas() == [rebuilt]
        assert manager._group_generation == 2  # the conviction may still be inside its own awaited steps
        assert supervisor.syncable_replicas() == [rebuilt]
        assert manager._group_generation == 2

    def test_register_and_isolate_keep_the_pool_registry_current(self):
        """The manager's pool registry follows the serving replicas: a replica that
        leaves routing or comes back under a new server is reflected there. The
        removal names the server being isolated, and its parked requests are
        rejected so they fail over instead of waiting for a resume."""
        supervisor, manager = _supervisor_with_fake_manager()
        replica = _FakeRolloutReplica(0)
        manager.replicas = [replica]
        added = {}
        removed = []
        aborts = []
        manager.global_load_balancer = SimpleNamespace(
            add_servers=lambda servers: added.update(servers),
            clear_sticky_cache=lambda: None,
            remove_server_if_current=lambda address, handle: removed.append((address, handle)) or True,
        )
        endpoints = [("host:1", "old")]
        replica.get_request_server_endpoints = lambda: list(endpoints)
        replica.abort_all_requests = lambda reject_request: _async_value(aborts.append(reject_request))

        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED  # as _on_confirmed does before isolating
        asyncio.run(supervisor._isolate(replica, "0"))
        assert removed == [("host:1", "old")] and manager.refreshed == 1
        assert aborts == [True]

        endpoints[:] = [(None, None)]  # a restart reset the replica's server meanwhile
        with pytest.raises(ReplicaRestartError, match="no server to register"):
            asyncio.run(supervisor._register(replica, "0"))
        assert added == {} and supervisor.get_state("0") == ReplicaRuntimeState.ISOLATED

        endpoints[:] = [("host:2", "new")]
        asyncio.run(supervisor._register(replica, "0"))
        assert added == {"host:2": "new"}
        assert supervisor.get_state("0") == ReplicaRuntimeState.SERVING
        assert manager.refreshed == 2

    def test_budget_exhaustion_goes_dead_and_marks_fatal(self):
        supervisor, manager = _supervisor_with_fake_manager()
        supervisor._budgets["0"] = RestartBudget(max_restarts=1, window_s=3600.0, cooldown_s=0.0)
        supervisor._budgets["0"].try_acquire_state()
        replica = _FakeRolloutReplica(0)
        manager.replicas = [replica]

        asyncio.run(supervisor._handle_confirmed_fault(replica, "0", None))

        assert supervisor.get_state("0") == ReplicaRuntimeState.DEAD
        # Fatal lives on the manager (the membership authority) — a weight update
        # reads it back from there — and DEAD replicas are fenced out of the
        # sync group entirely.
        assert manager._fatal_error is not None
        assert supervisor.syncable_replicas() == []

        # Anti-flap: a cooldown rejection is pacing, not a terminal verdict.
        pacing = RestartBudget(max_restarts=2, window_s=3600.0, cooldown_s=60.0)
        pacing.try_acquire_state()
        assert pacing.try_acquire_state() == "cooldown"

    def test_applicability_gates(self, monkeypatch):
        # Spelled out below on purpose: a name added here has to get its own refused row.
        assert set(ft_module.FT_UNSUPPORTED_BACKENDS) == {"naive", "delta_sharded", "kimi_ckpt_engine"}
        for bad in [
            dict(name="trtllm"),
            dict(name="sglang"),  # the server-side restart contract is not implemented this phase
            dict(tensor_model_parallel_size=4, n_gpus_per_node=2),  # a replica that spans nodes
            dict(disaggregation=SimpleNamespace(enabled=True)),
            # Engines that cannot reach a changed set of replicas; every other engine is admitted.
            *[
                dict(checkpoint_engine=SimpleNamespace(backend=name))
                for name in ("naive", "delta_sharded", "kimi_ckpt_engine")
            ],
            dict(engine_kwargs={"vllm": {"distributed_executor_backend": "ray"}}),
            dict(engine_kwargs={"vllm": {"weight_transfer_config": {"backend": "sharded_rdt"}}}),
            dict(engine_kwargs={"vllm": {"quantization": "fp8"}}),
            dict(quantization=SimpleNamespace(linear="FP8_BLOCK")),
        ]:
            base = SimpleNamespace(
                name="vllm",
                nnodes=1,
                n_gpus_per_node=4,
                tensor_model_parallel_size=2,
                disaggregation=SimpleNamespace(enabled=False),
                checkpoint_engine=SimpleNamespace(backend="nccl"),
                quantization=SimpleNamespace(enabled=False),
            )
            for key, value in bad.items():
                setattr(base, key, value)
            supervisor, _ = _supervisor_with_fake_manager(rollout_config=base)
            with pytest.raises(NotImplementedError):
                supervisor._validate_applicability()

        supervisor, _ = _supervisor_with_fake_manager()
        supervisor._validate_applicability()  # vLLM standalone stays in scope
        with pytest.raises(NotImplementedError, match="standalone rollout replicas"):
            ReplicaFaultSupervisor.validate_applicability(SimpleNamespace(name="vllm"), hybrid=True)
        for executor in (None, "mp"):
            in_scope = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend="nccl"))
            if executor is not None:
                in_scope.engine_kwargs = {"vllm": {"distributed_executor_backend": executor}}
            ReplicaFaultSupervisor.validate_applicability(in_scope)

        for knob in (
            {"probe_interval_s": 0.0},
            {"probe_interval_s": float("inf")},
            {"probe_interval_s": float("nan")},
            {"weight_source": "chekpoint"},
        ):
            rollout_cfg = SimpleNamespace(
                name="vllm",
                nnodes=1,
                checkpoint_engine=SimpleNamespace(backend="nccl"),
                fault_tolerance=SimpleNamespace(enabled=True, **knob),
            )
            with pytest.raises(ValueError, match="rollout.fault_tolerance"):
                ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        monkeypatch.setattr(
            base_mod.CheckpointEngineRegistry, "get", lambda backend: SimpleNamespace(is_vllm_native=True)
        )
        rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend="nccl"))
        with pytest.raises(NotImplementedError, match="vLLM-native"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)
        monkeypatch.undo()

        # A name no engine registered is the registry's error ("hccl" is not a backend name: the
        # hccl engine registers as "nccl" on Ascend).
        for unknown in ("hccl", ""):
            rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend=unknown))
            with pytest.raises(ValueError, match="not registered"):
                ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        # Every other engine is admitted as it is: the manager sends the fencing generation only to
        # an engine that asks for it (needs_group_generation).
        for backend in ("nccl", "sharded_p2p"):
            rollout_cfg = SimpleNamespace(name="vllm", nnodes=1, checkpoint_engine=SimpleNamespace(backend=backend))
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)
        plugin_engine = type("PluginEngine", (), {"init_process_group": lambda self, rank, world_size: None})
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: plugin_engine)
        ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        # A declaration and a signature that disagree are refused here: the fence is first sent
        # after a conviction, so either mismatch would otherwise show only at that recovery.
        asks_only = type(
            "AsksOnly", (), {"needs_group_generation": True, "init_process_group": lambda self, rank: None}
        )
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: asks_only)
        with pytest.raises(NotImplementedError, match="takes none"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        takes_only = type("TakesOnly", (), {"init_process_group": lambda self, rank, group_generation=None: None})
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: takes_only)
        with pytest.raises(NotImplementedError, match="does not set needs_group_generation"):
            ReplicaFaultSupervisor.validate_applicability(rollout_cfg)

        # A subclass that only forwards init_process_group to its base asks for the fence and takes it.
        forwarding = type(
            "Forwarding", (), {"needs_group_generation": True, "init_process_group": lambda self, *a, **kw: None}
        )
        monkeypatch.setattr(base_mod.CheckpointEngineRegistry, "get", lambda backend: forwarding)
        ReplicaFaultSupervisor.validate_applicability(rollout_cfg)


class EngineDeadError(Exception):
    """Named like vLLM's error class: the failure classes are matched by name."""


class _ProbeReplica(_FakeRolloutReplica):
    """A replica whose health probe follows a script (None = healthy, otherwise an exception to
    raise) and whose restart is recorded instead of run."""

    def __init__(self, rank, script=()):
        super().__init__(rank)
        self.script = list(script)
        self.probes = 0
        self.restarts = 0

    async def check_health(self):
        self.probes += 1
        step = self.script.pop(0) if self.script else None
        if step is not None:
            raise step

    async def restart(self, *, weight_source=None):
        self.restarts += 1


class TestDetection:
    """The polling round: what convicts a replica, what does not, and what a conviction starts.
    A recovery runs as its own task, so these tests read its trace (which replicas were fenced,
    which were restarted) rather than a state in between."""

    @staticmethod
    def _supervisor(replicas, isolated):
        supervisor, manager = _supervisor_with_fake_manager(config=SimpleNamespace(max_restarts=3))
        # The load balancer's fence is the edge recorded here, with the state seen at that moment;
        # registering stays real.
        supervisor._isolate = lambda replica, key: _async_value(
            isolated.append((replica, key, supervisor.get_state(key)))
        )
        supervisor._plan_weight_source = lambda replica: _async_value(None)
        manager.replicas = replicas
        return supervisor, manager

    def test_an_unproven_failure_convicts_on_the_second_consecutive_round_only(self):
        class UnhealthyEngine(Exception):
            pass

        failure = UnhealthyEngine("no answer")
        replica = _ProbeReplica(0, [failure, failure, None])
        isolated = []
        supervisor, manager = self._supervisor([replica], isolated)

        async def scenario():
            await supervisor.detect_faults()
            assert (replica.probes, replica.restarts, isolated) == (1, 0, [])
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)
            # Fenced out of the syncable set before its recovery starts.
            assert (replica.probes, replica.restarts, isolated) == (
                2,
                1,
                [(replica, "0", ReplicaRuntimeState.ISOLATED)],
            )
            assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START

        asyncio.run(scenario())
        assert manager._group_generation == 1  # the conviction re-fenced the weight-sync group

    def test_the_polling_loop_convicts_and_recovers_a_dead_engine(self):
        """The periodic poll is the single detection path: once started, it convicts a replica
        whose engine died, fences it out and restarts it, with no caller driving a round."""
        replica = _ProbeReplica(0, [EngineDeadError("engine core died")])
        isolated = []
        supervisor, manager = self._supervisor([replica], isolated)
        supervisor._config.probe_interval_s = 0.01

        async def scenario():
            supervisor.start()
            deadline = time.monotonic() + 5
            while supervisor.get_state("0") is not ReplicaRuntimeState.COLD_START and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            supervisor._poll_task.cancel()
            await asyncio.gather(supervisor._poll_task, return_exceptions=True)

        asyncio.run(scenario())
        assert (replica.restarts, isolated) == (1, [(replica, "0", ReplicaRuntimeState.ISOLATED)])
        assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START
        assert manager._group_generation == 1

    def test_the_update_entry_round_fences_out_a_replica_that_just_died(self):
        released = {}

        class _SlowRestartReplica(_ProbeReplica):
            async def restart(self, *, weight_source=None):
                self.restarts += 1
                await released["event"].wait()

        dead, alive = _SlowRestartReplica(0, [EngineDeadError("engine core died")]), _ProbeReplica(1, [None])
        isolated = []
        supervisor, manager = self._supervisor([dead, alive], isolated)

        async def scenario():
            released["event"] = asyncio.Event()
            # The periodic poll has not run yet; the entry round alone leaves the dead replica out.
            assert await supervisor.probe_syncable_replicas() == [alive]
            assert isolated == [(dead, "0", ReplicaRuntimeState.ISOLATED)]
            released["event"].set()
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (dead.restarts, alive.restarts) == (1, 0)
            assert supervisor.get_state("0") is ReplicaRuntimeState.COLD_START

        asyncio.run(scenario())
        assert manager._group_generation == 1

    def test_a_stale_probe_from_before_recovery_does_not_convict_the_replacement(self):
        """A probe started against the old incarnation can finish after recovery has
        already moved the replica to COLD_START / SERVING: its failure is about the
        replaced incarnation and must be discarded."""
        started, finish_stale = asyncio.Event(), asyncio.Event()
        replica = _ProbeReplica(0, [EngineDeadError("engine core died")])
        isolated = []
        supervisor, _ = self._supervisor([replica], isolated)
        real_probe = supervisor._probe_replica
        stale_called = False

        async def _probe(r):
            nonlocal stale_called
            if not stale_called:
                stale_called = True
                started.set()
                await finish_stale.wait()
                return ft_module.FaultEvidence(source="actor_state", error_class="ActorGCSDead")
            return await real_probe(r)

        supervisor._probe_replica = _probe

        async def scenario():
            stale = asyncio.create_task(supervisor.detect_faults())
            await asyncio.wait_for(started.wait(), timeout=5)
            # Entry round convicts and recovers the replica while the first probe is in flight.
            await supervisor.probe_syncable_replicas()
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (replica.restarts, supervisor.get_state("0")) == (1, ReplicaRuntimeState.COLD_START)

            finish_stale.set()
            await stale
            await asyncio.gather(*supervisor._recovery_tasks)
            assert (replica.restarts, supervisor.get_state("0")) == (1, ReplicaRuntimeState.COLD_START)

        asyncio.run(scenario())


def test_node_view_reads_the_gcs_node_table_and_expires():
    view = NodeView.from_ray_records(
        [
            {"NodeID": "n-alive", "Alive": True},
            {"NodeID": "n-dead", "Alive": False},
            {"node_id": "n-state-dead", "state": "DEAD"},
            {"node_id": "n-state-ok", "state": "ALIVE"},
            {"NodeID": "n-no-liveness"},
        ],
        now=100.0,
    )
    assert view.is_alive("n-alive", now=100.0) is True
    assert view.is_alive("n-dead", now=100.0) is False
    assert view.is_alive("n-state-dead", now=100.0) is False
    assert view.is_alive("n-state-ok", now=100.0) is True
    assert view.is_alive("n-no-liveness", now=100.0) is None  # no liveness field: unknown, not dead
    assert view.is_alive("n-missing", now=100.0) is None
    assert view.is_alive(None, now=100.0) is None
    # An expired view is unknown: a stale read never convicts a node.
    assert view.is_alive("n-dead", now=100.0 + ft_module._NODE_VIEW_TTL_S + 1.0) is None
    assert NodeView.from_ray_records(None) is None


def test_node_level_classification_rules():
    def evidence(node_id, error_class="ActorGCSDead"):
        return FaultEvidence(source="actor_state", error_class=error_class, node_id=node_id)

    # Authoritative GCS node-dead entry: the node is DEAD even when only one of its replicas
    # has been convicted so far, and the verdict names the whole node (peer included).
    view = NodeView.from_ray_records([{"NodeID": "n-dead", "Alive": False}], now=time.monotonic())
    verdicts = classify_node_faults(
        {"0": evidence("n-dead")},
        {"0": "n-dead", "1": "n-dead"},
        node_view=view,
    )
    assert verdicts == [NodeFaultVerdict("n-dead", NodeFaultState.DEAD, "ray_node_dead", ("0", "1"))]
    # The GCS record can flip before any probe convicts a replica: still a node-level verdict.
    assert classify_node_faults({}, {"0": "n-dead", "1": "n-dead"}, node_view=view) == [
        NodeFaultVerdict("n-dead", NodeFaultState.DEAD, "ray_node_dead", ("0", "1"))
    ]

    # Without a node view, all replicas of a node convicted in the same round are the
    # fallback evidence (the GCS actor state lagging behind the node death).
    verdicts = classify_node_faults(
        {"0": evidence("n-dead"), "1": evidence("n-dead")},
        {"0": "n-dead", "1": "n-dead"},
    )
    assert verdicts == [NodeFaultVerdict("n-dead", NodeFaultState.DEAD, "all_replicas_convicted", ("0", "1"))]

    # A single replica on a node whose view is unknown is only SUSPECTED: the process-level
    # rebuild gets its try first, and node-level escalation follows if it fails.
    verdicts = classify_node_faults({"0": evidence("n-one")}, {"0": "n-one"})
    assert verdicts == [NodeFaultVerdict("n-one", NodeFaultState.SUSPECTED, "single_replica_node_unconfirmed", ("0",))]

    # A healthy GCS node entry keeps the fault at process level even when every replica on it
    # failed this round; a partial round on a multi-replica node yields no node verdict.
    view_alive = NodeView.from_ray_records([{"NodeID": "n-alive", "Alive": True}], now=time.monotonic())
    assert (
        classify_node_faults(
            {"0": evidence("n-alive"), "1": evidence("n-alive")},
            {"0": "n-alive", "1": "n-alive"},
            node_view=view_alive,
        )
        == []
    )
    assert classify_node_faults({"0": evidence("n-two")}, {"0": "n-two", "1": "n-two"}) == []
    # Evidence without its own node id falls back to the replica -> node mapping.
    assert classify_node_faults(
        {"0": FaultEvidence(source="detect_faults", error_class="probe_timeout")},
        {"0": "n-one"},
    ) == [NodeFaultVerdict("n-one", NodeFaultState.SUSPECTED, "single_replica_node_unconfirmed", ("0",))]


class TestNodeLevelDetection:
    """Node-level verdicts recorded by the detection round (the pure classification is
    covered above; here the round feeds it the GCS node view and the replica node ids)."""

    def test_a_dead_gcs_node_records_a_node_level_verdict(self, monkeypatch):
        dead, peer = _ProbeReplica(0, [EngineDeadError("engine core died")]), _ProbeReplica(1, [None])
        dead.server_node_id = peer.server_node_id = "node-a"
        isolated = []
        supervisor, _ = TestDetection._supervisor([dead, peer], isolated)
        monkeypatch.setattr(ft_module, "_query_ray_node_records", lambda: [{"NodeID": "node-a", "Alive": False}])

        async def scenario():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)

        asyncio.run(scenario())
        record = supervisor.get_node_record("node-a")
        assert supervisor.get_node_state("node-a") is NodeFaultState.DEAD
        assert record is not None and record.reason == "ray_node_dead"
        # The per-replica recovery path still runs in this milestone; the verdict is the
        # node-level hook the removal/relocation path consumes.
        assert (dead.restarts, peer.restarts) == (1, 0)

    def test_a_dead_gcs_node_is_classified_even_when_every_probe_still_passes(self, monkeypatch):
        first, second = _ProbeReplica(0, [None]), _ProbeReplica(1, [None])
        first.server_node_id = second.server_node_id = "node-d"
        supervisor, _ = TestDetection._supervisor([first, second], [])
        monkeypatch.setattr(ft_module, "_query_ray_node_records", lambda: [{"NodeID": "node-d", "Alive": False}])

        async def scenario():
            await supervisor.detect_faults()

        asyncio.run(scenario())
        record = supervisor.get_node_record("node-d")
        assert record is not None
        assert (record.state, record.reason) == (NodeFaultState.DEAD, "ray_node_dead")
        # No probe convicted anything, so the per-replica path did not restart them.
        assert (first.restarts, second.restarts) == (0, 0)

    def test_all_replicas_convicted_without_a_node_view_classify_the_node_dead(self, monkeypatch):
        first, second = _ProbeReplica(0, [EngineDeadError("died")]), _ProbeReplica(1, [EngineDeadError("died")])
        first.server_node_id = second.server_node_id = "node-b"
        supervisor, _ = TestDetection._supervisor([first, second], [])
        monkeypatch.setattr(ft_module, "_query_ray_node_records", lambda: None)

        async def scenario():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)

        asyncio.run(scenario())
        record = supervisor.get_node_record("node-b")
        assert record is not None
        assert (record.state, record.reason) == (NodeFaultState.DEAD, "all_replicas_convicted")

    def test_a_single_replica_on_an_unknown_node_is_suspected_and_clears_when_the_view_recovers(self, monkeypatch):
        replica = _ProbeReplica(0, [EngineDeadError("died")])
        replica.server_node_id = "node-c"
        supervisor, _ = TestDetection._supervisor([replica], [])
        records = {"now": None}
        monkeypatch.setattr(ft_module, "_query_ray_node_records", lambda: records["now"])

        async def scenario():
            await supervisor.detect_faults()
            await asyncio.gather(*supervisor._recovery_tasks)
            assert supervisor.get_node_state("node-c") is NodeFaultState.SUSPECTED
            records["now"] = [{"NodeID": "node-c", "Alive": True}]
            await supervisor.detect_faults()
            assert supervisor.get_node_state("node-c") is NodeFaultState.HEALTHY

        asyncio.run(scenario())


def test_noop_infra_control_plane_is_inert():
    async def scenario():
        plane = NoOpInfraControlPlane()
        assert isinstance(plane, InfraControlPlane)
        health = await plane.query_machine_health({"NodeID": "n"}, timeout_s=1.0)
        assert health.state is MachineState.UNKNOWN
        assert health.is_healthy(now=health.observed_at) is False  # UNKNOWN is never healthy
        assert health.is_fresh(now=health.observed_at) is True
        assert health.is_fresh(now=health.valid_until + 1.0) is False  # expired reports are unknown too
        operation = await plane.recover_machine(
            {"NodeID": "n"},
            OperationContext(operation_id="op-1"),
            strategy=RecoveryStrategy.REPAIR,
            timeout_s=1.0,
        )
        assert (operation.operation_id, operation.state) == ("op-1", RecoveryState.REFUSED)
        assert operation.detail == "provider_not_configured"
        assert await plane.get_recovery_status("op-1") is None
        events = [event async for event in plane.subscribe_node_events([{"NodeID": "n"}], timeout_s=1.0)]
        assert events == []

    asyncio.run(scenario())


# ── Level 2 graceful removal ─────────────────────────────────────────────────


class _DrainReplica(_FakeRolloutReplica):
    """Fake supervised replica recording the graceful-removal edges."""

    def __init__(self, rank, suffix="", node_id=None):
        super().__init__(rank, suffix)
        self.server_node_id = node_id
        self.drain_calls = 0
        self.abort_calls = []
        self.teardown_calls = []
        self.restart_calls = 0
        self.drain_gate = None
        self.abort_result = {"aborted_count": 0, "request_ids": [], "server_results": []}

    async def check_health(self):
        return None

    async def restart(self, *, weight_source=None):
        self.restart_calls += 1

    async def drain_requests(self):
        self.drain_calls += 1
        if self.drain_gate is not None:
            await self.drain_gate.wait()

    async def abort_all_requests(self, reject_request=False, abort_only=False):
        self.abort_calls.append((reject_request, abort_only))
        return self.abort_result

    async def teardown(self, *, skip_node_local=False):
        self.teardown_calls.append(skip_node_local)


def _drain_supervisor(**graceful):
    timeouts = {"drain_timeout_s": 5.0, "abort_timeout_s": 1.0, "sync_hold_timeout_s": 5.0}
    timeouts.update(graceful)
    config = SimpleNamespace(graceful_removal=SimpleNamespace(**timeouts))
    return _supervisor_with_fake_manager(config=config)


async def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition was not reached in time")
        await asyncio.sleep(0.005)


def test_drain_is_idempotent_and_concurrent_requests_share_one_transition():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0, node_id="node-a")
    manager.replicas = [replica]

    async def scenario():
        gate = asyncio.Event()
        replica.drain_gate = gate
        first = asyncio.create_task(supervisor.request_drain(["0"], operation_id="op-1"))
        await _wait_until(lambda: replica.drain_calls == 1)
        second = asyncio.create_task(supervisor.request_drain(["0"], operation_id="op-2"))
        await asyncio.sleep(0)
        gate.set()
        (first_receipt,), (second_receipt,) = await asyncio.gather(first, second)
        assert first_receipt.outcome == second_receipt.outcome == "drained"
        assert first_receipt.operation_id == second_receipt.operation_id == "op-1"
        assert replica.drain_calls == 1 and replica.abort_calls == []
        assert replica.teardown_calls == [False]
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED
        assert supervisor.is_removed(replica) and not supervisor.is_syncable(replica)

        # An idempotent re-request returns the stored final receipt without touching the replica.
        (again,) = await supervisor.request_drain(["0"])
        assert again == first_receipt
        assert replica.teardown_calls == [False]

        # Unknown keys report not_found; a DEAD replica is terminal and never torn down.
        (missing,) = await supervisor.request_drain(["404"])
        assert (missing.outcome, missing.state) == ("not_found", None)
        dead = _DrainReplica(1, node_id="node-a")
        manager.replicas.append(dead)
        supervisor._states["1"] = ReplicaRuntimeState.DEAD
        (dead_receipt,) = await supervisor.request_drain(["1"])
        assert (dead_receipt.outcome, dead_receipt.state) == ("dead", ReplicaRuntimeState.DEAD)
        assert dead.teardown_calls == []

    asyncio.run(scenario())


def test_drain_timeout_aborts_only_with_a_receipt():
    supervisor, manager = _drain_supervisor(drain_timeout_s=0.02)
    replica = _DrainReplica(0)
    replica.abort_result = {
        "aborted_count": 2,
        "request_ids": ["r1", "r2"],
        "server_results": [{"aborted_count": 2}],
    }
    manager.replicas = [replica]

    async def scenario():
        replica.drain_gate = asyncio.Event()  # never set: the drain budget expires
        (receipt,) = await supervisor.request_drain(["0"], operation_id="op-abort")
        assert receipt.outcome == "aborted"
        assert receipt.aborted and not receipt.drained
        assert receipt.aborted_count == 2
        assert receipt.request_ids == ("r1", "r2")
        assert receipt.server_results == ({"aborted_count": 2},)
        assert replica.abort_calls == [(True, True)]  # reject_request=True, abort_only=True
        assert replica.teardown_calls == [False]
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED

    asyncio.run(scenario())


def test_mid_sync_hold_waits_and_resumes_without_repeating_the_drain():
    supervisor, manager = _drain_supervisor(sync_hold_timeout_s=0.03)
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._sync_in_flight = True
    supervisor._sync_idle.clear()

    async def scenario():
        (held,) = await supervisor.request_drain(["0"], operation_id="op-hold")
        assert held.outcome == "held" and held.held
        assert held.state is ReplicaRuntimeState.DRAINING
        assert replica.drain_calls == 1 and replica.teardown_calls == []
        assert supervisor.is_draining(replica)
        await supervisor.weight_sync_succeeded()  # no version stamp still clears the marker
        assert supervisor._sync_in_flight is False
        (resumed,) = await supervisor.request_drain(["0"])
        assert resumed.outcome == "drained" and resumed.state is ReplicaRuntimeState.REMOVED
        assert resumed.operation_id == "op-hold"
        assert replica.drain_calls == 1
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())
    assert supervisor._sync_idle.is_set()


def test_a_mid_sync_drain_resumes_when_the_weight_sync_completes():
    supervisor, manager = _drain_supervisor(sync_hold_timeout_s=5.0)
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._sync_in_flight = True
    supervisor._sync_idle.clear()

    async def scenario():
        task = asyncio.create_task(supervisor.request_drain(["0"]))
        await _wait_until(lambda: supervisor._drain_progress.get("0", {}).get("sync_notified"))
        assert replica.drain_calls == 1 and replica.teardown_calls == []
        await supervisor.weight_sync_succeeded()
        (receipt,) = await asyncio.wait_for(task, timeout=2.0)
        assert receipt.outcome == "drained" and receipt.state is ReplicaRuntimeState.REMOVED
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())


def test_weight_sync_entry_and_completion_bracket_the_in_flight_hold(monkeypatch):
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    monkeypatch.setattr(ft_module, "_query_ray_node_records", lambda: [])

    async def scenario():
        assert await supervisor.probe_syncable_replicas() == [replica]
        assert supervisor._sync_in_flight and not supervisor._sync_idle.is_set()
        await supervisor.weight_sync_succeeded(None)
        assert not supervisor._sync_in_flight and supervisor._sync_idle.is_set()

    asyncio.run(scenario())


def test_a_drain_requested_during_rebuild_removes_instead_of_registering():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    registered = []
    supervisor._register = lambda replica, key: _async_value(registered.append(key))

    async def scenario():
        supervisor._states["0"] = ReplicaRuntimeState.RESTARTING
        (pending,) = await supervisor.request_drain(["0"], operation_id="op-pending")
        assert (pending.outcome, pending.pending) == ("pending", True)
        assert pending.state is ReplicaRuntimeState.RESTARTING
        assert replica.teardown_calls == []

        # The rebuild settles at COLD_START; the poll hands the pending drain over
        # before any promotion can register the replica.
        supervisor._states["0"] = ReplicaRuntimeState.COLD_START
        assert await supervisor._probe_and_classify(replica, "0") is None
        await asyncio.gather(*list(supervisor._drain_tasks.values()))
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED
        assert registered == []
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())


def test_a_rebuilt_replica_with_a_pending_drain_is_drained_instead_of_registered():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    registered = []
    supervisor._register = lambda replica, key: _async_value(registered.append(key))
    replica.servers = [SimpleNamespace(get_global_steps=SimpleNamespace(remote=lambda: _async_value(8)))]

    async def scenario():
        supervisor._states["0"] = ReplicaRuntimeState.VERIFYING
        supervisor._pending_drains["0"] = ft_module._DrainRequest(operation_id="op-verify")
        assert await supervisor._promote(replica, "0", 8) is False
        await asyncio.gather(*list(supervisor._drain_tasks.values()))
        assert registered == []
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())


def test_a_drain_pending_on_an_isolated_replica_skips_the_restart():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._isolate = lambda replica, key: _async_value(None)

    async def scenario():
        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED
        supervisor._pending_drains["0"] = ft_module._DrainRequest(operation_id="op-iso")
        evidence = FaultEvidence(source="detect_faults", error_class="deferred_recovery_retry")
        await supervisor._handle_confirmed_fault(replica, "0", evidence)
        await asyncio.gather(*list(supervisor._drain_tasks.values()))
        assert replica.restart_calls == 0
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())


def test_request_drain_on_an_isolated_replica_removes_it_without_a_poll():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._states["0"] = ReplicaRuntimeState.ISOLATED

    async def scenario():
        (receipt,) = await supervisor.request_drain(["0"])
        assert receipt.outcome == "drained"
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED
        assert replica.teardown_calls == [False]

    asyncio.run(scenario())


def test_a_fault_taking_over_a_draining_replica_wins_over_the_drain():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]

    async def scenario():
        gate = asyncio.Event()
        replica.drain_gate = gate
        task = asyncio.create_task(supervisor.request_drain(["0"]))
        await _wait_until(lambda: replica.drain_calls == 1)
        supervisor._states["0"] = ReplicaRuntimeState.ISOLATED
        supervisor._incarnations["0"] = supervisor._incarnations.get("0", 0) + 1
        gate.set()
        (receipt,) = await task
        assert receipt.outcome == "state_changed"
        assert receipt.state is ReplicaRuntimeState.ISOLATED
        assert replica.teardown_calls == []
        assert supervisor.get_state("0") is ReplicaRuntimeState.ISOLATED

    asyncio.run(scenario())


def test_node_drain_fans_out_to_supervised_replicas_on_the_node():
    supervisor, manager = _drain_supervisor()
    a0 = _DrainReplica(0, node_id="node-a")
    a1 = _DrainReplica(1, node_id="node-a")
    b2 = _DrainReplica(2, node_id="node-b")
    manager.replicas = [a0, a1, b2]

    async def scenario():
        receipts = await supervisor.notify_node_drain(["node-a"], operation_id="op-node")
        by_key = {receipt.replica_key: receipt for receipt in receipts}
        assert set(by_key) == {"0", "1"}
        assert all(receipt.outcome == "drained" for receipt in receipts)
        # The already-REMOVED replica 0 returns its stored receipt idempotently.
        assert by_key["0"].operation_id == "op-node"
        assert (a0.teardown_calls, a1.teardown_calls, b2.teardown_calls) == ([False], [False], [])
        assert supervisor.get_state("2") is ReplicaRuntimeState.SERVING
        assert await supervisor.notify_node_drain(["node-unknown"]) == []
        # An idempotent second notification returns the stored receipt for both.
        again = await supervisor.notify_node_drain(["node-a"])
        assert {r.replica_key: r.operation_id for r in again} == {"0": "op-node", "1": "op-node"}

    asyncio.run(scenario())


def test_cold_start_replica_can_be_drained():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._states["0"] = ReplicaRuntimeState.COLD_START

    async def scenario():
        (receipt,) = await supervisor.request_drain(["0"])
        assert receipt.outcome == "drained"
        assert replica.teardown_calls == [False]
        assert supervisor.get_state("0") is ReplicaRuntimeState.REMOVED

    asyncio.run(scenario())


def test_membership_partitions_replicas_by_lifecycle_phase():
    supervisor, manager = _drain_supervisor()
    replicas = [_DrainReplica(rank) for rank in range(8)]
    manager.replicas = list(replicas)
    states = [
        ReplicaRuntimeState.SERVING,
        ReplicaRuntimeState.DRAINING,
        ReplicaRuntimeState.ISOLATED,
        ReplicaRuntimeState.RESTARTING,
        ReplicaRuntimeState.COLD_START,
        ReplicaRuntimeState.VERIFYING,
        ReplicaRuntimeState.REMOVED,
        ReplicaRuntimeState.DEAD,
    ]
    for rank, state in enumerate(states):
        supervisor._states[str(rank)] = state

    view = supervisor.get_membership()
    assert view.serving == ("0",)
    assert view.draining == ("1",)
    assert view.rebuilding == ("2", "3", "4", "5")
    assert view.removed == ("6",)
    assert view.dead == ("7",)
    assert supervisor.is_draining(replicas[1]) and supervisor.is_removed(replicas[6])


def test_draining_leaves_the_syncable_set_and_bumps_the_generation():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    assert supervisor.syncable_replicas() == [replica]
    assert manager._group_generation == 0

    async def scenario():
        (receipt,) = await supervisor.request_drain(["0"])
        assert receipt.outcome == "drained"

    asyncio.run(scenario())
    assert manager._group_generation == 1
    assert supervisor.syncable_replicas() == []
    assert supervisor.is_syncable(replica) is False


def test_intentional_removal_does_not_mark_the_pool_fatal():
    supervisor, manager = _drain_supervisor()
    manager.replicas = [_DrainReplica(0), _DrainReplica(1)]
    supervisor._states["0"] = ReplicaRuntimeState.REMOVED
    supervisor._states["1"] = ReplicaRuntimeState.REMOVED
    supervisor._check_all_dead()
    assert manager._fatal_error is None
    supervisor._states["1"] = ReplicaRuntimeState.DEAD
    supervisor._check_all_dead()
    assert "all rollout replicas are DEAD" in manager._fatal_error


def test_graceful_removal_timeouts_are_validated():
    for name in ("drain_timeout_s", "abort_timeout_s", "sync_hold_timeout_s"):
        for bad in (0.0, -1.0, float("inf"), float("nan"), "soon"):
            rollout_cfg = SimpleNamespace(
                name="vllm",
                nnodes=1,
                checkpoint_engine=SimpleNamespace(backend="nccl"),
                fault_tolerance=SimpleNamespace(
                    enabled=True, graceful_removal=SimpleNamespace(**{name: bad})
                ),
            )
            with pytest.raises(ValueError, match=f"graceful_removal.{name}"):
                ReplicaFaultSupervisor.validate_applicability(rollout_cfg)
    valid = SimpleNamespace(
        name="vllm",
        nnodes=1,
        checkpoint_engine=SimpleNamespace(backend="nccl"),
        fault_tolerance=SimpleNamespace(
            enabled=True,
            graceful_removal=SimpleNamespace(drain_timeout_s=1.0, abort_timeout_s=2.0, sync_hold_timeout_s=3.0),
        ),
    )
    ReplicaFaultSupervisor.validate_applicability(valid)


def test_teardown_skips_node_local_work_on_a_lost_node(replica, monkeypatch):
    killed, released = [], []
    monkeypatch.setattr(replica_module.ray, "kill", lambda actor, no_restart=False: killed.append(actor))

    async def must_not_confirm(*args, **kwargs):
        raise AssertionError("node-local process confirmation must be skipped on a lost node")

    monkeypatch.setattr(replica_module, "confirm_process_dead", must_not_confirm)
    monkeypatch.setattr(replica_module, "remove_placement_group", lambda pg: released.append(pg))
    replica._owns_standalone_resource_pool = True
    server, worker = SimpleNamespace(tag="server"), SimpleNamespace(tag="worker")
    replica.servers = [server]
    replica.workers = [worker]

    asyncio.run(replica.teardown(skip_node_local=True))

    assert killed == [server, worker]
    assert released == ["pool-pg"]
    assert replica.servers == [] and replica.workers == []
    assert replica._restart_in_progress is False


def test_teardown_resource_release_is_fail_closed_only_on_a_live_node(replica, monkeypatch):
    replica._owns_standalone_resource_pool = True
    replica.servers = []
    replica.workers = []

    def refuse_release(pg):
        raise RuntimeError("placement group is gone")

    monkeypatch.setattr(replica_module, "remove_placement_group", refuse_release)
    with pytest.raises(ReplicaRestartError, match="placement-group release failed"):
        asyncio.run(replica.teardown())
    asyncio.run(replica.teardown(skip_node_local=True))  # best-effort on a lost node


def test_register_member_admits_a_scaled_out_replica_as_cold_start():
    """A replica joining after pool creation is a sync target (COLD_START) and not
    routed until the promotion gate admits it; stale per-key state is dropped and
    the changed syncable set re-fences the weight-sync group."""
    supervisor, manager = _drain_supervisor()
    original = _DrainReplica(0)
    manager.replicas = [original]
    assert supervisor.syncable_replicas() == [original]

    added = _DrainReplica(1)
    supervisor._states["1"] = ReplicaRuntimeState.DRAINING
    supervisor._drain_receipts["1"] = ft_module.DrainReceipt(replica_key="1", outcome="drained")
    supervisor._budgets["1"] = ft_module.RestartBudget(max_restarts=1)
    manager.replicas.append(added)

    key = supervisor.register_member(added)

    assert key == "1"
    assert supervisor.get_state("1") is ReplicaRuntimeState.COLD_START
    assert supervisor.is_syncable(added) and not supervisor.is_serving(added)
    assert "1" not in supervisor._drain_receipts and "1" not in supervisor._budgets
    assert supervisor.get_membership().serving == ("0",)
    assert supervisor.get_membership().rebuilding == ("1",)
    assert supervisor.syncable_replicas() == [original, added]
    assert manager._group_generation == 1


def test_forget_member_drops_every_per_key_entry_of_a_scaled_in_replica():
    supervisor, manager = _drain_supervisor()
    replica = _DrainReplica(0)
    manager.replicas = [replica]
    supervisor._states["0"] = ReplicaRuntimeState.REMOVED
    supervisor._drain_receipts["0"] = ft_module.DrainReceipt(replica_key="0", outcome="drained")
    supervisor._drain_params["0"] = ft_module._DrainRequest()
    supervisor._drain_progress["0"] = {"drained": True}
    supervisor._pending_drains["0"] = ft_module._DrainRequest()
    supervisor._pending_promotions["0"] = 3
    supervisor._budgets["0"] = ft_module.RestartBudget(max_restarts=1)
    supervisor._failed_rounds["0"] = 1
    supervisor._incarnations["0"] = 2
    supervisor._recovering.add("0")

    assert supervisor.forget_member(replica) == "0"

    assert "0" not in supervisor._states
    assert "0" not in supervisor._drain_receipts
    assert "0" not in supervisor._drain_params
    assert "0" not in supervisor._drain_progress
    assert "0" not in supervisor._pending_drains
    assert "0" not in supervisor._pending_promotions
    assert "0" not in supervisor._budgets
    assert "0" not in supervisor._failed_rounds
    assert "0" not in supervisor._incarnations
    assert "0" not in supervisor._recovering
