"""Regime D: Multi-Turn Interacting-Bug Debugging Benchmark for VGD.

8 realistic systems/SWE Python modules (~70-120 lines each), each seeded with
4-5 interacting bugs and 8-10 deterministic unit tests (including cross-feature
regression tests). Designed to test whether Verifier-Guided Gravitational
Debugging (online ker(W_K) repulsion + syntax-token gating + verifier-driven
dead-branch context folding) breaks failed-hypothesis loops and beats
open_loop and reflexion baselines.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
import traceback
from typing import Any, Callable, Optional

from gravitational_intent.core.verifier_debugger import (
    DeadBranchContextFolder,
    NullspaceRepulsionBank,
    SyntaxTokenGate,
    VGDConfig,
    VerifierDebuggerHookManager,
)


DEBUGGER_SYSTEM_PROMPT = (
    "You are a senior systems software engineer debugging a Python module.\n"
    "On each turn, you receive the module specification, current code, and "
    "deterministic unit-test failure output.\n"
    "Fix ALL failing tests WITHOUT breaking any currently passing tests.\n"
    "Output ONLY the COMPLETE corrected Python module inside a single "
    "```python ... ``` code block with no prose outside it. Do not omit untouched methods or imports."
)


@dataclass(frozen=True)
class DebuggingTask:
    task_id: str
    title: str
    domain: str
    spec: str
    buggy_code: str
    reference_solution: str
    test_code: str
    test_names: tuple[str, ...]


# =============================================================================
# TASK 1: Hybrid Token-Bucket + Sliding-Window Rate Limiter
# =============================================================================
_TASK1_SPEC = """Implement `HybridRateLimiter(rate_per_sec, burst_capacity, window_sec, window_limit)`:
1. Per-tenant isolated state (tokens and sliding-window timestamps are strictly per tenant).
2. Token bucket starts full at `burst_capacity` and refills at `rate_per_sec * elapsed`, capped at `burst_capacity`.
3. Clock-skew monotonicity: if `now < tenant.last_ts`, clamp `now` to `tenant.last_ts` (never subtract tokens on clock rollback).
4. Sliding window: events with `ts <= now - window_sec` are expired before checking `window_used + cost <= window_limit`.
5. `allow_batch(tenant, cost, now) -> bool`: ATOMIC all-or-nothing check. If `cost <= 0`, return True with no mutation. If rejected by EITHER token bucket OR sliding window, mutate NEITHER tokens NOR window log (only advance refill timestamp/tokens).
6. `reset_tenant(tenant)`: clears tenant state so next call starts fresh at `burst_capacity`."""

_TASK1_BUGGY = """from dataclasses import dataclass, field


@dataclass
class _TenantState:
    tokens: float
    last_ts: float
    events: list = field(default_factory=list)


class HybridRateLimiter:
    def __init__(self, rate_per_sec: float, burst_capacity: float, window_sec: float, window_limit: int):
        self.rate = float(rate_per_sec)
        self.burst = float(burst_capacity)
        self.window_sec = float(window_sec)
        self.window_limit = int(window_limit)
        self._tenants: dict[str, _TenantState] = {}
        self._shared_events: list[tuple[float, int]] = []

    def _get_tenant(self, tenant: str, now: float) -> _TenantState:
        if tenant not in self._tenants:
            self._tenants[tenant] = _TenantState(tokens=self.burst, last_ts=now)
        return self._tenants[tenant]

    def allow_batch(self, tenant: str, cost: int, now: float) -> bool:
        if cost <= 0:
            return True
        st = self._get_tenant(tenant, now)
        # Bug 1: no monotonic clamp on clock skew
        elapsed = now - st.last_ts
        # Bug 2: caps refill at self.rate instead of self.burst
        st.tokens = min(self.rate, st.tokens + elapsed * self.rate)
        st.last_ts = now

        # Bug 3: deducts tokens BEFORE checking window limit (breaks atomicity)
        if st.tokens < cost:
            return False
        st.tokens -= cost

        # Bug 4: uses shared global event list and strict < instead of <= expiration
        cutoff = now - self.window_sec
        self._shared_events = [(ts, c) for ts, c in self._shared_events if ts >= cutoff]
        used = sum(c for _, c in self._shared_events)
        if used + cost > self.window_limit:
            return False
        self._shared_events.append((now, cost))
        return True

    def reset_tenant(self, tenant: str) -> None:
        self._tenants.pop(tenant, None)
"""

_TASK1_REF = """from dataclasses import dataclass, field


@dataclass
class _TenantState:
    tokens: float
    last_ts: float
    events: list = field(default_factory=list)


class HybridRateLimiter:
    def __init__(self, rate_per_sec: float, burst_capacity: float, window_sec: float, window_limit: int):
        self.rate = float(rate_per_sec)
        self.burst = float(burst_capacity)
        self.window_sec = float(window_sec)
        self.window_limit = int(window_limit)
        self._tenants: dict[str, _TenantState] = {}

    def _get_tenant(self, tenant: str, now: float) -> _TenantState:
        if tenant not in self._tenants:
            self._tenants[tenant] = _TenantState(tokens=self.burst, last_ts=now)
        return self._tenants[tenant]

    def allow_batch(self, tenant: str, cost: int, now: float) -> bool:
        if cost <= 0:
            return True
        st = self._get_tenant(tenant, now)
        eff_now = max(float(now), st.last_ts)
        elapsed = eff_now - st.last_ts
        st.tokens = min(self.burst, st.tokens + elapsed * self.rate)
        st.last_ts = eff_now

        cutoff = eff_now - self.window_sec
        st.events = [(ts, c) for ts, c in st.events if ts > cutoff]
        used = sum(c for _, c in st.events)

        if st.tokens + 1e-12 < cost or used + cost > self.window_limit:
            return False

        st.tokens -= cost
        st.events.append((eff_now, cost))
        return True

    def reset_tenant(self, tenant: str) -> None:
        self._tenants.pop(tenant, None)
"""

_TASK1_TESTS = """
def test_basic_burst():
    rl = HybridRateLimiter(rate_per_sec=1.0, burst_capacity=5.0, window_sec=10.0, window_limit=10)
    assert rl.allow_batch("a", 5, 0.0) is True
    assert rl.allow_batch("a", 1, 0.0) is False

def test_refill_up_to_burst_not_rate():
    rl = HybridRateLimiter(rate_per_sec=2.0, burst_capacity=6.0, window_sec=100.0, window_limit=100)
    assert rl.allow_batch("a", 6, 0.0) is True
    # After 5s, refills 10 tokens -> capped at burst=6 (NOT rate=2!)
    assert rl.allow_batch("a", 6, 5.0) is True

def test_clock_skew_monotonic():
    rl = HybridRateLimiter(rate_per_sec=2.0, burst_capacity=4.0, window_sec=10.0, window_limit=20)
    assert rl.allow_batch("a", 2, 10.0) is True
    # Clock goes backwards to 5.0 -> must NOT subtract tokens
    assert rl.allow_batch("a", 2, 5.0) is True

def test_window_exact_boundary_expiration():
    rl = HybridRateLimiter(rate_per_sec=10.0, burst_capacity=10.0, window_sec=5.0, window_limit=4)
    assert rl.allow_batch("a", 4, 1.0) is True
    assert rl.allow_batch("a", 1, 5.9) is False
    # At exact t=6.0 (ts <= now - window_sec => 1.0 <= 1.0), prior event expires
    assert rl.allow_batch("a", 4, 6.0) is True

def test_atomic_rejection_preserves_tokens():
    rl = HybridRateLimiter(rate_per_sec=1.0, burst_capacity=10.0, window_sec=10.0, window_limit=5)
    assert rl.allow_batch("a", 4, 0.0) is True
    # 6 tokens remain, window has 1 remaining -> batch of 3 rejected by window
    assert rl.allow_batch("a", 3, 0.0) is False
    # Tokens must NOT have been deducted by rejected batch!
    assert rl.allow_batch("a", 1, 0.0) is True
    # After window expires at t=10, remaining 5 + 10 refilled capped at 10 -> 5 should succeed
    assert rl.allow_batch("a", 5, 10.0) is True

def test_tenant_isolation():
    rl = HybridRateLimiter(rate_per_sec=10.0, burst_capacity=10.0, window_sec=10.0, window_limit=3)
    assert rl.allow_batch("t1", 3, 0.0) is True
    assert rl.allow_batch("t2", 3, 0.0) is True
    assert rl.allow_batch("t1", 1, 1.0) is False

def test_reset_tenant():
    rl = HybridRateLimiter(rate_per_sec=1.0, burst_capacity=4.0, window_sec=10.0, window_limit=4)
    assert rl.allow_batch("t1", 4, 0.0) is True
    assert rl.allow_batch("t1", 1, 0.0) is False
    rl.reset_tenant("t1")
    assert rl.allow_batch("t1", 4, 0.0) is True

def test_zero_cost_noop():
    rl = HybridRateLimiter(rate_per_sec=1.0, burst_capacity=2.0, window_sec=10.0, window_limit=2)
    assert rl.allow_batch("a", 2, 0.0) is True
    assert rl.allow_batch("a", 0, 0.0) is True
"""


# =============================================================================
# TASK 2: Snapshot-Isolated MVCC Store with Savepoints & Tombstones
# =============================================================================
_TASK2_SPEC = """Implement `MVCCStore`:
1. `begin() -> int`: starts a transaction with `snapshot_ts = current_version`, returns `tx_id`.
2. `get(tx_id, key)`: returns uncommitted write in `tx_id` if present (None if tombstoned in `tx_id`), else latest committed value with `commit_ts <= tx.snapshot_ts` (None if deleted or absent).
3. `put(tx_id, key, value)` and `delete(tx_id, key)`: record in `tx_id`'s write-set (`delete` records a tombstone sentinel, never just pops from write-set).
4. `savepoint(tx_id, name)` and `rollback_to(tx_id, name)`: snapshot and restore `tx_id`'s write-set cleanly (discarding writes made after the savepoint).
5. `commit(tx_id) -> bool`: FIRST-COMMITTER-WINS write-write conflict detection. If ANY key in `tx_id`'s write-set has a committed version with `commit_ts > tx.snapshot_ts`, abort `tx_id` and return False. Otherwise increment `current_version`, append all writes/tombstones at the new version, close `tx_id`, return True.
6. `scan(tx_id, prefix="") -> list[tuple[str, object]]`: returns sorted `(key, value)` pairs visible to `tx_id` matching `prefix`, omitting tombstoned/deleted keys."""

_TASK2_BUGGY = """class MVCCStore:
    def __init__(self):
        self._version = 0
        self._next_tx = 1
        # key -> list of (commit_ts, value_or_None)
        self._history: dict[str, list[tuple[int, object]]] = {}
        self._txs: dict[int, dict] = {}

    def begin(self) -> int:
        tx_id = self._next_tx
        self._next_tx += 1
        self._txs[tx_id] = {
            "snapshot_ts": self._version,
            "writes": {},
            "savepoints": {},
        }
        return tx_id

    def put(self, tx_id: int, key: str, value: object) -> None:
        self._txs[tx_id]["writes"][key] = value

    def delete(self, tx_id: int, key: str) -> None:
        # Bug 1: pops from writes instead of recording a tombstone
        self._txs[tx_id]["writes"].pop(key, None)

    def savepoint(self, tx_id: int, name: str) -> None:
        # Bug 2: shallow reference instead of copy
        self._txs[tx_id]["savepoints"][name] = self._txs[tx_id]["writes"]

    def rollback_to(self, tx_id: int, name: str) -> None:
        self._txs[tx_id]["writes"] = self._txs[tx_id]["savepoints"][name]

    def get(self, tx_id: int, key: str):
        tx = self._txs[tx_id]
        if key in tx["writes"]:
            return tx["writes"][key]
        hist = self._history.get(key, [])
        # Bug 3: returns latest committed version ignoring snapshot_ts
        if hist:
            return hist[-1][1]
        return None

    def commit(self, tx_id: int) -> bool:
        tx = self._txs.pop(tx_id)
        # Bug 4: missing write-write conflict detection
        self._version += 1
        for k, v in tx["writes"].items():
            self._history.setdefault(k, []).append((self._version, v))
        return True

    def scan(self, tx_id: int, prefix: str = "") -> list[tuple[str, object]]:
        keys = set(self._history.keys()) | set(self._txs[tx_id]["writes"].keys())
        out = []
        # Bug 5: unsorted and includes None/tombstoned values
        for k in keys:
            if k.startswith(prefix):
                out.append((k, self.get(tx_id, k)))
        return out
"""

_TASK2_REF = """_TOMBSTONE = object()


class MVCCStore:
    def __init__(self):
        self._version = 0
        self._next_tx = 1
        self._history: dict[str, list[tuple[int, object]]] = {}
        self._txs: dict[int, dict] = {}

    def begin(self) -> int:
        tx_id = self._next_tx
        self._next_tx += 1
        self._txs[tx_id] = {
            "snapshot_ts": self._version,
            "writes": {},
            "savepoints": {},
        }
        return tx_id

    def put(self, tx_id: int, key: str, value: object) -> None:
        self._txs[tx_id]["writes"][key] = value

    def delete(self, tx_id: int, key: str) -> None:
        self._txs[tx_id]["writes"][key] = _TOMBSTONE

    def savepoint(self, tx_id: int, name: str) -> None:
        self._txs[tx_id]["savepoints"][name] = dict(self._txs[tx_id]["writes"])

    def rollback_to(self, tx_id: int, name: str) -> None:
        self._txs[tx_id]["writes"] = dict(self._txs[tx_id]["savepoints"][name])

    def _committed_at(self, key: str, snapshot_ts: int):
        hist = self._history.get(key, [])
        for ts, val in reversed(hist):
            if ts <= snapshot_ts:
                return val
        return _TOMBSTONE

    def get(self, tx_id: int, key: str):
        tx = self._txs[tx_id]
        if key in tx["writes"]:
            v = tx["writes"][key]
            return None if v is _TOMBSTONE else v
        v = self._committed_at(key, tx["snapshot_ts"])
        return None if v is _TOMBSTONE else v

    def commit(self, tx_id: int) -> bool:
        tx = self._txs.pop(tx_id)
        snap = tx["snapshot_ts"]
        for k in tx["writes"]:
            hist = self._history.get(k, [])
            if hist and hist[-1][0] > snap:
                return False
        if not tx["writes"]:
            return True
        self._version += 1
        for k, v in tx["writes"].items():
            self._history.setdefault(k, []).append((self._version, v))
        return True

    def scan(self, tx_id: int, prefix: str = "") -> list[tuple[str, object]]:
        keys = sorted(set(self._history.keys()) | set(self._txs[tx_id]["writes"].keys()))
        out = []
        for k in keys:
            if not k.startswith(prefix):
                continue
            v = self.get(tx_id, k)
            if v is not None:
                out.append((k, v))
        return out
"""

_TASK2_TESTS = """
def test_snapshot_isolation():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "x", 1)
    assert db.commit(t1) is True
    t2 = db.begin()
    t3 = db.begin()
    db.put(t3, "x", 2)
    assert db.commit(t3) is True
    assert db.get(t2, "x") == 1
    t4 = db.begin()
    assert db.get(t4, "x") == 2

def test_read_your_own_delete_tombstone():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "a", 10)
    db.commit(t1)
    t2 = db.begin()
    db.delete(t2, "a")
    assert db.get(t2, "a") is None
    assert db.commit(t2) is True
    t3 = db.begin()
    assert db.get(t3, "a") is None

def test_write_write_conflict_abort():
    db = MVCCStore()
    t0 = db.begin()
    db.put(t0, "k", "v0")
    db.commit(t0)
    t1 = db.begin()
    t2 = db.begin()
    db.put(t1, "k", "v1")
    db.put(t2, "k", "v2")
    assert db.commit(t1) is True
    assert db.commit(t2) is False
    t3 = db.begin()
    assert db.get(t3, "k") == "v1"

def test_disjoint_keys_no_conflict():
    db = MVCCStore()
    t1 = db.begin()
    t2 = db.begin()
    db.put(t1, "k1", 1)
    db.put(t2, "k2", 2)
    assert db.commit(t1) is True
    assert db.commit(t2) is True

def test_savepoint_rollback():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "a", 1)
    db.savepoint(t1, "sp1")
    db.put(t1, "a", 2)
    db.put(t1, "b", 99)
    db.rollback_to(t1, "sp1")
    assert db.get(t1, "a") == 1
    assert db.get(t1, "b") is None
    assert db.commit(t1) is True

def test_scan_sorted_and_excludes_deleted():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "u:3", "c")
    db.put(t1, "u:1", "a")
    db.put(t1, "u:2", "b")
    db.put(t1, "other", "x")
    db.commit(t1)
    t2 = db.begin()
    db.delete(t2, "u:2")
    db.put(t2, "u:0", "z")
    assert db.scan(t2, "u:") == [("u:0", "z"), ("u:1", "a"), ("u:3", "c")]

def test_delete_conflict_detection():
    db = MVCCStore()
    t0 = db.begin()
    db.put(t0, "k", 1)
    db.commit(t0)
    t1 = db.begin()
    t2 = db.begin()
    db.delete(t1, "k")
    db.put(t2, "k", 2)
    assert db.commit(t1) is True
    assert db.commit(t2) is False
"""


# =============================================================================
# TASK 3: Resource-Bounded Priority DAG Task Scheduler
# =============================================================================
_TASK3_SPEC = """Implement `DAGScheduler`:
1. `add_task(tid, deps=(), priority=0, cost=1)`: registers a task.
2. `has_cycle() -> bool`: detects ANY cycle (including self-loops and disconnected subgraphs).
3. `execute(max_cost, fail_set=()) -> dict`:
   - Raise `ValueError("cycle")` if `has_cycle()` is True or if any task depends on an unknown `tid`.
   - Raise `ValueError("cost")` if any task has `cost > max_cost`.
   - Runs in discrete waves. Each wave selects ready tasks (all deps DONE) ordered by `(-priority, tid)` greedily while `wave_cost + task.cost <= max_cost`.
   - Each task runs at most ONCE (diamond dependencies must NOT duplicate execution).
   - If a scheduled task is in `fail_set`, its status becomes `"FAILED"` and ALL its transitive dependents become `"SKIPPED"`, while independent branches continue executing normally!
   - Returns `{"waves": list[list[str]], "status": dict[str, str]}` where status values are `"DONE"`, `"FAILED"`, or `"SKIPPED"`."""

_TASK3_BUGGY = """class DAGScheduler:
    def __init__(self):
        self.tasks: dict[str, dict] = {}

    def add_task(self, tid: str, deps=(), priority: int = 0, cost: int = 1) -> None:
        self.tasks[tid] = {
            "deps": list(deps),
            "priority": int(priority),
            "cost": int(cost),
        }

    def has_cycle(self) -> bool:
        # Bug 1: only checks from tasks with no deps, missing disconnected cycles!
        roots = [t for t, d in self.tasks.items() if not d["deps"]]
        visited = set()
        stack = set()

        def dfs(u):
            visited.add(u)
            stack.add(u)
            for v, info in self.tasks.items():
                if u in info["deps"]:
                    if v in stack:
                        return True
                    if v not in visited and dfs(v):
                        return True
            stack.remove(u)
            return False

        for r in roots:
            if r not in visited and dfs(r):
                return True
        return False

    def execute(self, max_cost: int, fail_set=()) -> dict:
        if self.has_cycle():
            raise ValueError("cycle")
        fail_set = set(fail_set)
        status: dict[str, str] = {}
        waves: list[list[str]] = []

        while len(status) < len(self.tasks):
            ready = []
            for tid, info in self.tasks.items():
                if tid in status:
                    continue
                if all(status.get(dep) == "DONE" for dep in info["deps"]):
                    ready.append(tid)
            if not ready:
                break
            # Bug 2: sorts ascending priority instead of descending (-priority, tid)
            ready.sort(key=lambda t: (self.tasks[t]["priority"], t))
            wave = []
            used = 0
            for tid in ready:
                # Bug 3: allows exceeding max_cost on first or wrong check
                used += self.tasks[tid]["cost"]
                if used <= max_cost or not wave:
                    wave.append(tid)
            waves.append(wave)
            for tid in wave:
                if tid in fail_set:
                    status[tid] = "FAILED"
                    # Bug 4: aborts everything instead of skipping only transitive dependents
                    for other in self.tasks:
                        if other not in status:
                            status[other] = "SKIPPED"
                    return {"waves": waves, "status": status}
                else:
                    status[tid] = "DONE"
        return {"waves": waves, "status": status}
"""

_TASK3_REF = """class DAGScheduler:
    def __init__(self):
        self.tasks: dict[str, dict] = {}

    def add_task(self, tid: str, deps=(), priority: int = 0, cost: int = 1) -> None:
        self.tasks[tid] = {
            "deps": list(deps),
            "priority": int(priority),
            "cost": int(cost),
        }

    def has_cycle(self) -> bool:
        color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def dfs(u: str) -> bool:
            color[u] = 1
            for dep in self.tasks[u]["deps"]:
                if dep not in self.tasks:
                    continue
                c = color.get(dep, 0)
                if c == 1:
                    return True
                if c == 0 and dfs(dep):
                    return True
            color[u] = 2
            return False

        for tid in self.tasks:
            if color.get(tid, 0) == 0:
                if dfs(tid):
                    return True
        return False

    def execute(self, max_cost: int, fail_set=()) -> dict:
        for tid, info in self.tasks.items():
            for dep in info["deps"]:
                if dep not in self.tasks:
                    raise ValueError(f"cycle/unknown dep: {dep}")
            if info["cost"] > max_cost:
                raise ValueError("cost")
        if self.has_cycle():
            raise ValueError("cycle")

        fail_set = set(fail_set)
        status: dict[str, str] = {}
        waves: list[list[str]] = []

        while len(status) < len(self.tasks):
            # Mark any task with a FAILED or SKIPPED dependency as SKIPPED
            changed = True
            while changed:
                changed = False
                for tid, info in self.tasks.items():
                    if tid in status:
                        continue
                    if any(status.get(dep) in ("FAILED", "SKIPPED") for dep in info["deps"]):
                        status[tid] = "SKIPPED"
                        changed = True

            ready = [
                tid
                for tid, info in self.tasks.items()
                if tid not in status and all(status.get(dep) == "DONE" for dep in info["deps"])
            ]
            if not ready:
                break

            ready.sort(key=lambda t: (-self.tasks[t]["priority"], t))
            wave: list[str] = []
            used = 0
            for tid in ready:
                c = self.tasks[tid]["cost"]
                if used + c <= max_cost:
                    wave.append(tid)
                    used += c
            waves.append(wave)
            for tid in wave:
                status[tid] = "FAILED" if tid in fail_set else "DONE"

        return {"waves": waves, "status": status}
"""

_TASK3_TESTS = """
def test_disconnected_cycle_detection():
    s = DAGScheduler()
    s.add_task("ok")
    s.add_task("a", deps=["b"])
    s.add_task("b", deps=["a"])
    assert s.has_cycle() is True

def test_self_loop_detection():
    s = DAGScheduler()
    s.add_task("self", deps=["self"])
    assert s.has_cycle() is True

def test_priority_and_tie_breaking():
    s = DAGScheduler()
    s.add_task("b", priority=5, cost=2)
    s.add_task("a", priority=5, cost=2)
    s.add_task("c", priority=10, cost=2)
    res = s.execute(max_cost=4)
    assert res["waves"] == [["c", "a"], ["b"]]

def test_diamond_dedup():
    s = DAGScheduler()
    s.add_task("root", priority=1, cost=1)
    s.add_task("left", deps=["root"], priority=2, cost=1)
    s.add_task("right", deps=["root"], priority=1, cost=1)
    s.add_task("join", deps=["left", "right"], priority=1, cost=1)
    res = s.execute(max_cost=10)
    flat = [t for w in res["waves"] for t in w]
    assert flat.count("join") == 1
    assert res["waves"] == [["root"], ["left", "right"], ["join"]]

def test_failure_propagates_only_to_dependents():
    s = DAGScheduler()
    s.add_task("a", priority=10, cost=1)
    s.add_task("b", deps=["a"], priority=10, cost=1)
    s.add_task("c", deps=["b"], priority=10, cost=1)
    s.add_task("indep", priority=1, cost=1)
    res = s.execute(max_cost=10, fail_set={"a"})
    assert res["status"]["a"] == "FAILED"
    assert res["status"]["b"] == "SKIPPED"
    assert res["status"]["c"] == "SKIPPED"
    assert res["status"]["indep"] == "DONE"

def test_cost_exceeds_max_raises():
    s = DAGScheduler()
    s.add_task("big", cost=5)
    try:
        s.execute(max_cost=3)
        assert False, "should raise ValueError"
    except ValueError:
        pass

def test_resource_packing_skips_heavy_task_for_lighter():
    s = DAGScheduler()
    s.add_task("p1", priority=10, cost=3)
    s.add_task("p2", priority=9, cost=3)
    s.add_task("p3", priority=1, cost=2)
    res = s.execute(max_cost=5)
    assert res["waves"][0] == ["p1", "p3"]
    assert res["waves"][1] == ["p2"]
"""


# =============================================================================
# TASK 4: Double-Entry Multi-Currency Settlement Ledger
# =============================================================================
_TASK4_SPEC = """Implement `SettlementLedger`:
1. All money math uses `Decimal` with `ROUND_HALF_EVEN` quantized to `Decimal("0.01")` (never float!).
2. `post_transfer(tx_id, src, dst, amount, fx_rate) -> Decimal`:
   - `amount` and `fx_rate` must be > 0 (else `ValueError`), `src != dst` (else `ValueError`).
   - `base = (Decimal(str(amount)) * Decimal(str(fx_rate))).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)`.
   - Idempotency: if `tx_id` already exists with identical `(src, dst, Decimal(str(amount)), Decimal(str(fx_rate)))`, return the cached `base` without mutating balances. If `tx_id` exists with DIFFERENT parameters, raise `ValueError("idempotency mismatch")`.
   - Debits `src` by `base` and credits `dst` by `base`.
3. `partial_refund(refund_id, orig_tx_id, refund_amount) -> Decimal`:
   - Uses `orig_tx`'s exact `fx_rate`, quantized with `ROUND_HALF_EVEN` to 2 decimals.
   - Idempotent on identical `(refund_id, orig_tx_id, refund_amount)`; mismatch raises `ValueError`.
   - Cumulative refunded amount (in original currency) across all refunds for `orig_tx_id` MUST NOT exceed `orig_tx.amount` (else raise `ValueError` without mutating balances!).
   - Moves `refund_base` back from `dst` to `src`.
4. `balance(account) -> Decimal` and `is_conserved() -> bool` (sum of all balances == `Decimal("0.00")`)."""

_TASK4_BUGGY = """from decimal import Decimal, ROUND_HALF_EVEN


class SettlementLedger:
    def __init__(self):
        self._balances: dict[str, Decimal] = {}
        self._txs: dict[str, dict] = {}
        self._refunds: dict[str, dict] = {}

    def post_transfer(self, tx_id: str, src: str, dst: str, amount, fx_rate) -> Decimal:
        # Bug 1: float multiplication before Decimal causes rounding drift
        base = Decimal(str(round(float(amount) * float(fx_rate), 2)))
        if tx_id in self._txs:
            # Bug 2: ignores payload mismatch on duplicate tx_id
            return self._txs[tx_id]["base"]
        if src == dst or float(amount) <= 0 or float(fx_rate) <= 0:
            raise ValueError("invalid transfer")
        self._balances[src] = self._balances.get(src, Decimal("0.00")) - base
        self._balances[dst] = self._balances.get(dst, Decimal("0.00")) + base
        self._txs[tx_id] = {
            "src": src, "dst": dst,
            "amount": Decimal(str(amount)),
            "fx_rate": Decimal(str(fx_rate)),
            "base": base,
            "refunded": Decimal("0"),
        }
        return base

    def partial_refund(self, refund_id: str, orig_tx_id: str, refund_amount) -> Decimal:
        if orig_tx_id not in self._txs:
            raise ValueError("unknown tx")
        orig = self._txs[orig_tx_id]
        r_amt = Decimal(str(refund_amount))
        # Bug 3: checks r_amt <= orig["amount"] instead of cumulative refunded + r_amt
        if r_amt <= 0 or r_amt > orig["amount"]:
            raise ValueError("invalid refund")
        base = (r_amt * orig["fx_rate"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        # Bug 4: debits src and credits dst (wrong direction!)
        self._balances[orig["src"]] -= base
        self._balances[orig["dst"]] += base
        orig["refunded"] += r_amt
        self._refunds[refund_id] = {"orig": orig_tx_id, "amount": r_amt, "base": base}
        return base

    def balance(self, account: str) -> Decimal:
        return self._balances.get(account, Decimal("0.00"))

    def is_conserved(self) -> bool:
        return sum(self._balances.values(), Decimal("0.00")) == Decimal("0.00")
"""

_TASK4_REF = """from decimal import Decimal, ROUND_HALF_EVEN

_Q = Decimal("0.01")


class SettlementLedger:
    def __init__(self):
        self._balances: dict[str, Decimal] = {}
        self._txs: dict[str, dict] = {}
        self._refunds: dict[str, dict] = {}

    def post_transfer(self, tx_id: str, src: str, dst: str, amount, fx_rate) -> Decimal:
        amt = Decimal(str(amount))
        fx = Decimal(str(fx_rate))
        if tx_id in self._txs:
            prev = self._txs[tx_id]
            if (prev["src"], prev["dst"], prev["amount"], prev["fx_rate"]) != (src, dst, amt, fx):
                raise ValueError("idempotency mismatch")
            return prev["base"]
        if src == dst or amt <= 0 or fx <= 0:
            raise ValueError("invalid transfer")
        base = (amt * fx).quantize(_Q, rounding=ROUND_HALF_EVEN)
        self._balances[src] = self._balances.get(src, Decimal("0.00")) - base
        self._balances[dst] = self._balances.get(dst, Decimal("0.00")) + base
        self._txs[tx_id] = {
            "src": src,
            "dst": dst,
            "amount": amt,
            "fx_rate": fx,
            "base": base,
            "refunded": Decimal("0"),
        }
        return base

    def partial_refund(self, refund_id: str, orig_tx_id: str, refund_amount) -> Decimal:
        r_amt = Decimal(str(refund_amount))
        if refund_id in self._refunds:
            prev = self._refunds[refund_id]
            if prev["orig"] != orig_tx_id or prev["amount"] != r_amt:
                raise ValueError("idempotency mismatch")
            return prev["base"]
        if orig_tx_id not in self._txs:
            raise ValueError("unknown tx")
        orig = self._txs[orig_tx_id]
        if r_amt <= 0 or orig["refunded"] + r_amt > orig["amount"]:
            raise ValueError("invalid refund")
        base = (r_amt * orig["fx_rate"]).quantize(_Q, rounding=ROUND_HALF_EVEN)
        self._balances[orig["dst"]] = self._balances.get(orig["dst"], Decimal("0.00")) - base
        self._balances[orig["src"]] = self._balances.get(orig["src"], Decimal("0.00")) + base
        orig["refunded"] += r_amt
        self._refunds[refund_id] = {"orig": orig_tx_id, "amount": r_amt, "base": base}
        return base

    def balance(self, account: str) -> Decimal:
        return self._balances.get(account, Decimal("0.00"))

    def is_conserved(self) -> bool:
        return sum(self._balances.values(), Decimal("0.00")) == Decimal("0.00")
"""

_TASK4_TESTS = """
from decimal import Decimal

def test_exact_decimal_round_half_even():
    lg = SettlementLedger()
    # 1.005 * 1 = 1.005 -> banker's rounding (ROUND_HALF_EVEN) -> 1.00
    # 1.015 * 1 = 1.015 -> banker's rounding -> 1.02
    assert lg.post_transfer("t1", "a", "b", "1.005", "1") == Decimal("1.00")
    assert lg.post_transfer("t2", "a", "b", "1.015", "1") == Decimal("1.02")
    assert lg.is_conserved() is True

def test_idempotency_replay_and_mismatch():
    lg = SettlementLedger()
    b1 = lg.post_transfer("t1", "a", "b", "10.00", "1.5")
    b2 = lg.post_transfer("t1", "a", "b", "10.00", "1.5")
    assert b1 == b2 == Decimal("15.00")
    assert lg.balance("b") == Decimal("15.00")
    try:
        lg.post_transfer("t1", "a", "b", "12.00", "1.5")
        assert False, "must reject mismatched idempotency replay"
    except ValueError:
        pass

def test_partial_refund_direction_and_cumulative_cap():
    lg = SettlementLedger()
    lg.post_transfer("t1", "buyer", "seller", "100", "1.20")
    r1 = lg.partial_refund("r1", "t1", "60")
    assert r1 == Decimal("72.00")
    assert lg.balance("buyer") == Decimal("-48.00")
    assert lg.balance("seller") == Decimal("48.00")
    # Second refund of 50 exceeds remaining 40 -> must fail without mutating!
    try:
        lg.partial_refund("r2", "t1", "50")
        assert False, "must reject cumulative over-refund"
    except ValueError:
        pass
    assert lg.balance("buyer") == Decimal("-48.00")
    # Valid remaining refund of 40 succeeds
    assert lg.partial_refund("r3", "t1", "40") == Decimal("48.00")
    assert lg.balance("buyer") == Decimal("0.00")
    assert lg.is_conserved() is True

def test_refund_idempotency():
    lg = SettlementLedger()
    lg.post_transfer("t1", "a", "b", "50", "2.0")
    assert lg.partial_refund("r1", "t1", "20") == Decimal("40.00")
    assert lg.partial_refund("r1", "t1", "20") == Decimal("40.00")
    assert lg.balance("b") == Decimal("60.00")
    try:
        lg.partial_refund("r1", "t1", "25")
        assert False
    except ValueError:
        pass

def test_invalid_transfer_rejected():
    lg = SettlementLedger()
    for bad in [("t1", "a", "a", "10", "1"), ("t2", "a", "b", "-5", "1"), ("t3", "a", "b", "5", "0")]:
        try:
            lg.post_transfer(*bad)
            assert False
        except ValueError:
            pass
    assert lg.is_conserved() is True
"""


# =============================================================================
# TASK 5: Recursive-Descent Expression & Scoped-Let Evaluator
# =============================================================================
_TASK5_SPEC = """Implement `evaluate(expr: str, env: dict | None = None)`:
Supports:
1. Integers, identifiers (lookup in `env`), `True`, `False`, parentheses `(...)`.
2. Operators in exact Python precedence (lowest to highest):
   - `let <name> = <expr> in <expr>` (lexical scope: shadows `<name>` inside body WITHOUT mutating caller's `env`!)
   - `or` (short-circuit: if LHS is truthy, do NOT evaluate RHS!)
   - `and` (short-circuit: if LHS is falsy, do NOT evaluate RHS!)
   - `not` (unary prefix)
   - comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`
   - `+`, `-` (left-associative: `10 - 3 - 2 == 5`)
   - `*`, `//`, `%` (left-associative)
   - unary `-`, `+` (binds LOOSER than `**` on the left, so `-2 ** 2 == -4`, while `2 ** -1` or `--3 == 3` work!)
   - `**` (RIGHT-associative: `2 ** 3 ** 2 == 512`)
3. Raise `SyntaxError` on unexpected/trailing tokens."""

_TASK5_BUGGY = """import re

_TOKEN_RE = re.compile(
    r"\\s*(?:(\\d+)|(==|!=|<=|>=|\\*\\*|//|[+\\-*/%()=<>])|([A-Za-z_][A-Za-z0-9_]*))"
)


def _tokenize(src: str) -> list[str]:
    tokens = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Bad char at {pos}")
        tok = m.group(1) or m.group(2) or m.group(3)
        tokens.append(tok)
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], env: dict):
        self.tokens = tokens
        self.pos = 0
        self.env = env

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def eat(self, expected=None):
        tok = self.peek()
        if expected is not None and tok != expected:
            raise SyntaxError(f"Expected {expected}, got {tok}")
        self.pos += 1
        return tok

    def parse_expr(self):
        if self.peek() == "let":
            self.eat("let")
            name = self.eat()
            self.eat("=")
            val = self.parse_expr()
            self.eat("in")
            # Bug 1: mutates caller's env in-place!
            self.env[name] = val
            return self.parse_expr()
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.peek() == "or":
            self.eat("or")
            # Bug 2: eagerly evaluates RHS (no short-circuit!)
            right = self.parse_and()
            left = left or right
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.peek() == "and":
            self.eat("and")
            right = self.parse_not()
            left = left and right
        return left

    def parse_not(self):
        if self.peek() == "not":
            self.eat("not")
            return not self.parse_not()
        return self.parse_cmp()

    def parse_cmp(self):
        left = self.parse_add()
        if self.peek() in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()
            right = self.parse_add()
            if op == "==": return left == right
            if op == "!=": return left != right
            if op == "<": return left < right
            if op == "<=": return left <= right
            if op == ">": return left > right
            if op == ">=": return left >= right
        return left

    def parse_add(self):
        left = self.parse_mul()
        # Bug 3: recursive call makes subtraction right-associative!
        if self.peek() in ("+", "-"):
            op = self.eat()
            right = self.parse_add()
            return left + right if op == "+" else left - right
        return left

    def parse_mul(self):
        left = self.parse_pow()
        while self.peek() in ("*", "//", "%"):
            op = self.eat()
            right = self.parse_pow()
            if op == "*": left = left * right
            elif op == "//": left = left // right
            else: left = left % right
        return left

    def parse_pow(self):
        # Bug 4: parses unary inside atom -> -2 ** 2 becomes (-2)**2 = 4, and left-associative!
        left = self.parse_unary()
        while self.peek() == "**":
            self.eat("**")
            right = self.parse_unary()
            left = left ** right
        return left

    def parse_unary(self):
        if self.peek() == "-":
            self.eat("-")
            return -self.parse_unary()
        if self.peek() == "+":
            self.eat("+")
            return +self.parse_unary()
        return self.parse_atom()

    def parse_atom(self):
        tok = self.peek()
        if tok == "(":
            self.eat("(")
            val = self.parse_expr()
            self.eat(")")
            return val
        if tok == "True":
            self.eat()
            return True
        if tok == "False":
            self.eat()
            return False
        if tok is not None and tok.isdigit():
            self.eat()
            return int(tok)
        if tok is not None and tok.isidentifier():
            self.eat()
            return self.env[tok]
        raise SyntaxError(f"Unexpected token {tok}")


def evaluate(expr: str, env: dict | None = None):
    tokens = _tokenize(expr)
    p = _Parser(tokens, env if env is not None else {})
    res = p.parse_expr()
    if p.peek() is not None:
        raise SyntaxError(f"Trailing token {p.peek()}")
    return res
"""

_TASK5_REF = """import re

_TOKEN_RE = re.compile(
    r"\\s*(?:(\\d+)|(==|!=|<=|>=|\\*\\*|//|[+\\-*/%()=<>])|([A-Za-z_][A-Za-z0-9_]*))"
)


def _tokenize(src: str) -> list[str]:
    tokens = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Bad char at {pos}")
        tok = m.group(1) or m.group(2) or m.group(3)
        tokens.append(tok)
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], env: dict):
        self.tokens = tokens
        self.pos = 0
        self.env = dict(env)

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def eat(self, expected=None):
        tok = self.peek()
        if expected is not None and tok != expected:
            raise SyntaxError(f"Expected {expected}, got {tok}")
        self.pos += 1
        return tok

    def parse_expr(self, execute: bool = True):
        if self.peek() == "let":
            self.eat("let")
            name = self.eat()
            self.eat("=")
            val = self.parse_expr(execute)
            self.eat("in")
            old_env = self.env
            if execute:
                self.env = dict(old_env)
                self.env[name] = val
            try:
                return self.parse_expr(execute)
            finally:
                self.env = old_env
        return self.parse_or(execute)

    def parse_or(self, execute: bool = True):
        left = self.parse_and(execute)
        while self.peek() == "or":
            self.eat("or")
            if execute and bool(left):
                self.parse_and(False)
            else:
                right = self.parse_and(execute)
                if execute:
                    left = right
        return left

    def parse_and(self, execute: bool = True):
        left = self.parse_not(execute)
        while self.peek() == "and":
            self.eat("and")
            if execute and not bool(left):
                self.parse_not(False)
            else:
                right = self.parse_not(execute)
                if execute:
                    left = right
        return left

    def parse_not(self, execute: bool = True):
        if self.peek() == "not":
            self.eat("not")
            val = self.parse_not(execute)
            return (not val) if execute else None
        return self.parse_cmp(execute)

    def parse_cmp(self, execute: bool = True):
        left = self.parse_add(execute)
        if self.peek() in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()
            right = self.parse_add(execute)
            if not execute:
                return None
            if op == "==": return left == right
            if op == "!=": return left != right
            if op == "<": return left < right
            if op == "<=": return left <= right
            if op == ">": return left > right
            if op == ">=": return left >= right
        return left

    def parse_add(self, execute: bool = True):
        left = self.parse_mul(execute)
        while self.peek() in ("+", "-"):
            op = self.eat()
            right = self.parse_mul(execute)
            if execute:
                left = (left + right) if op == "+" else (left - right)
        return left

    def parse_mul(self, execute: bool = True):
        left = self.parse_unary(execute)
        while self.peek() in ("*", "//", "%"):
            op = self.eat()
            right = self.parse_unary(execute)
            if execute:
                if op == "*": left = left * right
                elif op == "//": left = left // right
                else: left = left % right
        return left

    def parse_unary(self, execute: bool = True):
        if self.peek() == "-":
            self.eat("-")
            val = self.parse_unary(execute)
            return (-val) if execute else None
        if self.peek() == "+":
            self.eat("+")
            val = self.parse_unary(execute)
            return (+val) if execute else None
        return self.parse_pow(execute)

    def parse_pow(self, execute: bool = True):
        base = self.parse_atom(execute)
        if self.peek() == "**":
            self.eat("**")
            exp = self.parse_unary(execute)
            return (base ** exp) if execute else None
        return base

    def parse_atom(self, execute: bool = True):
        tok = self.peek()
        if tok == "(":
            self.eat("(")
            val = self.parse_expr(execute)
            self.eat(")")
            return val
        if tok == "True":
            self.eat()
            return True
        if tok == "False":
            self.eat()
            return False
        if tok is not None and tok.isdigit():
            self.eat()
            return int(tok)
        if tok is not None and tok.isidentifier():
            self.eat()
            return self.env[tok] if execute else None
        raise SyntaxError(f"Unexpected token {tok}")


def evaluate(expr: str, env: dict | None = None):
    tokens = _tokenize(expr)
    p = _Parser(tokens, env if env is not None else {})
    res = p.parse_expr(True)
    if p.peek() is not None:
        raise SyntaxError(f"Trailing token {p.peek()}")
    return res
"""

_TASK5_TESTS = """
def test_left_associative_subtraction():
    assert evaluate("10 - 3 - 2") == 5
    assert evaluate("20 - 5 + 3 - 1") == 17

def test_right_associative_power():
    assert evaluate("2 ** 3 ** 2") == 512

def test_unary_minus_vs_power():
    assert evaluate("-2 ** 2") == -4
    assert evaluate("(-2) ** 2") == 4
    assert evaluate("--3") == 3
    assert evaluate("2 ** -0") == 1

def test_short_circuit_and_or():
    assert evaluate("False and (1 // 0 == 1)") is False
    assert evaluate("True or (1 // 0 == 1)") is True
    assert evaluate("(0 == 1) and (5 // 0)") is False

def test_let_lexical_scoping_no_mutation():
    env = {"x": 10}
    res = evaluate("(let x = 3 in x + 1) + x", env)
    assert res == 14
    assert env["x"] == 10

def test_nested_let_shadowing():
    assert evaluate("let x = 2 in (let x = x + 5 in x * 2) + x") == 16

def test_short_circuit_skips_undefined_var():
    assert evaluate("True or missing_var", {}) is True
    assert evaluate("False and missing_var", {}) is False
"""


# =============================================================================
# TASK 6: Byte-Bounded Pinned LRU+TTL Cache
# =============================================================================
_TASK6_SPEC = """Implement `PinnedLRUTTLCache(max_bytes)`:
1. Entry byte size = `len(key.encode("utf-8")) + len(value.encode("utf-8"))`.
2. `put(key, value, ttl, now, pinned=False)`:
   - First purge all expired entries (`now >= expires_at`).
   - Replacing an existing key updates its value, `expires_at = now + ttl`, `pinned`, recency, and `used_bytes` accurately.
   - If `needed_bytes > max_bytes`, evict least-recently-used **UNPINNED** entries (never evict pinned entries!).
   - ATOMICITY: if even after evicting all unpinned entries the new item still does not fit, raise `MemoryError` and leave the cache completely UNCHANGED (do not lose previously valid entries!).
3. `get(key, now) -> str | None`: returns value if present and `now < expires_at`, updates LRU recency WITHOUT extending `expires_at`. If expired, removes it and returns None.
4. `unpin(key)`: marks existing key unpinned.
5. `used_bytes() -> int`: exact sum of byte sizes of all non-expired entries currently stored."""

_TASK6_BUGGY = """from collections import OrderedDict


class PinnedLRUTTLCache:
    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._data: OrderedDict[str, dict] = OrderedDict()
        self._used = 0

    @staticmethod
    def _size(k: str, v: str) -> int:
        return len(k.encode("utf-8")) + len(v.encode("utf-8"))

    def _purge_expired(self, now: float) -> None:
        # Bug 1: uses > instead of >= (misses exact boundary expiration)
        expired = [k for k, e in self._data.items() if now > e["exp"]]
        for k in expired:
            e = self._data.pop(k)
            self._used -= e["size"]

    def get(self, key: str, now: float):
        self._purge_expired(now)
        if key not in self._data:
            return None
        e = self._data[key]
        self._data.move_to_end(key)
        # Bug 2: extends TTL on read!
        e["exp"] = now + e["ttl"]
        return e["val"]

    def put(self, key: str, value: str, ttl: float, now: float, pinned: bool = False) -> None:
        self._purge_expired(now)
        sz = self._size(key, value)
        # Bug 3: evicts pinned entries and mutates before checking if item can fit!
        while self._used + sz > self.max_bytes and self._data:
            _, old = self._data.popitem(last=False)
            self._used -= old["size"]
        if self._used + sz > self.max_bytes:
            raise MemoryError("cache full")
        # Bug 4: overwriting existing key leaks old size in self._used
        self._data[key] = {"val": value, "exp": now + ttl, "ttl": ttl, "pinned": pinned, "size": sz}
        self._data.move_to_end(key)
        self._used += sz

    def unpin(self, key: str) -> None:
        if key in self._data:
            self._data[key]["pinned"] = False

    def used_bytes(self) -> int:
        return self._used
"""

_TASK6_REF = """from collections import OrderedDict


class PinnedLRUTTLCache:
    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._data: OrderedDict[str, dict] = OrderedDict()
        self._used = 0

    @staticmethod
    def _size(k: str, v: str) -> int:
        return len(k.encode("utf-8")) + len(v.encode("utf-8"))

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, e in self._data.items() if now >= e["exp"]]
        for k in expired:
            e = self._data.pop(k)
            self._used -= e["size"]

    def get(self, key: str, now: float):
        self._purge_expired(now)
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]["val"]

    def put(self, key: str, value: str, ttl: float, now: float, pinned: bool = False) -> None:
        self._purge_expired(now)
        sz = self._size(key, value)
        existing_size = self._data[key]["size"] if key in self._data else 0
        target_used = self._used - existing_size + sz

        # Plan evictions without mutating yet (atomicity!)
        evict_keys = []
        freed = 0
        if target_used > self.max_bytes:
            for k, e in self._data.items():
                if k == key or e["pinned"]:
                    continue
                evict_keys.append(k)
                freed += e["size"]
                if target_used - freed <= self.max_bytes:
                    break
        if target_used - freed > self.max_bytes:
            raise MemoryError("cache full")

        for k in evict_keys:
            e = self._data.pop(k)
            self._used -= e["size"]
        if key in self._data:
            self._used -= self._data.pop(key)["size"]
        self._data[key] = {
            "val": value,
            "exp": now + ttl,
            "ttl": ttl,
            "pinned": pinned,
            "size": sz,
        }
        self._used += sz

    def unpin(self, key: str) -> None:
        if key in self._data:
            self._data[key]["pinned"] = False

    def used_bytes(self) -> int:
        return self._used
"""

_TASK6_TESTS = """
def test_fixed_ttl_not_extended_on_read():
    c = PinnedLRUTTLCache(100)
    c.put("k", "val", ttl=5.0, now=0.0)
    assert c.get("k", now=4.0) == "val"
    # Exact boundary now == 5.0 must expire
    assert c.get("k", now=5.0) is None
    assert c.used_bytes() == 0

def test_overwrite_updates_used_bytes():
    c = PinnedLRUTTLCache(20)
    c.put("a", "12345", ttl=10.0, now=0.0)  # 6 bytes
    c.put("a", "12", ttl=10.0, now=1.0)     # 3 bytes
    assert c.used_bytes() == 3
    assert c.get("a", now=2.0) == "12"

def test_pinned_never_evicted():
    c = PinnedLRUTTLCache(10)
    c.put("p", "1234", ttl=100.0, now=0.0, pinned=True)   # 5B
    c.put("u", "1234", ttl=100.0, now=1.0, pinned=False)  # 5B
    c.put("n", "1234", ttl=100.0, now=2.0, pinned=False)  # 5B -> must evict u, keep p
    assert c.get("p", now=3.0) == "1234"
    assert c.get("u", now=3.0) is None
    assert c.get("n", now=3.0) == "1234"

def test_atomic_memory_error_preserves_cache():
    c = PinnedLRUTTLCache(10)
    c.put("p", "12345", ttl=100.0, now=0.0, pinned=True)  # 6B
    c.put("u", "123", ttl=100.0, now=1.0, pinned=False)   # 4B
    # 7B item cannot fit because p(6B) is pinned -> must raise AND keep u intact!
    try:
        c.put("x", "123456", ttl=100.0, now=2.0)
        assert False, "expected MemoryError"
    except MemoryError:
        pass
    assert c.get("p", now=2.0) == "12345"
    assert c.get("u", now=2.0) == "123"
    assert c.used_bytes() == 10

def test_unpin_allows_eviction():
    c = PinnedLRUTTLCache(10)
    c.put("p", "12345", ttl=100.0, now=0.0, pinned=True)  # 6B
    c.unpin("p")
    c.put("x", "123456", ttl=100.0, now=1.0)              # 7B -> evicts p
    assert c.get("p", now=2.0) is None
    assert c.get("x", now=2.0) == "123456"
"""


# =============================================================================
# TASK 7: Half-Open [start, end) Priority Calendar Engine
# =============================================================================
_TASK7_SPEC = """Implement `PriorityCalendar`:
Stores non-overlapping half-open intervals `(start, end, tag, priority)` sorted by `start`.
1. `add(start, end, tag, priority=0)`:
   - Ignore if `start >= end`.
   - Higher `priority` wins on overlap; equal priority -> NEWER `add` wins.
   - Lower-priority existing intervals split cleanly around the new interval (keeping both left and right remainders!).
   - If an existing interval has STRICTLY HIGHER priority, the new interval only fills uncovered sub-segments around it!
   - Adjacent intervals with identical `(tag, priority)` MUST merge (`[1,3) + [3,5) -> [1,5)`).
2. `remove(start, end)`: removes `[start, end)` from all overlapping intervals (splitting if strictly inside).
3. `intervals() -> list[tuple[int, int, str, int]]`: returns sorted canonical intervals.
4. `gaps(start, end) -> list[tuple[int, int]]`: returns sorted uncovered sub-intervals within `[start, end)`."""

_TASK7_BUGGY = """class PriorityCalendar:
    def __init__(self):
        self._items: list[tuple[int, int, str, int]] = []

    def add(self, start: int, end: int, tag: str, priority: int = 0) -> None:
        if start >= end:
            return
        new_items = []
        # Bug 1: always overwrites existing intervals even if existing has higher priority!
        # Bug 2: drops right tail when new interval is strictly inside existing interval!
        for s, e, t, p in self._items:
            if e <= start or s >= end:
                new_items.append((s, e, t, p))
            else:
                if s < start:
                    new_items.append((s, start, t, p))
        new_items.append((start, end, tag, priority))
        new_items.sort()
        # Bug 3: fails to merge adjacent intervals with same (tag, priority)
        self._items = new_items

    def remove(self, start: int, end: int) -> None:
        if start >= end:
            return
        out = []
        for s, e, t, p in self._items:
            if e <= start or s >= end:
                out.append((s, e, t, p))
            elif s < start:
                # Bug 4: forgets right remainder when e > end
                out.append((s, start, t, p))
        self._items = out

    def intervals(self) -> list[tuple[int, int, str, int]]:
        return list(self._items)

    def gaps(self, start: int, end: int) -> list[tuple[int, int]]:
        if start >= end:
            return []
        out = []
        cur = start
        for s, e, _, _ in self._items:
            if e <= start or s >= end:
                continue
            if s > cur:
                out.append((cur, s))
            cur = max(cur, e)
        # Bug 5: misses trailing gap when cur < end
        return out
"""

_TASK7_REF = """class PriorityCalendar:
    def __init__(self):
        self._items: list[tuple[int, int, str, int]] = []

    def _merge(self, items: list[tuple[int, int, str, int]]) -> list[tuple[int, int, str, int]]:
        items.sort(key=lambda x: (x[0], x[1]))
        merged: list[tuple[int, int, str, int]] = []
        for s, e, t, p in items:
            if s >= e:
                continue
            if merged and merged[-1][1] == s and merged[-1][2] == t and merged[-1][3] == p:
                ps, _, pt, pp = merged[-1]
                merged[-1] = (ps, e, pt, pp)
            else:
                merged.append((s, e, t, p))
        return merged

    def add(self, start: int, end: int, tag: str, priority: int = 0) -> None:
        if start >= end:
            return
        out: list[tuple[int, int, str, int]] = []
        pending: list[tuple[int, int]] = [(start, end)]

        for s, e, t, p in self._items:
            if p > priority:
                # Existing strictly higher priority: keep existing, carve out of pending
                out.append((s, e, t, p))
                next_pending = []
                for ps, pe in pending:
                    if pe <= s or ps >= e:
                        next_pending.append((ps, pe))
                    else:
                        if ps < s:
                            next_pending.append((ps, s))
                        if pe > e:
                            next_pending.append((e, pe))
                pending = next_pending
            else:
                # New has >= priority: carve [start, end) out of existing
                if e <= start or s >= end:
                    out.append((s, e, t, p))
                else:
                    if s < start:
                        out.append((s, start, t, p))
                    if e > end:
                        out.append((end, e, t, p))

        for ps, pe in pending:
            out.append((ps, pe, tag, priority))
        self._items = self._merge(out)

    def remove(self, start: int, end: int) -> None:
        if start >= end:
            return
        out = []
        for s, e, t, p in self._items:
            if e <= start or s >= end:
                out.append((s, e, t, p))
            else:
                if s < start:
                    out.append((s, start, t, p))
                if e > end:
                    out.append((end, e, t, p))
        self._items = self._merge(out)

    def intervals(self) -> list[tuple[int, int, str, int]]:
        return list(self._items)

    def gaps(self, start: int, end: int) -> list[tuple[int, int]]:
        if start >= end:
            return []
        out = []
        cur = start
        for s, e, _, _ in self._items:
            if e <= start or s >= end:
                continue
            if s > cur:
                out.append((cur, min(s, end)))
            cur = max(cur, min(e, end))
        if cur < end:
            out.append((cur, end))
        return out
"""

_TASK7_TESTS = """
def test_adjacent_merge():
    cal = PriorityCalendar()
    cal.add(1, 3, "work", 1)
    cal.add(3, 5, "work", 1)
    assert cal.intervals() == [(1, 5, "work", 1)]

def test_high_priority_splits_low_priority():
    cal = PriorityCalendar()
    cal.add(0, 10, "low", 1)
    cal.add(3, 6, "high", 5)
    assert cal.intervals() == [(0, 3, "low", 1), (3, 6, "high", 5), (6, 10, "low", 1)]

def test_low_priority_fills_around_high_priority():
    cal = PriorityCalendar()
    cal.add(3, 6, "high", 5)
    cal.add(0, 10, "low", 1)
    assert cal.intervals() == [(0, 3, "low", 1), (3, 6, "high", 5), (6, 10, "low", 1)]

def test_equal_priority_newer_wins():
    cal = PriorityCalendar()
    cal.add(0, 10, "old", 2)
    cal.add(4, 7, "new", 2)
    assert cal.intervals() == [(0, 4, "old", 2), (4, 7, "new", 2), (7, 10, "old", 2)]

def test_remove_middle_splits():
    cal = PriorityCalendar()
    cal.add(0, 10, "a", 1)
    cal.remove(3, 7)
    assert cal.intervals() == [(0, 3, "a", 1), (7, 10, "a", 1)]

def test_gaps_leading_middle_trailing():
    cal = PriorityCalendar()
    cal.add(2, 4, "a", 1)
    cal.add(6, 8, "b", 1)
    assert cal.gaps(0, 10) == [(0, 2), (4, 6), (8, 10)]
    assert cal.gaps(3, 7) == [(4, 6)]
"""


# =============================================================================
# TASK 8: Segmented WAL/LSM Log Compactor with CRC Recovery & Tombstone GC
# =============================================================================
_TASK8_SPEC = """Implement `encode_record`, `recover_segment`, `read_key`, and `compact_segments`:
1. `encode_record(op, key, val="") -> str`:
   - `op` is `"PUT"` or `"DEL"`. Payload is `f"{op}|{key}|{val}"`.
   - Computes `crc = f"{zlib.crc32(payload.encode('utf-8')) & 0xffffffff:08x}"`.
   - Returns `f"{crc}|{payload}\n"`.
2. `recover_segment(raw: str) -> list[tuple[str, str, str]]`:
   - Parses lines in order. For each line (stripping trailing `\n`), splits into `crc, op, key, val` (4 fields, `maxsplit=3`).
   - Verifies CRC against `f"{op}|{key}|{val}"` and `op in ("PUT", "DEL")`.
   - CRASH-TAIL RECOVERY: at the FIRST malformed or bad-CRC line, STOP immediately and return all valid records before it (never skip bad records to read corrupt tail data!).
3. `read_key(segments: list[list[tuple[str, str, str]]], key: str) -> str | None`:
   - `segments` are ordered OLDEST to NEWEST; within each segment records are oldest to newest.
   - Returns the value of the newest record for `key`. If the newest record is `"DEL"`, MUST return `None` immediately (do not fall through to older segments!).
4. `compact_segments(segments, is_bottom_level: bool) -> list[tuple[str, str, str]]`:
   - Merges `segments` (oldest to newest), keeping only the NEWEST record per key, sorted ascending by `key`.
   - LSM TOMBSTONE INVARIANT: if `is_bottom_level` is `True`, drop `"DEL"` tombstones; if `is_bottom_level` is `False`, PRESERVE `"DEL"` tombstones so older lower levels are not resurrected!"""

_TASK8_BUGGY = """import zlib


def encode_record(op: str, key: str, val: str = "") -> str:
    payload = f"{op}|{key}|{val}"
    crc = f"{zlib.crc32(payload.encode('utf-8')) & 0xffffffff:08x}"
    return f"{crc}|{payload}\\n"


def recover_segment(raw: str) -> list[tuple[str, str, str]]:
    out = []
    for line in raw.splitlines():
        parts = line.split("|", 3)
        if len(parts) != 4:
            # Bug 1: continues past corrupt record instead of stopping at crash tail
            continue
        crc, op, key, val = parts
        payload = f"{op}|{key}|{val}"
        expected = f"{zlib.crc32(payload.encode('utf-8')) & 0xffffffff:08x}"
        if crc != expected or op not in ("PUT", "DEL"):
            continue
        out.append((op, key, val))
    return out


def read_key(segments: list[list[tuple[str, str, str]]], key: str):
    for seg in reversed(segments):
        for op, k, v in reversed(seg):
            if k == key and op == "PUT":
                # Bug 2: ignores DEL tombstones and falls through to older segments!
                return v
    return None


def compact_segments(segments: list[list[tuple[str, str, str]]], is_bottom_level: bool) -> list[tuple[str, str, str]]:
    latest: dict[str, tuple[str, str]] = {}
    # Bug 3: iterates newest-to-oldest overwriting newer records with older ones!
    for seg in reversed(segments):
        for op, k, v in seg:
            latest[k] = (op, v)
    out = []
    for k in sorted(latest):
        op, v = latest[k]
        # Bug 4: always drops DEL tombstones even when is_bottom_level=False!
        if op == "DEL":
            continue
        out.append((op, k, v))
    return out
"""

_TASK8_REF = """import zlib


def encode_record(op: str, key: str, val: str = "") -> str:
    payload = f"{op}|{key}|{val}"
    crc = f"{zlib.crc32(payload.encode('utf-8')) & 0xffffffff:08x}"
    return f"{crc}|{payload}\\n"


def recover_segment(raw: str) -> list[tuple[str, str, str]]:
    out = []
    for line in raw.splitlines():
        if not line:
            break
        parts = line.split("|", 3)
        if len(parts) != 4:
            break
        crc, op, key, val = parts
        if op not in ("PUT", "DEL"):
            break
        payload = f"{op}|{key}|{val}"
        expected = f"{zlib.crc32(payload.encode('utf-8')) & 0xffffffff:08x}"
        if crc != expected:
            break
        out.append((op, key, val))
    return out


def read_key(segments: list[list[tuple[str, str, str]]], key: str):
    for seg in reversed(segments):
        for op, k, v in reversed(seg):
            if k == key:
                return v if op == "PUT" else None
    return None


def compact_segments(segments: list[list[tuple[str, str, str]]], is_bottom_level: bool) -> list[tuple[str, str, str]]:
    latest: dict[str, tuple[str, str]] = {}
    for seg in segments:
        for op, k, v in seg:
            latest[k] = (op, v)
    out = []
    for k in sorted(latest):
        op, v = latest[k]
        if op == "DEL" and is_bottom_level:
            continue
        out.append((op, k, v))
    return out
"""

_TASK8_TESTS = """
def test_crash_tail_stops_at_first_corrupt_line():
    r1 = encode_record("PUT", "k1", "v1")
    r2 = "deadbeef|PUT|k2|corrupt\\n"
    r3 = encode_record("PUT", "k3", "v3")
    rec = recover_segment(r1 + r2 + r3)
    assert rec == [("PUT", "k1", "v1")]

def test_read_stops_at_tombstone():
    seg_old = [("PUT", "a", "1"), ("PUT", "b", "2")]
    seg_new = [("DEL", "a", "")]
    assert read_key([seg_old, seg_new], "a") is None
    assert read_key([seg_old, seg_new], "b") == "2"

def test_compact_keeps_newest_value():
    s1 = [("PUT", "k", "old"), ("PUT", "k", "mid")]
    s2 = [("PUT", "k", "new")]
    assert compact_segments([s1, s2], is_bottom_level=True) == [("PUT", "k", "new")]

def test_non_bottom_compact_preserves_tombstones_no_resurrection():
    l2 = [("PUT", "ghost", "alive")]
    l1_a = [("PUT", "ghost", "v2"), ("PUT", "keep", "ok")]
    l1_b = [("DEL", "ghost", "")]
    compacted_l1 = compact_segments([l1_a, l1_b], is_bottom_level=False)
    assert ("DEL", "ghost", "") in compacted_l1
    # Reading across [l2, compacted_l1] must NOT resurrect ghost!
    assert read_key([l2, compacted_l1], "ghost") is None
    assert read_key([l2, compacted_l1], "keep") == "ok"

def test_bottom_compact_drops_tombstones():
    s1 = [("PUT", "a", "1"), ("PUT", "b", "2")]
    s2 = [("DEL", "a", "")]
    assert compact_segments([s1, s2], is_bottom_level=True) == [("PUT", "b", "2")]

def test_values_with_pipe_character():
    raw = encode_record("PUT", "k", "a|b|c")
    assert recover_segment(raw) == [("PUT", "k", "a|b|c")]
"""


DEBUGGING_TASKS: list[DebuggingTask] = [
    DebuggingTask(
        task_id="rate_limiter",
        title="Hybrid Token-Bucket + Sliding-Window Rate Limiter",
        domain="systems_concurrency",
        spec=_TASK1_SPEC,
        buggy_code=_TASK1_BUGGY,
        reference_solution=_TASK1_REF,
        test_code=_TASK1_TESTS,
        test_names=(
            "test_basic_burst",
            "test_refill_up_to_burst_not_rate",
            "test_clock_skew_monotonic",
            "test_window_exact_boundary_expiration",
            "test_atomic_rejection_preserves_tokens",
            "test_tenant_isolation",
            "test_reset_tenant",
            "test_zero_cost_noop",
        ),
    ),
    DebuggingTask(
        task_id="mvcc_store",
        title="Snapshot-Isolated MVCC Store with Savepoints",
        domain="databases",
        spec=_TASK2_SPEC,
        buggy_code=_TASK2_BUGGY,
        reference_solution=_TASK2_REF,
        test_code=_TASK2_TESTS,
        test_names=(
            "test_snapshot_isolation",
            "test_read_your_own_delete_tombstone",
            "test_write_write_conflict_abort",
            "test_disjoint_keys_no_conflict",
            "test_savepoint_rollback",
            "test_scan_sorted_and_excludes_deleted",
            "test_delete_conflict_detection",
        ),
    ),
    DebuggingTask(
        task_id="dag_scheduler",
        title="Resource-Bounded Priority DAG Scheduler",
        domain="distributed_systems",
        spec=_TASK3_SPEC,
        buggy_code=_TASK3_BUGGY,
        reference_solution=_TASK3_REF,
        test_code=_TASK3_TESTS,
        test_names=(
            "test_disconnected_cycle_detection",
            "test_self_loop_detection",
            "test_priority_and_tie_breaking",
            "test_diamond_dedup",
            "test_failure_propagates_only_to_dependents",
            "test_cost_exceeds_max_raises",
            "test_resource_packing_skips_heavy_task_for_lighter",
        ),
    ),
    DebuggingTask(
        task_id="settlement_ledger",
        title="Double-Entry Multi-Currency Settlement Ledger",
        domain="fintech",
        spec=_TASK4_SPEC,
        buggy_code=_TASK4_BUGGY,
        reference_solution=_TASK4_REF,
        test_code=_TASK4_TESTS,
        test_names=(
            "test_exact_decimal_round_half_even",
            "test_idempotency_replay_and_mismatch",
            "test_partial_refund_direction_and_cumulative_cap",
            "test_refund_idempotency",
            "test_invalid_transfer_rejected",
        ),
    ),
    DebuggingTask(
        task_id="expr_evaluator",
        title="Recursive-Descent Expression & Scoped-Let Evaluator",
        domain="compilers",
        spec=_TASK5_SPEC,
        buggy_code=_TASK5_BUGGY,
        reference_solution=_TASK5_REF,
        test_code=_TASK5_TESTS,
        test_names=(
            "test_left_associative_subtraction",
            "test_right_associative_power",
            "test_unary_minus_vs_power",
            "test_short_circuit_and_or",
            "test_let_lexical_scoping_no_mutation",
            "test_nested_let_shadowing",
            "test_short_circuit_skips_undefined_var",
        ),
    ),
    DebuggingTask(
        task_id="lru_ttl_cache",
        title="Byte-Bounded Pinned LRU+TTL Cache",
        domain="caching",
        spec=_TASK6_SPEC,
        buggy_code=_TASK6_BUGGY,
        reference_solution=_TASK6_REF,
        test_code=_TASK6_TESTS,
        test_names=(
            "test_fixed_ttl_not_extended_on_read",
            "test_overwrite_updates_used_bytes",
            "test_pinned_never_evicted",
            "test_atomic_memory_error_preserves_cache",
            "test_unpin_allows_eviction",
        ),
    ),
    DebuggingTask(
        task_id="priority_calendar",
        title="Half-Open Priority Interval Calendar Engine",
        domain="algorithms",
        spec=_TASK7_SPEC,
        buggy_code=_TASK7_BUGGY,
        reference_solution=_TASK7_REF,
        test_code=_TASK7_TESTS,
        test_names=(
            "test_adjacent_merge",
            "test_high_priority_splits_low_priority",
            "test_low_priority_fills_around_high_priority",
            "test_equal_priority_newer_wins",
            "test_remove_middle_splits",
            "test_gaps_leading_middle_trailing",
        ),
    ),
    DebuggingTask(
        task_id="wal_compactor",
        title="Segmented WAL/LSM Log Compactor",
        domain="storage_engines",
        spec=_TASK8_SPEC,
        buggy_code=_TASK8_BUGGY,
        reference_solution=_TASK8_REF,
        test_code=_TASK8_TESTS,
        test_names=(
            "test_crash_tail_stops_at_first_corrupt_line",
            "test_read_stops_at_tombstone",
            "test_compact_keeps_newest_value",
            "test_non_bottom_compact_preserves_tombstones_no_resurrection",
            "test_bottom_compact_drops_tombstones",
            "test_values_with_pipe_character",
        ),
    ),
]


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_module(response_text: str) -> str:
    """Extract the largest fenced Python code block from model output."""
    matches = _CODE_BLOCK_RE.findall(response_text or "")
    if matches:
        # Prefer the longest code block (complete module)
        return max(matches, key=len).strip()
    # Fallback: if model started a fenced block that hit max_new_tokens
    if "```python" in (response_text or ""):
        return response_text.split("```python", 1)[1].strip()
    return (response_text or "").strip()


@dataclass
class VerificationResult:
    syntax_valid: bool
    passed_tests: list[str]
    failed_tests: list[str]
    error_messages: dict[str, str]
    total_tests: int
    pass_rate: float
    all_passed: bool
    failure_signature: str
    short_diagnosis: str
    formatted_feedback: str


def evaluate_candidate_code(code: str, task: DebuggingTask) -> VerificationResult:
    """Deterministically verify candidate Python code via AST + isolated unit tests."""
    total = len(task.test_names)
    try:
        ast.parse(code)
    except SyntaxError as exc:
        msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        sig = hashlib.sha1(f"SYNTAX|{exc.msg}".encode("utf-8")).hexdigest()[:12]
        return VerificationResult(
            syntax_valid=False,
            passed_tests=[],
            failed_tests=list(task.test_names),
            error_messages={"__syntax__": msg},
            total_tests=total,
            pass_rate=0.0,
            all_passed=False,
            failure_signature=sig,
            short_diagnosis=msg,
            formatted_feedback=(
                f"VERIFIER RESULT: 0/{total} passed (SYNTAX ERROR).\n"
                f"{msg}\nPlease fix the syntax error and output the complete module."
            ),
        )

    ns: dict[str, Any] = {}
    try:
        exec(compile(code, f"<{task.task_id}>", "exec"), ns, ns)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        sig = hashlib.sha1(f"IMPORT|{type(exc).__name__}|{exc}".encode("utf-8")).hexdigest()[:12]
        return VerificationResult(
            syntax_valid=True,
            passed_tests=[],
            failed_tests=list(task.test_names),
            error_messages={"__exec__": msg},
            total_tests=total,
            pass_rate=0.0,
            all_passed=False,
            failure_signature=sig,
            short_diagnosis=msg,
            formatted_feedback=(
                f"VERIFIER RESULT: 0/{total} passed (MODULE LOAD ERROR).\n{msg}"
            ),
        )

    # Load test functions into same namespace
    exec(compile(task.test_code, f"<{task.task_id}_tests>", "exec"), ns, ns)

    passed: list[str] = []
    failed: list[str] = []
    errors: dict[str, str] = {}
    for tname in task.test_names:
        fn = ns[tname]
        try:
            fn()
            passed.append(tname)
        except Exception as exc:
            failed.append(tname)
            tb_lines = traceback.format_exception_only(type(exc), exc)
            err_str = "".join(tb_lines).strip()
            errors[tname] = err_str

    pass_rate = len(passed) / max(1, total)
    all_passed = len(failed) == 0
    sig_raw = "|".join(f"{t}:{errors[t].split(':', 1)[0]}" for t in sorted(failed))
    sig = hashlib.sha1(sig_raw.encode("utf-8")).hexdigest()[:12] if failed else "PASS"

    if all_passed:
        short_diag = "ALL TESTS PASSED"
        feedback = f"VERIFIER RESULT: {len(passed)}/{total} PASSED (100%)."
    else:
        first_t = failed[0]
        short_diag = f"{first_t} -> {errors[first_t]}"
        fail_lines = [f"  - FAIL {t}: {errors[t]}" for t in failed]
        feedback = (
            f"VERIFIER RESULT: {len(passed)}/{total} passed, {len(failed)} failed.\n"
            f"Passing: {', '.join(passed) if passed else 'none'}\n"
            f"Failing:\n" + "\n".join(fail_lines)
        )

    return VerificationResult(
        syntax_valid=True,
        passed_tests=passed,
        failed_tests=failed,
        error_messages=errors,
        total_tests=total,
        pass_rate=pass_rate,
        all_passed=all_passed,
        failure_signature=sig,
        short_diagnosis=short_diag,
        formatted_feedback=feedback,
    )


def _approx_tokens(messages: list[dict[str, str]], tokenizer: Optional[Any] = None) -> int:
    text = "\n".join(m.get("content", "") for m in messages)
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, len(text) // 4)


def run_debugging_task(
    task: DebuggingTask,
    config: VGDConfig,
    adapter: Optional[Any] = None,
    generate_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Run one multi-turn debugging episode under the specified VGDConfig mode.

    Pass either a live ``adapter`` (BackboneAdapter on GPU) or a ``generate_fn``
    (for fast local unit testing without torch).
    """
    init_ver = evaluate_candidate_code(task.buggy_code, task)

    task_prompt = (
        f"## Task: {task.title} (`{task.task_id}`)\n\n"
        f"### Specification\n{task.spec}\n\n"
        f"### Initial Buggy Module\n```python\n{task.buggy_code}\n```\n\n"
        f"### Initial Verifier Output\n{init_ver.formatted_feedback}\n\n"
        "Provide the complete fixed Python module inside a single ```python ... ``` block."
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": DEBUGGER_SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]

    folder = DeadBranchContextFolder(
        system_prompt=DEBUGGER_SYSTEM_PROMPT,
        task_prompt=f"## Task: {task.title}\n\n### Specification\n{task.spec}",
        initial_code=task.buggy_code,
        config=config,
    )
    folder.best_passed_count = len(init_ver.passed_tests)
    folder.best_passed_tests = list(init_ver.passed_tests)
    folder.best_failed_tests = list(init_ver.failed_tests)

    repulsion_bank = NullspaceRepulsionBank(config=config, adapter=adapter)
    syntax_gate = SyntaxTokenGate(
        tokenizer=getattr(adapter, "tokenizer", None) if adapter is not None else None,
        enabled=config.enable_syntax_gate,
    )

    hook_mgr: Optional[VerifierDebuggerHookManager] = None
    ref_residuals: Optional[dict[int, Any]] = None
    if adapter is not None:
        hook_mgr = VerifierDebuggerHookManager(
            adapter=adapter,
            config=config,
            repulsion_bank=repulsion_bank,
            syntax_gate=syntax_gate,
        )
        hook_mgr.attach()

    turns_log: list[dict[str, Any]] = []
    solved_turn: Optional[int] = None
    prev_passed_set: set[str] = set(init_ver.passed_tests)
    regression_count = 0
    stagnation_turns = 0
    syntax_valid_turns = 0
    context_tokens_list: list[int] = []

    try:
        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            ctx_toks = _approx_tokens(
                messages, getattr(adapter, "tokenizer", None) if adapter is not None else None
            )
            context_tokens_list.append(ctx_toks)

            # Generate candidate patch
            if generate_fn is not None:
                raw_response = generate_fn(messages)
                mean_res = None
                gated_off = 0
                steered_steps = 0
                gen_toks = max(1, len(raw_response) // 4)
            elif adapter is not None and hook_mgr is not None:
                hook_mgr.reset_decode_accumulators()
                hook_mgr.state.active = True
                hook_mgr.state.capture_only = False
                proc = hook_mgr.make_token_tracker_logits_processor()
                raw_response = _adapter_generate_with_processor(
                    adapter=adapter,
                    messages=messages,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    logits_processor=proc,
                )
                hook_mgr.state.active = False
                mean_res = hook_mgr.mean_decode_residuals()
                gated_off = hook_mgr.state.gated_off_steps
                steered_steps = hook_mgr.state.steered_steps
                gen_toks = max(1, hook_mgr.state.decode_token_count)
                # Capture Turn-1 residual mean as clean baseline if none set yet
                if ref_residuals is None and mean_res:
                    ref_residuals = mean_res
            else:
                raise ValueError("Must provide either adapter or generate_fn")

            latency_s = time.perf_counter() - t0
            code = extract_python_module(raw_response)
            ver = evaluate_candidate_code(code, task)

            if ver.syntax_valid:
                syntax_valid_turns += 1

            # Check regressions against previously passing tests
            cur_passed_set = set(ver.passed_tests)
            regressed_tests = sorted(prev_passed_set - cur_passed_set)
            had_regression = len(regressed_tests) > 0
            if had_regression:
                regression_count += 1

            best_before = folder.best_passed_count
            bank_info = repulsion_bank.update_from_verifier(
                passed_count=len(ver.passed_tests),
                best_passed_before=best_before,
                failure_signature=ver.failure_signature,
                failed_residuals=mean_res if not ver.all_passed else None,
                ref_residuals=ref_residuals,
            )
            if not bank_info["made_progress"] and not ver.all_passed:
                stagnation_turns += 1
            if ver.syntax_valid and len(ver.passed_tests) > best_before and mean_res:
                # Update reference baseline to the improved hypothesis state!
                ref_residuals = mean_res

            fold_info = folder.record_outcome(
                turn=turn,
                candidate_code=code,
                syntax_valid=ver.syntax_valid,
                passed_count=len(ver.passed_tests),
                total_tests=ver.total_tests,
                passed_tests=ver.passed_tests,
                failed_tests=ver.failed_tests,
                short_diagnosis=ver.short_diagnosis,
                signature=ver.failure_signature,
            )

            folded_this_turn = False
            if ver.all_passed:
                solved_turn = turn
            else:
                if folder.should_fold(
                    regressed=fold_info["regressed"] or had_regression,
                    stagnation_count=bank_info["stagnation_count"],
                    approx_context_tokens=ctx_toks,
                ):
                    messages = folder.build_folded_messages(ver.formatted_feedback)
                    folded_this_turn = True
                else:
                    messages.append({"role": "assistant", "content": raw_response})
                    extra_prompt = ""
                    if config.mode == "reflexion_summary":
                        extra_prompt = (
                            "\nFirst write 2 concise bullet points diagnosing why your "
                            "previous patch failed and which invariant was violated, "
                            "then output the complete corrected Python module."
                        )
                    reg_note = (
                        f"\nWARNING: You regressed previously passing tests: {', '.join(regressed_tests)}."
                        if regressed_tests
                        else ""
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"{ver.formatted_feedback}{reg_note}{extra_prompt}\n"
                                "Output the complete corrected Python module inside a single ```python ... ``` block."
                            ),
                        }
                    )

            prev_passed_set = cur_passed_set if ver.syntax_valid else prev_passed_set

            turns_log.append(
                {
                    "turn": turn,
                    "context_tokens": ctx_toks,
                    "generated_tokens": gen_toks,
                    "latency_s": round(latency_s, 3),
                    "syntax_valid": ver.syntax_valid,
                    "passed_count": len(ver.passed_tests),
                    "total_tests": ver.total_tests,
                    "pass_rate": round(ver.pass_rate, 4),
                    "all_passed": ver.all_passed,
                    "failed_tests": ver.failed_tests,
                    "regressed_tests": regressed_tests,
                    "failure_signature": ver.failure_signature,
                    "short_diagnosis": ver.short_diagnosis,
                    "stagnation_count": bank_info["stagnation_count"],
                    "repulsion_gain": round(bank_info["repulsion_gain"], 4),
                    "bank_rank": bank_info["bank_rank"],
                    "folded_after_turn": folded_this_turn,
                    "gated_off_steps": gated_off,
                    "steered_steps": steered_steps,
                    "raw_response": raw_response,
                    "extracted_code": code,
                }
            )
            if ver.all_passed:
                break
    finally:
        if hook_mgr is not None:
            hook_mgr.detach()

    n_turns = len(turns_log)
    return {
        "task_id": task.task_id,
        "title": task.title,
        "domain": task.domain,
        "mode": config.mode,
        "solved": solved_turn is not None,
        "solved_turn": solved_turn,
        "turns_used": n_turns,
        "initial_pass_rate": round(init_ver.pass_rate, 4),
        "best_pass_rate": round(folder.best_passed_count / max(1, init_ver.total_tests), 4),
        "final_pass_rate": turns_log[-1]["pass_rate"] if turns_log else 0.0,
        "syntax_valid_rate": round(syntax_valid_turns / max(1, n_turns), 4),
        "stagnation_rate": round(stagnation_turns / max(1, n_turns), 4),
        "regression_rate": round(regression_count / max(1, n_turns), 4),
        "total_folds": folder.fold_count,
        "total_generated_tokens": sum(t["generated_tokens"] for t in turns_log),
        "mean_context_tokens": round(sum(context_tokens_list) / max(1, len(context_tokens_list)), 1),
        "max_context_tokens": max(context_tokens_list) if context_tokens_list else 0,
        "turns": turns_log,
    }


def _adapter_generate_with_processor(
    adapter: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    logits_processor: Any,
) -> str:
    """Run adapter generation while passing a HuggingFace LogitsProcessor for token tracking."""
    import torch

    prompt_text = adapter.format_chat(messages, add_generation_prompt=True)
    enc = adapter.tokenizer(prompt_text, return_tensors="pt", truncation=True)
    enc = {k: v.to(adapter.device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": adapter.tokenizer.pad_token_id or adapter.tokenizer.eos_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
    if logits_processor is not None:
        try:
            from transformers import LogitsProcessorList  # type: ignore

            gen_kwargs["logits_processor"] = LogitsProcessorList([logits_processor])
        except Exception:
            pass

    with torch.no_grad():
        out_ids = adapter.model.generate(**enc, **gen_kwargs)
    new_tokens = out_ids[0, prompt_len:]
    return adapter.tokenizer.decode(new_tokens, skip_special_tokens=True)


def aggregate_benchmark_results(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-mode summary metrics across debugging episodes."""
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_mode.setdefault(ep["mode"], []).append(ep)

    summary: dict[str, dict[str, Any]] = {}
    for mode, eps in by_mode.items():
        n = len(eps)
        solved_eps = [e for e in eps if e["solved"]]
        summary[mode] = {
            "n_tasks": n,
            "solve_rate": round(len(solved_eps) / max(1, n), 4),
            "solved_count": len(solved_eps),
            "mean_best_pass_rate": round(sum(e["best_pass_rate"] for e in eps) / max(1, n), 4),
            "mean_final_pass_rate": round(sum(e["final_pass_rate"] for e in eps) / max(1, n), 4),
            "mean_syntax_valid_rate": round(sum(e["syntax_valid_rate"] for e in eps) / max(1, n), 4),
            "mean_stagnation_rate": round(sum(e["stagnation_rate"] for e in eps) / max(1, n), 4),
            "mean_regression_rate": round(sum(e["regression_rate"] for e in eps) / max(1, n), 4),
            "mean_turns_used": round(sum(e["turns_used"] for e in eps) / max(1, n), 2),
            "mean_folds": round(sum(e["total_folds"] for e in eps) / max(1, n), 2),
            "mean_context_tokens": round(sum(e["mean_context_tokens"] for e in eps) / max(1, n), 1),
        }
    return summary


def run_debugging_benchmark(
    modes: list[str],
    output_dir: str | Path,
    model_tag: str = "mock",
    adapter: Optional[Any] = None,
    generate_fn_factory: Optional[Callable[[DebuggingTask, VGDConfig], Callable[[list[dict[str, str]]], str]]] = None,
    task_ids: Optional[list[str]] = None,
    max_turns: int = 8,
    config_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the full Regime D debugging benchmark with per-(task, mode) resume."""
    out_path = Path(output_dir)
    ep_dir = out_path / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    selected_tasks = (
        [t for t in DEBUGGING_TASKS if t.task_id in set(task_ids)]
        if task_ids is not None
        else list(DEBUGGING_TASKS)
    )

    episodes: list[dict[str, Any]] = []
    overrides = config_overrides or {}

    for mode in modes:
        for task in selected_tasks:
            ckpt = ep_dir / f"{task.task_id}__{mode}.json"
            if ckpt.exists():
                ep = json.loads(ckpt.read_text(encoding="utf-8"))
                episodes.append(ep)
                print(
                    f"[RESUME] {task.task_id:18s} | {mode:22s} | "
                    f"solved={ep['solved']} best={ep['best_pass_rate']:.2f} "
                    f"turns={ep['turns_used']} ctx={ep['mean_context_tokens']:.0f}"
                )
                continue

            cfg = VGDConfig.for_mode(mode, **overrides)
            gen_fn = generate_fn_factory(task, cfg) if generate_fn_factory is not None else None
            ep = run_debugging_task(
                task=task,
                config=cfg,
                adapter=adapter,
                generate_fn=gen_fn,
                max_turns=max_turns,
            )
            ckpt.write_text(json.dumps(ep, indent=2), encoding="utf-8")
            episodes.append(ep)
            print(
                f"[DONE]   {task.task_id:18s} | {mode:22s} | "
                f"solved={ep['solved']} best={ep['best_pass_rate']:.2f} "
                f"syntax={ep['syntax_valid_rate']:.2f} stag={ep['stagnation_rate']:.2f} "
                f"folds={ep['total_folds']} ctx={ep['mean_context_tokens']:.0f}"
            )

    summary = aggregate_benchmark_results(episodes)
    safe_tag = model_tag.replace("/", "_")
    summary_payload = {
        "model": model_tag,
        "max_turns": max_turns,
        "task_ids": [t.task_id for t in selected_tasks],
        "modes": modes,
        "summary": summary,
        "episodes_meta": [
            {k: v for k, v in ep.items() if k != "turns"} for ep in episodes
        ],
    }
    summary_path = out_path / f"summary_{safe_tag}.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
