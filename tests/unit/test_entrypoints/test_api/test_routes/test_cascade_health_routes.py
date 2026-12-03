"""Cascade-health surfacing on ``GET /health``.

The route reads the running :class:`CascadeOrchestrator` through
``application.ops.cascade_health()``. These tests inject an autospec
orchestrator into a real ``OpsService`` so the route
logic is exercised without booting sqlite / lancedb / the worker.
Cascade degradation is surfaced *only* here (a readiness signal), never
on the write DTOs — a degraded projection does not change what ``/add``
returns.
"""

from __future__ import annotations

import asyncio
import dataclasses
import unittest.mock as mock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from everos import __version__
from everos.entrypoints.api.routes.health import router as health_router
from everos.infra.cascade import CascadeHealth, CascadeOrchestrator
from everos.service.memory import QueueHealth
from everos.service.ops._health import QueueHealthProbe, health_report
from tests.fakes import make_application
from tests.fakes.application import _ALL_CAPABILITIES, StubAdmin, make_ops


def _healthy() -> CascadeHealth:
    return CascadeHealth(
        healthy=True,
        reasons=[],
        pending=0,
        failed_permanent=0,
        failed_retryable=0,
        drain_consecutive_failures=0,
        unrecoverable_total=0,
        optimize_failure_streak=0,
        prune_stale_seconds=0.0,
        index_rows={"episode": 1060, "atomic_fact": 4200},
        index_emptied=False,
    )


def _degraded() -> CascadeHealth:
    return CascadeHealth(
        healthy=False,
        reasons=["version cleanup stalled (1200s since last prune — disk may grow)"],
        pending=42,
        failed_permanent=3,
        failed_retryable=0,
        drain_consecutive_failures=0,
        unrecoverable_total=3,
        optimize_failure_streak=0,
        prune_stale_seconds=1200.0,
        index_rows={"episode": 1060, "atomic_fact": 4200},
        index_emptied=False,
    )


def _emptied() -> CascadeHealth:
    """The #501 state: the pipeline is fine, the store it filled is gone."""
    return CascadeHealth(
        healthy=True,
        reasons=[],
        pending=0,
        failed_permanent=0,
        failed_retryable=0,
        drain_consecutive_failures=0,
        unrecoverable_total=0,
        optimize_failure_streak=0,
        prune_stale_seconds=0.0,
        index_rows={"episode": 0, "atomic_fact": 0},
        index_emptied=True,
    )


def _orch(health: CascadeHealth) -> mock.MagicMock:
    """An autospec orchestrator — ``isinstance(_, CascadeOrchestrator)`` holds."""
    orch = mock.create_autospec(CascadeOrchestrator, instance=True)
    orch.health.return_value = health  # create_autospec makes this an AsyncMock
    return orch


def _client(
    orch: object | None, *, queue_health: QueueHealthProbe | None = None
) -> AsyncClient:
    app = FastAPI()
    app.include_router(health_router)
    app.state.application = make_application(
        ops=make_ops(cascade=orch, queue_health=queue_health)
    )
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_health_without_cascade_is_plain_liveness() -> None:
    """No cascade lifespan → plain 200 liveness, no cascade block."""
    async with _client(None) as c:
        resp = await c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["cascade"] is None  # no cascade lifespan → block omitted


async def test_health_healthy_cascade() -> None:
    async with _client(_orch(_healthy())) as c:
        resp = await c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["cascade"]["healthy"] is True
    assert body["cascade"]["reasons"] == []
    assert body["cascade"]["index_rows"] == {"episode": 1060, "atomic_fact": 4200}
    assert body["cascade"]["index_emptied"] is False


async def test_health_reports_an_emptied_index_without_flipping_healthy() -> None:
    """Issue #501 surfaces as a count and a flag, not as a readiness failure.

    Deliberate, and the reason is in ``CascadeHealth``: the counts are a
    startup snapshot, so a verdict derived from them could not clear after a
    rebuild until the process restarted. Alerting keys off ``healthy``; this
    gives an operator the two numbers that make the state obvious instead.
    Asserting ``healthy is True`` here is the point -- it pins a choice that
    would otherwise look like an oversight to the next reader.
    """
    async with _client(_orch(_emptied())) as c:
        resp = await c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["cascade"]["index_emptied"] is True
    assert body["cascade"]["index_rows"] == {"episode": 0, "atomic_fact": 0}
    assert body["cascade"]["healthy"] is True
    assert body["cascade"]["reasons"] == []


async def test_health_degraded_stays_200_but_flags_cascade() -> None:
    """Degraded cascade must NOT fail liveness (no crash-loop) — the
    readiness signal lives in the cascade block."""
    async with _client(_orch(_degraded())) as c:
        resp = await c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["cascade"]["healthy"] is False
    assert body["cascade"]["failed_permanent"] == 3
    assert body["cascade"]["prune_stale_seconds"] == 1200.0
    assert any("cleanup stalled" in r for r in body["cascade"]["reasons"])


async def test_health_probe_exception_stays_200_and_flags_unhealthy() -> None:
    """The probe reads SQLite; a locked / full / mid-migration DB makes
    ``orch.health()`` raise. That must NOT turn /health into a 500 (which
    would flip liveness and restart the container) — the endpoint reports
    unhealthy readiness with a reason and keeps HTTP 200 (review P1-3)."""
    orch = mock.create_autospec(CascadeOrchestrator, instance=True)
    orch.health.side_effect = RuntimeError("database is locked")
    async with _client(orch) as c:
        resp = await c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["cascade"]["healthy"] is False
    assert any("probe failed" in r for r in body["cascade"]["reasons"])
    assert any("database is locked" in r for r in body["cascade"]["reasons"])


def _healthy_queue() -> QueueHealth:
    return QueueHealth(
        healthy=True,
        reasons=[],
        loop_alive=True,
        accepting=True,
        pending=7,
        oldest_pending_age_s=1.5,
        failed=0,
        loop_restarts=0,
        last_loop_error_at=None,
    )


@pytest.mark.parametrize("stalled", ["memorize_queue", "cascade", "both"])
@pytest.mark.parametrize("entrypoint", ["builder", "http"])
async def test_stalled_readiness_is_bounded_and_degraded(
    stalled: str, entrypoint: str
) -> None:
    cancelled: list[bool] = []

    async def stall() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    orch = _orch(_healthy())
    queue = mock.AsyncMock(return_value=_healthy_queue())
    if stalled in ("cascade", "both"):
        orch.health.side_effect = stall
    if stalled in ("memorize_queue", "both"):
        queue.side_effect = stall

    loop = asyncio.get_running_loop()
    start = loop.time()
    async with asyncio.timeout(3.0):
        if entrypoint == "builder":
            report = await health_report(
                admin=StubAdmin([]),
                capabilities=_ALL_CAPABILITIES,
                cascade=orch,
                queue_health=queue,
            )
            assert report.cascade is not None
            assert report.memorize_queue is not None
            blocks = {
                "cascade": dataclasses.asdict(report.cascade),
                "memorize_queue": report.memorize_queue.model_dump(),
            }
        else:
            async with _client(orch, queue_health=queue) as client:
                response = await client.get("/health")
            assert response.status_code == 200
            blocks = response.json()
            assert blocks["status"] == "ok"

    assert loop.time() - start < 2.75
    for name in ("cascade", "memorize_queue"):
        degraded = stalled in (name, "both")
        assert blocks[name]["healthy"] is not degraded
        if degraded:
            assert any("TimeoutError" in reason for reason in blocks[name]["reasons"])
        else:
            assert blocks[name]["reasons"] == []
    assert len(cancelled) == (2 if stalled == "both" else 1)


async def test_healthy_readiness_payload_is_unchanged() -> None:
    orch = _orch(_healthy())
    queue = mock.AsyncMock(return_value=_healthy_queue())
    report = await health_report(
        admin=StubAdmin([]),
        capabilities=_ALL_CAPABILITIES,
        cascade=orch,
        queue_health=queue,
    )
    expected_cascade = {
        "healthy": True,
        "reasons": [],
        "pending": 0,
        "failed_permanent": 0,
        "failed_retryable": 0,
        "drain_consecutive_failures": 0,
        "unrecoverable_total": 0,
        "optimize_failure_streak": 0,
        "prune_stale_seconds": 0.0,
        "index_rows": {"episode": 1060, "atomic_fact": 4200},
        "index_emptied": False,
    }
    expected_queue = {
        "healthy": True,
        "reasons": [],
        "loop_alive": True,
        "accepting": True,
        "pending": 7,
        "oldest_pending_age_s": 1.5,
        "failed": 0,
        "loop_restarts": 0,
        "last_loop_error_at": None,
    }
    expected_providers = {
        "embed": False,
        "rerank": True,
        "multimodal_llm": True,
        "parser": True,
    }
    assert report.cascade is not None
    assert report.memorize_queue is not None
    assert dataclasses.asdict(report.cascade) == expected_cascade
    assert report.memorize_queue.model_dump() == expected_queue
    assert dataclasses.asdict(report.providers) == expected_providers
    assert report.disabled_features == []
    async with _client(orch, queue_health=queue) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": __version__,
        "capabilities": expected_providers,
        "disabled_features": [],
        "cascade": expected_cascade,
        "memorize_queue": expected_queue,
    }
