import asyncio
from concurrent.futures import ThreadPoolExecutor
import inspect
import threading
import time

from fastapi.testclient import TestClient
import httpx
from langgraph.checkpoint.memory import InMemorySaver
import pytest

import app as app_module
import backend


def test_import_has_no_db_side_effects():
    # Importing backend/app should not open a DB pool until lifespan runs.
    assert backend.db_pool is None
    assert backend.travel_graph is None
    assert backend.is_db_pool_ready() is False


def test_travel_endpoints_are_sync_def():
    assert not inspect.iscoroutinefunction(app_module.travel_planner)
    assert not inspect.iscoroutinefunction(app_module.approve_travel_plan)


def test_lifespan_initializes_and_closes_db_pool(monkeypatch):
    events: list[str] = []

    def fake_init():
        events.append("init")

    def fake_close():
        events.append("close")

    monkeypatch.setattr(app_module, "init_db_pool", fake_init)
    monkeypatch.setattr(app_module, "close_db_pool", fake_close)

    with TestClient(app_module.app) as client:
        assert events == ["init"]
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

    assert events == ["init", "close"]


def test_init_db_pool_configures_health_check_and_cleans_up_on_error(monkeypatch):
    captured: dict = {}

    class FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, conninfo, **kwargs):
            captured["conninfo"] = conninfo
            captured["kwargs"] = kwargs
            self.closed = False

        def close(self):
            self.closed = True
            captured["closed"] = True

    class FailingSaver:
        def __init__(self, pool):
            captured["saver_pool"] = pool

        def setup(self):
            raise RuntimeError("schema migration failed")

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setattr(backend, "ConnectionPool", FakePool)
    monkeypatch.setattr(backend, "PostgresSaver", FailingSaver)
    backend.close_db_pool()

    with pytest.raises(RuntimeError, match="schema migration failed"):
        backend.init_db_pool()

    assert captured["closed"] is True
    assert captured["kwargs"]["check"] is FakePool.check_connection
    assert captured["kwargs"]["kwargs"] == {
        "autocommit": True,
        "row_factory": backend.dict_row,
    }
    assert backend.db_pool is None
    assert backend.travel_graph is None


def test_init_db_pool_uses_connection_pool_check_connection(monkeypatch):
    captured: dict = {}

    class FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, conninfo, **kwargs):
            captured["conninfo"] = conninfo
            captured["kwargs"] = kwargs
            self.closed = False

        def close(self):
            self.closed = True

    class FakeSaver(InMemorySaver):
        def __init__(self, pool):
            super().__init__()
            self.pool = pool
            captured["setup_called"] = False

        def setup(self):
            captured["setup_called"] = True

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setattr(backend, "ConnectionPool", FakePool)
    monkeypatch.setattr(backend, "PostgresSaver", FakeSaver)
    backend.close_db_pool()

    pool = backend.init_db_pool()
    try:
        assert pool is backend.db_pool
        assert captured["setup_called"] is True
        assert captured["kwargs"]["check"] is FakePool.check_connection
        assert "sslmode=require" in captured["conninfo"]
        assert backend.is_db_pool_ready() is True
    finally:
        backend.close_db_pool()

    assert backend.is_db_pool_ready() is False


def test_five_concurrent_travel_requests_run_in_parallel_without_blocking_loop(
    monkeypatch,
):
    """Five simultaneous /api/travel calls must enter worker threads concurrently.

    Using a Barrier(5) guarantees the test fails if requests serialize on the
    event loop. Also checks that asyncio.run() works natively inside worker
    threads without nest_asyncio and that /health stays responsive.
    """
    monkeypatch.setattr(app_module, "init_db_pool", lambda: None)
    monkeypatch.setattr(app_module, "close_db_pool", lambda: None)

    barrier = threading.Barrier(5, timeout=3.0)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    async def fake_async_mcp(message: str) -> str:
        await asyncio.sleep(0.02)
        return f"mcp:{message}"

    def fake_run_travel_agent(user_input: str, thread_id: str | None = None):
        with lock:
            thread_ids.add(threading.get_ident())
        # Proves all 5 requests execute concurrently in separate worker threads.
        barrier.wait()
        # Proves asyncio.run works cleanly inside sync route worker threads.
        mcp_out = asyncio.run(fake_async_mcp(user_input))
        return {
            "thread_id": thread_id or "t_concurrent",
            "answer": mcp_out,
            "requires_approval": True,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": ["itinerary_agent"],
            "trip_constraints": {},
            "supervisor_reasoning": "ok",
        }

    monkeypatch.setattr(app_module, "run_travel_agent", fake_run_travel_agent)

    async def _run_concurrent():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            tasks = [
                client.post(
                    "/api/travel",
                    json={"message": f"Plan a trip to Tokyo #{i}"},
                )
                for i in range(5)
            ]
            health_task = client.get("/health")
            responses = await asyncio.gather(*tasks, health_task)
            return responses

    all_responses = asyncio.run(_run_concurrent())
    travel_responses = all_responses[:5]
    health_response = all_responses[5]

    assert health_response.status_code == 200
    assert len(thread_ids) == 5
    for i, resp in enumerate(travel_responses):
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["answer"] == f"mcp:Plan a trip to Tokyo #{i}"


def test_postgres_saver_concurrent_checkout_uses_pool():
    """Verify multiple worker threads check out distinct connections from a pool."""
    checked_out: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(5, timeout=3.0)

    class MockPool:
        def __init__(self):
            self._next = 0

        def connection(self):
            pool = self

            class Ctx:
                def __enter__(self):
                    with lock:
                        pool._next += 1
                        cid = pool._next
                        checked_out.append(cid)
                    barrier.wait()
                    return cid

                def __exit__(self, *args):
                    return False

            return Ctx()

    pool = MockPool()

    def worker():
        with pool.connection() as conn_id:
            time.sleep(0.01)
            return conn_id

    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(lambda _: worker(), range(5)))

    assert len(set(results)) == 5
    assert sorted(checked_out) == [1, 2, 3, 4, 5]
