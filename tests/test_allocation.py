import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier

import pytest

import dinkster_kitchen as ck
from dinkster_kitchen.allocation import allocation_context


def test_overlapping_workers():
    ready = Barrier(2, timeout=10)

    def job(name):
        ck.set_allocation_context(nullcontext(name))
        ready.wait()
        with allocation_context() as current:
            return current

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(job, ["a", "b"])) == ["a", "b"]


def test_overlapping_tasks():
    async def job(name):
        ck.set_allocation_context(nullcontext(name))
        await asyncio.sleep(0)
        with allocation_context() as current:
            return current

    async def run():
        return await asyncio.gather(job("a"), job("b"))

    assert asyncio.run(run()) == ["a", "b"]


def test_nested_allocation_scopes():
    with ck.use_allocation_context(nullcontext("outer")):
        with ck.use_allocation_context(None), allocation_context() as disabled:
            assert disabled is None
        with allocation_context() as restored:
            assert restored == "outer"
        with (
            pytest.raises(RuntimeError),
            ck.use_allocation_context(nullcontext("inner")),
            allocation_context() as inner,
        ):
            assert inner == "inner"
            raise RuntimeError
        with allocation_context() as restored:
            assert restored == "outer"
        ck.set_allocation_context(None)
        with allocation_context() as cleared:
            assert cleared is None
    with allocation_context() as default:
        assert default is None
