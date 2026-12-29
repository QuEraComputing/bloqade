"""Exercise process-local simulator workers outside the pytest process."""

import sys
import subprocess
import multiprocessing

import pytest


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="POSIX fork only"
)
def test_forked_task_gets_its_own_pool():
    subprocess.run([sys.executable, __file__], check=True, timeout=60)


if __name__ == "__main__":
    import os

    from bloqade.gemini._task_runtime import _SimulatorTaskBase

    class Task(_SimulatorTaskBase):
        def run(self, shots, with_noise):
            return os.getpid()

    def check_task():
        task = Task()
        assert task.run_async().result(timeout=5) == os.getpid()
        return task

    # Join the worker before fork. A closed pool makes accidental reuse fail
    # deterministically without forking a running worker or waiting for a race.
    parent = check_task()
    pool = parent._thread_pool_executor
    pool.shutdown(wait=True)
    child = multiprocessing.get_context("fork").Process(target=check_task)
    child.start()
    child.join(timeout=10)
    if child.is_alive():
        child.kill()
        child.join(timeout=2)
    assert child.exitcode == 0
    assert parent._thread_pool_executor is pool
