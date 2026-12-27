"""Tools that the tests of the checkers need, tried for real rather than only looked for.

bubblewrap can be installed and still refused by the system (containers, Ubuntu with restricted user
namespaces): the tests that execute code are then skipped, not failed.
"""
import os
import shutil

import bench_localllm as engine

_TASKS = {task["id"]: task for task in engine.build_tasks(False)}


def _works(test_id, answer):
    """True if the checker of this test can do its work, whatever the mark of the answer."""
    return not engine.checker_unavailable(_TASKS[test_id]["check"](answer)[1])


SANDBOX = _works("code1", "```python\npass\n```")
BASH = SANDBOX and shutil.which("bash") is not None
FORTRAN = SANDBOX and shutil.which("gfortran") is not None
VAMOS = (SANDBOX and engine.vasm_path() is not None
         and os.path.isfile(os.path.join(os.path.expanduser(engine.VAMOS_VENV), "bin", "vamos")))
