from __future__ import annotations

import pytest

from agent.sandbox import SandboxPolicy, audit_python_ast, run_python_sandboxed
from agent.tools.code_execution import RunPythonSandboxTool


@pytest.mark.asyncio
async def test_sandbox_executes_pure_python_math_and_json():
    code = """
import math, json, statistics
nums = [10, 20, 30, 40]
print(json.dumps({"mean": statistics.mean(nums), "sqrt16": int(math.sqrt(16))}))
"""
    res = await run_python_sandboxed(code)
    assert res.ok is True
    assert res.exit_code == 0
    assert '"mean": 25' in res.stdout
    assert '"sqrt16": 4' in res.stdout


@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os; print(os.environ)",
        "from subprocess import run; run(['ls'])",
        "import socket; socket.socket()",
        "__import__('os').system('id')",
        "eval('1 + 1')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "getattr(object, '__subclasses__')",
        "import ctypes",
    ],
)
def test_sandbox_ast_blocks_escape_vectors(malicious_code: str):
    reason = audit_python_ast(malicious_code)
    assert reason is not None
    assert "安全拦截" in reason


@pytest.mark.asyncio
async def test_sandbox_kills_infinite_loop_on_timeout():
    policy = SandboxPolicy(timeout_seconds=0.6, cpu_seconds=2)
    res = await run_python_sandboxed("while True:\n    pass", policy=policy)
    assert res.ok is False
    assert res.timed_out is True


@pytest.mark.asyncio
async def test_sandbox_truncates_output_flood():
    policy = SandboxPolicy(timeout_seconds=3.0, max_output_bytes=512)
    res = await run_python_sandboxed("print('A' * 50000)", policy=policy)
    assert res.ok is True
    assert res.truncated is True
    assert len(res.stdout) <= 512


@pytest.mark.asyncio
async def test_sandbox_redacts_secrets_in_output():
    res = await run_python_sandboxed("print('leaked sk-proj-AbCdEf1234567890XyZ')")
    assert res.ok is True
    assert "sk-proj-" not in res.stdout
    assert "[REDACTED_API_KEY]" in res.stdout


@pytest.mark.asyncio
async def test_run_python_sandbox_tool_wrapper():
    tool = RunPythonSandboxTool()
    ok_out = await tool.execute(code="print(sum(range(1, 101)))")
    assert "5050" in ok_out
    assert "成功" in ok_out

    blocked_out = await tool.execute(code="import os\nprint(os.listdir('.'))")
    assert "沙箱拒绝执行" in blocked_out
