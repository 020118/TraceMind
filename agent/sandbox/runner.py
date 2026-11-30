"""Defense-in-depth Python execution sandbox.

Security layers:
1. Static AST pre-flight audit blocking forbidden modules, builtins, and dunder escapes.
2. Runtime Python ``sys.addaudithook`` blocking OS/socket/subprocess/ctypes/outside-open.
3. OS-level POSIX ``resource.setrlimit`` caps (CPU, virtual memory, file size, FDs).
4. Ephemeral isolated temp directory + scrubbed environment (zero host secrets).
5. Hard wall-clock timeout with process-group SIGKILL + bounded/DLP-redacted output.
"""

from __future__ import annotations

import ast
import asyncio
import os
import signal
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

from agent.security import redact_secrets

_FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "posix",
        "nt",
        "sys",
        "subprocess",
        "socket",
        "ssl",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "telnetlib",
        "ctypes",
        "cffi",
        "multiprocessing",
        "threading",
        "concurrent",
        "signal",
        "pty",
        "tty",
        "termios",
        "fcntl",
        "resource",
        "shutil",
        "pathlib",
        "glob",
        "tempfile",
        "importlib",
        "pkgutil",
        "runpy",
        "pickle",
        "marshal",
        "shelve",
        "builtins",
        "gc",
        "inspect",
        "code",
        "codeop",
        "webbrowser",
        "sqlite3",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__class__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__import__",
    }
)


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    timeout_seconds: float = 5.0
    cpu_seconds: int = 5
    memory_mb: int = 256
    max_file_bytes: int = 2 * 1024 * 1024
    max_output_bytes: int = 16_000
    max_code_bytes: int = 32_000


@dataclass(slots=True)
class SandboxResult:
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    elapsed_ms: int
    blocked_reason: str = ""
    timed_out: bool = False
    truncated: bool = False


def audit_python_ast(code: str, *, max_code_bytes: int = 32_000) -> str | None:
    """Return a rejection reason if ``code`` violates static sandbox rules, else None."""
    if not code or not code.strip():
        return "代码为空，无法执行。"
    if len(code.encode("utf-8", errors="ignore")) > max_code_bytes:
        return f"代码长度超过限制（最大 {max_code_bytes} 字节）。"

    try:
        tree = ast.parse(code, filename="<sandbox>", mode="exec")
    except SyntaxError as exc:
        return f"语法错误（第 {exc.lineno or '?'} 行）：{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    return f"安全拦截：沙箱禁止导入模块 '{root}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_MODULES:
                return f"安全拦截：沙箱禁止从模块 '{root}' 导入"
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_CALLS:
                return f"安全拦截：沙箱禁止调用高危内置函数 '{func.id}'"
            if isinstance(func, ast.Attribute) and func.attr in _FORBIDDEN_CALLS:
                return f"安全拦截：沙箱禁止调用高危属性函数 '{func.attr}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return f"安全拦截：沙箱禁止访问反射属性 '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__loader__", "__spec__"}:
                return f"安全拦截：沙箱禁止访问受限标识符 '{node.id}'"
    return None


def _build_bootstrap_script(policy: SandboxPolicy) -> str:
    """Build the child-process wrapper applying rlimits + sys.addaudithook before user code."""
    return textwrap.dedent(
        f"""
        import sys
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, ({policy.cpu_seconds}, {policy.cpu_seconds}))
            resource.setrlimit(resource.RLIMIT_FSIZE, ({policy.max_file_bytes}, {policy.max_file_bytes}))
            mem_bytes = {policy.memory_mb} * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
        except Exception:
            pass

        _BLOCKED_PREFIXES = (
            "socket.",
            "subprocess.",
            "ctypes.",
            "os.system",
            "os.popen",
            "os.fork",
            "os.exec",
            "os.spawn",
            "os.posix_spawn",
            "os.kill",
            "webbrowser.",
        )

        _STDLIB_PREFIXES = tuple(
            p for p in {{sys.prefix, sys.base_prefix, sys.exec_prefix}} if p
        )

        def _audit_hook(event, args):
            if event == "open":
                path_arg = str(args[0]) if args else ""
                mode_arg = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
                # Allow read-only stdlib module loading only; block all other file access.
                is_readonly = all(ch not in mode_arg for ch in ("w", "a", "x", "+"))
                if is_readonly and any(path_arg.startswith(pref) for pref in _STDLIB_PREFIXES):
                    return
                raise PermissionError("沙箱运行时拦截：禁止文件读写")
            for prefix in _BLOCKED_PREFIXES:
                if event == prefix or event.startswith(prefix):
                    raise PermissionError(f"沙箱运行时拦截：禁止系统事件 {{event}}")

        with open(sys.argv[1], "r", encoding="utf-8") as _f:
            _user_code = _f.read()

        sys.addaudithook(_audit_hook)
        _ns = {{"__name__": "__main__"}}
        exec(compile(_user_code, "<sandbox>", "exec"), _ns, _ns)
        """
    ).strip()


def _scrubbed_env(sandbox_dir: Path) -> dict[str, str]:
    allowed = ("PATH", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    env.update(
        {
            "HOME": str(sandbox_dir),
            "TMPDIR": str(sandbox_dir),
            "TEMP": str(sandbox_dir),
            "TMP": str(sandbox_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    return env


async def _read_bounded(stream: asyncio.StreamReader | None, limit: int) -> tuple[str, bool]:
    if stream is None:
        return "", False
    buf = bytearray()
    truncated = False
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            break
        remaining = limit - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
        if len(chunk) > max(0, remaining):
            truncated = True
    return buf.decode("utf-8", errors="replace"), truncated


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


async def run_python_sandboxed(
    code: str,
    *,
    policy: SandboxPolicy | None = None,
) -> SandboxResult:
    """Execute pure-Python code inside the 5-layer isolated sandbox."""
    cfg = policy or SandboxPolicy()
    started = time.perf_counter()

    rejection = audit_python_ast(code, max_code_bytes=cfg.max_code_bytes)
    if rejection is not None:
        return SandboxResult(
            ok=False,
            exit_code=None,
            stdout="",
            stderr="",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            blocked_reason=rejection,
        )

    with tempfile.TemporaryDirectory(prefix="tm_sandbox_") as tmp_dir:
        sandbox_path = Path(tmp_dir)
        bootstrap_file = sandbox_path / "_bootstrap.py"
        user_file = sandbox_path / "user_code.py"
        bootstrap_file.write_text(_build_bootstrap_script(cfg), encoding="utf-8")
        user_file.write_text(code, encoding="utf-8")

        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                str(bootstrap_file),
                str(user_file),
                cwd=str(sandbox_path),
                env=_scrubbed_env(sandbox_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=(os.name != "nt"),
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                exit_code=None,
                stdout="",
                stderr=str(exc),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        out_task = asyncio.create_task(_read_bounded(proc.stdout, cfg.max_output_bytes))
        err_task = asyncio.create_task(_read_bounded(proc.stderr, cfg.max_output_bytes))
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout=cfg.timeout_seconds)
        except asyncio.TimeoutError:
            timed_out = True
            _kill_group(proc)
            await proc.wait()
        except asyncio.CancelledError:
            _kill_group(proc)
            await asyncio.shield(proc.wait())
            out_task.cancel()
            err_task.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            raise

        (stdout, out_trunc), (stderr, err_trunc) = await asyncio.gather(out_task, err_task)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return SandboxResult(
            ok=(not timed_out and proc.returncode == 0),
            exit_code=proc.returncode,
            stdout=redact_secrets(stdout.strip()),
            stderr=redact_secrets(stderr.strip()),
            elapsed_ms=elapsed_ms,
            timed_out=timed_out,
            truncated=(out_trunc or err_trunc),
        )
