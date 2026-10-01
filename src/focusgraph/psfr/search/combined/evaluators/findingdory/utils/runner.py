import os
import io
import sys
import time
import json
import base64
import signal
import pathlib
import asyncio
import subprocess
import contextlib
import typing as tp

BASE_DIR = pathlib.Path(__file__).parents[1]

import numpy as np

from focusgraph.psfr.search.combined.evaluators.findingdory.utils.utils import *


# -----------------------------
# Child runner: imports program_path, calls select(scores, hsv, allowed_indices, max_frames), prints JSON list to stdout
# Any prints inside select() go to stderr (so stdout stays parseable JSON).
# -----------------------------
_SELECT_RUNNER = r"""
import sys, json, base64, io, importlib.util, contextlib
import numpy as np

def load_module(path: str):
    spec = importlib.util.spec_from_file_location("user_prog", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "select") or not callable(mod.select):
        raise RuntimeError("Program must define callable select(scores, hsv_hists, allowed_indices, max_frames)")
    return mod

def main():
    program_path = sys.argv[1]

    payload_b64 = sys.stdin.read().strip()
    raw = base64.b64decode(payload_b64.encode("ascii"))
    buf = io.BytesIO(raw)

    data = np.load(buf, allow_pickle=False)
    scores = data["scores"]
    hsv = data["hsv"]
    allowed_indices = data["allowed_indices"].tolist()
    allowed_indices = [int(x) for x in allowed_indices]

    mod = load_module(program_path)

    # Redirect any user prints to stderr so stdout remains JSON-only.
    with contextlib.redirect_stdout(sys.stderr):
        out = mod.select(scores, hsv, allowed_indices, {max_frames})

    if isinstance(out, np.ndarray):
        out = out.tolist()
    if not isinstance(out, (list, tuple)):
        raise TypeError(f"select() must return list/tuple/ndarray, got {type(out)}")

    out = [int(x) for x in out]

    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()

if __name__ == "__main__":
    main()
"""


# forcing single-threaded BLAS for every spawned child
THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _default_workers(n: tp.Optional[int]) -> int:
    if n and n > 0:
        return n
    cores_count = get_cpu_cores_number() or 1
    return max(1, min(cores_count, 40))


async def _run_one_inference(
    index: int,
    program_path: str,
    python_executable: str,
    scores: np.ndarray,
    hsv_hist: np.ndarray,
    allowed_indices: list[int],
    timeout: float,
    max_frames: int,
) -> tuple[int, list[int], float, bytes, bytes]:
    """
    Runs select() in an isolated child process.
    Returns (idx, selected_indices, elapsed_sec, raw_stdout, raw_stderr).
    Kills whole process group on timeout/cancel.
    """

    # Basic input checks (cheap, catches dumb bugs early)
    if not isinstance(scores, np.ndarray) or scores.ndim != 2 or scores.shape[1] != 6:
        raise ValueError(f"[{index}] scores must be (frames_count, 6), got {getattr(scores, 'shape', None)}")
    if not isinstance(hsv_hist, np.ndarray) or hsv_hist.ndim != 2 or hsv_hist.shape[1] != 432:
        raise ValueError(f"[{index}] hsv_hist must be (frames_count, 432), got {getattr(hsv_hist, 'shape', None)}")
    if hsv_hist.shape[0] != scores.shape[0]:
        raise ValueError(f"[{index}] frames_count mismatch: scores={scores.shape[0]} hsv={hsv_hist.shape[0]}")

    # package arrays -> npz bytes -> base64 stdin
    bio = io.BytesIO()
    np.savez(
        bio,
        scores=scores.astype(np.float32, copy=False),
        hsv=hsv_hist.astype(np.float32, copy=False),
        allowed_indices=np.asarray(allowed_indices, dtype=np.int64),
    )
    payload_b64 = base64.b64encode(bio.getvalue())

    creationflags = 0
    start_new_session = False
    if os.name == "posix":
        start_new_session = True
    else:
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    child_env = os.environ.copy()
    child_env.update(THREAD_ENV)

    # Make imports inside program_path more likely to work:
    # - add BASE_DIR (your repo root)
    # - add program's directory (so relative imports in that folder work)
    prog_dir = str(pathlib.Path(program_path).resolve().parent)
    base_dir = str(BASE_DIR.resolve())
    old_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join([base_dir, prog_dir, old_pp]) if old_pp else os.pathsep.join([base_dir, prog_dir])

    process = await asyncio.create_subprocess_exec(
        python_executable,
        "-c",
        _SELECT_RUNNER.replace("{max_frames}", str(max_frames)),
        program_path,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=start_new_session,
        **({"creationflags": creationflags} if os.name != "posix" else {}),
        env=child_env,
    )

    start_time = time.monotonic()

    def _kill_process_group() -> None:
        if os.name == "posix":
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
        else:
            if process.returncode is None:
                with contextlib.suppress(OSError, PermissionError):
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                try:
                    pass
                finally:
                    with contextlib.suppress(OSError, PermissionError):
                        process.kill()

    try:
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(payload_b64 + b"\n"),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            _kill_process_group()
            raise TimeoutError(f"[{index}] timed out after {timeout}s.")

        elapsed = time.monotonic() - start_time

        if process.returncode != 0:
            err = (stderr.decode("utf-8", "ignore") if stderr else "").strip()
            raise RuntimeError(f"[{index}] exited {process.returncode}. stderr:\n{err[:4000]}")

        txt = (stdout.decode("utf-8", "ignore") if stdout else "").strip()
        if not txt:
            raise RuntimeError(f"[{index}] empty stdout (expected JSON list). stderr:\n{(stderr or b'').decode('utf-8','ignore')[:2000]}")

        out = json.loads(txt)
        if not isinstance(out, list):
            raise TypeError(f"[{index}] child output must be JSON list, got: {type(out)}")
        out = [int(x) for x in out]

        if len(out) != len(set(out)):
            seen = set()
            dups = []
            for x in out:
                if x in seen and x not in dups:
                    dups.append(x)
                seen.add(x)
            raise ValueError(f"[{index}] select returned repeated indices, duplicates: {dups[:10]}")

        n = int(scores.shape[0])
        if len(out) > max_frames:
            raise ValueError(f"[{index}] select returned {len(out)} indices ({max_frames})")
        if any((x < 0 or x >= n) for x in out):
            bad = [x for x in out if x < 0 or x >= n][:10]
            raise ValueError(f"[{index}] select returned out-of-range indices (frames_count={n}), examples: {bad}")
    
        allowed_set = set(int(x) for x in allowed_indices)
        if any(x not in allowed_set for x in out):
            bad = [x for x in out if x not in allowed_set][:10]
            raise ValueError(
                f"[{index}] select returned indices not in allowed_indices, examples: {bad}"
            )

        return index, out, elapsed, stdout, stderr

    except asyncio.CancelledError:
        _kill_process_group()
        raise


def run_selects_parallel(
    program_path: str,
    scores: list[np.ndarray],       # list of (frames_count, 6), frames_count can vary
    hsv_hists: list[np.ndarray],    # list of (frames_count, 432), frames_count can vary
    allowed_indices: list[list[int]],
    timeout: float,                 # seconds
    max_frames: int = 16,
    max_workers: tp.Optional[int] = None,
    capture_index: int = 0,
    python_executable: str = sys.executable,
) -> dict:
    """
    Runs B instances in parallel (up to max_workers concurrently).
    On any failure: cancels the rest, kills children, re-raises.
    Returns dict with outputs, times, captured stdout/stderr.
    """

    B = len(scores)
    assert B == len(hsv_hists), "scores and hsv_hists must have the same length"
    assert B == len(allowed_indices), "allowed_indices must have the same length as scores/hsv_hists"
    assert all(s.ndim == 2 and s.shape[1] == 6 for s in scores), "`scores` must be list of (frames_count, 6)"
    assert all(h.ndim == 2 and h.shape[1] == 432 for h in hsv_hists), "`hsv_hists` must be list of (frames_count, 432)"

    async def _runner() -> tuple[list[list[int] | None], list[float | None], tp.Optional[bytes], tp.Optional[bytes]]:
        sem = asyncio.Semaphore(_default_workers(max_workers))

        outputs: list[list[int] | None] = [None] * B
        ordered_times: list[float | None] = [None] * B
        instance_stdout: tp.Optional[bytes] = None
        instance_stderr: tp.Optional[bytes] = None

        async def _guarded(i: int) -> None:
            nonlocal instance_stdout, instance_stderr

            async with sem:
                idx, output, time_elapsed, stdout_raw, stderr_raw = await _run_one_inference(
                    index=i,
                    program_path=program_path,
                    python_executable=python_executable,
                    scores=scores[i],
                    hsv_hist=hsv_hists[i],
                    allowed_indices=allowed_indices[i],
                    timeout=timeout,
                    max_frames=max_frames,
                )
                outputs[idx] = output
                ordered_times[idx] = time_elapsed

                if idx == capture_index:
                    instance_stdout, instance_stderr = stdout_raw, stderr_raw

        tg = getattr(asyncio, "TaskGroup", None)

        if tg is None:
            tasks = [asyncio.create_task(_guarded(i)) for i in range(B)]
            try:
                await asyncio.gather(*tasks)
            except Exception:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        else:
            async with asyncio.TaskGroup() as group:
                for i in range(B):
                    group.create_task(_guarded(i))

        return outputs, ordered_times, instance_stdout, instance_stderr

    # If called inside an existing event loop, asyncio.run() will crash.
    # In that case you should `await _runner()` from async context.
    try:
        outputs, ordered_times, instance_stdout, instance_stderr = asyncio.run(_runner())
    except RuntimeError as e:
        if "asyncio.run()" in str(e) and "running event loop" in str(e):
            raise RuntimeError(
                "run_selects_parallel() was called from inside an active event loop. "
                "Use an async wrapper and await the internal _runner()."
            ) from e
        raise

    if isinstance(instance_stdout, (bytes, bytearray)):
        instance_stdout = instance_stdout.decode("utf-8", "ignore")
    if isinstance(instance_stderr, (bytes, bytearray)):
        instance_stderr = instance_stderr.decode("utf-8", "ignore")

    return {
        "outputs": outputs,                 # list[list[int] | None]
        "time_elapsed": ordered_times,      # list[float | None]
        "instance_stdout": instance_stdout, # str | None
        "instance_stderr": instance_stderr, # str | None
    }