"""Choose KV_CACHE_DTYPE, MAX_LEN and PINNED_EMBED_OFFLOAD for this GPU by measuring them.

``python -m sash.autotune`` runs ``python -m sash.bench`` once per candidate, best first, and
keeps the first candidate that leaves ``--reserve-gib`` of VRAM free and answers action turns
within ``--target-ms`` minus ``--headroom-ms`` (p95 at the candidate's full context). The
choice is saved to ``.install-cache/tuned.json``; ``sash.server`` applies it at startup to
every setting the environment leaves unset, so explicit variables always win.

Kernel switches (UNIFIED_DECODE_GRAPH, FUSED_FP8_DECODE, VIT_FP8_OPT) are not tuned: on an
RTX 5090 they moved action latency by less than run-to-run noise and cost VRAM.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, MutableMapping

from sash import config

SCHEMA = "sash_tuned_v1"
CACHE_DIR = config.ROOT / ".install-cache"
TUNED_PATH = CACHE_DIR / "tuned.json"
TUNED_KEYS = ("KV_CACHE_DTYPE", "MAX_LEN", "PINNED_EMBED_OFFLOAD")
FULL_CONTEXT = 122880  # the peak context sash.bench measures at the default MAX_LEN


@dataclass(frozen=True)
class Candidate:
    kv_cache_dtype: str
    max_len: int
    pinned_embed: bool = False

    @property
    def env(self) -> dict[str, str]:
        return {
            "KV_CACHE_DTYPE": self.kv_cache_dtype,
            "MAX_LEN": str(self.max_len),
            "PINNED_EMBED_OFFLOAD": "1" if self.pinned_embed else "0",
        }

    @property
    def peak_context(self) -> int:
        """Context of a long session at this capacity, with room for one more turn."""
        return min(FULL_CONTEXT, self.max_len - 1024)

    @property
    def label(self) -> str:
        pinned = ", embeddings in host RAM" if self.pinned_embed else ""
        return f"{self.kv_cache_dtype.upper()} KV, MAX_LEN={self.max_len}{pinned}"


# Best first. BF16 KV only at the full default context: whether more KV precision is worth a
# shorter memory is a gameplay question a benchmark cannot answer. Then shorter FP8 contexts,
# and host-RAM embeddings (about 2 GB less VRAM) as the last resort. Nothing above the
# fine-tuned 131072 (TRAIN_LEN): beyond it the engine rescales RoPE for every position.
CANDIDATES = (
    Candidate("bf16", 131072),
    Candidate("fp8", 131072),
    Candidate("fp8", 98304),
    Candidate("fp8", 65536),
    Candidate("fp8", 32768),
    Candidate("fp8", 32768, pinned_embed=True),
)


@dataclass(frozen=True)
class Result:
    candidate: Candidate
    free_gib: float = 0.0    # free VRAM with the engine loaded and warmed up
    p50_ms: float = 0.0      # action turn, engine end to end, at the peak context
    p95_ms: float = 0.0
    context: int = 0
    gpu_name: str = ""
    error: str | None = None  # crash, out of memory or a failed audit


def read_bench_report(candidate: Candidate, report: dict) -> Result:
    """Keep the numbers the choice needs from a ``sash.bench --json-out`` report."""
    checks = report.get("checks", {})
    gpu = report.get("environment", {}).get("gpu_name", "")
    for name in ("vram_audit", "zero_jit", "golden_fidelity"):
        check = checks.get(name, {})
        if check.get("status") == "FAIL":
            detail = "; ".join(check.get("warnings") or []) or check.get("reason", "")
            return Result(candidate, gpu_name=gpu, error=f"{name} FAIL {detail}".strip())
    rows = checks.get("latency_profile") or []
    if not rows:
        return Result(candidate, gpu_name=gpu, error=f"no latency rows (bench {report.get('overall_status')})")
    peak = max(rows, key=lambda row: row["context_tokens"])
    e2e = peak["action"]["engine_e2e_ms"]
    vram = checks.get("vram_audit", {})
    free = vram.get("free_phys_after_warmup_gib", vram.get("free_phys_after_bench_gib", 0.0))
    return Result(candidate, free_gib=float(free), p50_ms=float(e2e["p50"]), p95_ms=float(e2e["p95"]),
                  context=int(peak["context_tokens"]), gpu_name=gpu)


def misses(result: Result, reserve_gib: float, budget_ms: float) -> list[str]:
    """Why a result misses the targets; empty when it meets both."""
    if result.error:
        return [result.error]
    reasons = []
    if result.free_gib < reserve_gib:
        reasons.append(f"{result.free_gib:.1f} GiB free < {reserve_gib:g} GiB reserve")
    if result.p95_ms > budget_ms:
        reasons.append(f"action p95 {result.p95_ms:.0f} ms > {budget_ms:g} ms")
    return reasons


def sweep(run: Callable[[Candidate], Result], reserve_gib: float, budget_ms: float,
          candidates=CANDIDATES, log: Callable[[str], None] = print) -> list[Result]:
    """Measure candidates best first and stop at the first that meets both targets."""
    results = []
    for candidate in candidates:
        log(f"[autotune] measuring {candidate.label} ...")
        result = run(candidate)
        results.append(result)
        if result.error is None:
            log(f"[autotune]   {result.free_gib:.1f} GiB free, action p50/p95 "
                f"{result.p50_ms:.0f}/{result.p95_ms:.0f} ms at {result.context} tokens")
        reasons = misses(result, reserve_gib, budget_ms)
        log("[autotune]   " + ("meets both targets" if not reasons else "no: " + "; ".join(reasons)))
        if not reasons:
            break
    return results


def choose(results: list[Result], reserve_gib: float, budget_ms: float) -> tuple[Result | None, bool]:
    """Return (result, targets_met): the first result meeting both targets, else the closest.

    Closest: among results within the latency budget, the one with the most free VRAM; if none
    is fast enough, the fastest. None when every bench run failed.
    """
    for result in results:
        if not misses(result, reserve_gib, budget_ms):
            return result, True
    healthy = [r for r in results if r.error is None]
    if not healthy:
        return None, False
    in_time = [r for r in healthy if r.p95_ms <= budget_ms]
    if in_time:
        return max(in_time, key=lambda r: r.free_gib), False
    return min(healthy, key=lambda r: r.p95_ms), False


def bench_runner(model_path: str, workdir: Path, environ: MutableMapping[str, str]) -> Callable[[Candidate], Result]:
    """Measure one candidate with ``python -m sash.bench`` in a fresh process.

    A fresh process per candidate is required: sash.engine reads MAX_LEN and the KV dtype
    when it is imported.
    """
    def run(candidate: Candidate) -> Result:
        out = workdir / f"{candidate.kv_cache_dtype}-{candidate.max_len}-{int(candidate.pinned_embed)}.json"
        env = {key: value for key, value in environ.items() if key not in TUNED_KEYS}
        env.update(candidate.env)
        env.setdefault("PYTHONUTF8", "1")
        cmd = [sys.executable, "-m", "sash.bench", "--smoke", "--model-path", model_path,
               "--contexts", f"1024,{candidate.peak_context}", "--reasoning-turns", "1",
               "--json-out", str(out)]
        proc = subprocess.run(cmd, env=env, cwd=config.ROOT, capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        if not out.exists():
            lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            return Result(candidate, error=f"bench exited {proc.returncode}: {lines[-1] if lines else 'no output'}")
        return read_bench_report(candidate, json.loads(out.read_text(encoding="utf-8")))
    return run


def saved_model_path(cache_dir: Path = CACHE_DIR, platform: str = sys.platform) -> str | None:
    """The checkpoint path install.sh or install.ps1 saved, if any."""
    try:
        if platform == "win32":
            return json.loads((cache_dir / "windows" / "launch.env").read_text(encoding="utf-8-sig"))["modelPath"]
        for line in (cache_dir / "launch.env").read_text(encoding="utf-8").splitlines():
            if line.startswith("LUMINE_MODEL_PATH="):
                words = shlex.split(line.split("=", 1)[1])
                return words[0] if words else None
    except (OSError, ValueError, KeyError):
        return None
    return None


def identity(model_path: str, environ: MutableMapping[str, str]) -> dict[str, str]:
    """What a saved result is valid for; checkable at server start without touching CUDA."""
    return {
        "platform": sys.platform,
        "model_path": os.path.realpath(model_path),
        "visible_devices": environ.get("CUDA_VISIBLE_DEVICES", environ.get("HIP_VISIBLE_DEVICES", "")),
    }


def make_record(result: Result, met: bool, model_path: str, environ: MutableMapping[str, str],
                reserve_gib: float, target_ms: float, headroom_ms: float) -> dict:
    return {
        "schema": SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "identity": identity(model_path, environ),
        "gpu_name": result.gpu_name,
        "settings": result.candidate.env,
        "targets": {"reserve_gib": reserve_gib, "target_ms": target_ms, "headroom_ms": headroom_ms, "met": met},
        "measured": {"free_gib": result.free_gib, "action_p50_ms": result.p50_ms,
                     "action_p95_ms": result.p95_ms, "context_tokens": result.context},
    }


def save_record(record: dict, path: Path = TUNED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def apply_saved_settings(environ: MutableMapping[str, str] | None = None, path: Path = TUNED_PATH,
                         log: Callable[[str], None] = print) -> dict[str, str]:
    """Copy a saved result into the environment wherever it leaves a setting unset.

    sash.server calls this before config.apply_defaults(), so explicit variables win.
    """
    env = os.environ if environ is None else environ
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log(f"[autotune] ignoring {path}: {exc}")
        return {}
    model_path = config.get_str("MODEL_PATH", environ=env)
    if (not isinstance(record, dict) or record.get("schema") != SCHEMA or not model_path
            or record.get("identity") != identity(model_path, env)):
        log(f"[autotune] ignoring {path}: it was measured for another model, GPU selection or OS; "
            "rerun python -m sash.autotune")
        return {}
    applied, kept = {}, []
    for key, value in (record.get("settings") or {}).items():
        if key not in TUNED_KEYS:
            continue
        if key in env:
            kept.append(key)
        else:
            env[key] = applied[key] = str(value)
    met = (record.get("targets") or {}).get("met", True)
    log(f"[autotune] applied {' '.join(f'{k}={v}' for k, v in applied.items()) or 'nothing'} from {path}, "
        f"measured on {record.get('gpu_name') or 'an unknown GPU'}"
        + ("" if met else " (best effort: targets not met)")
        + (f"; kept your {', '.join(kept)}" if kept else ""))
    return applied


def server_answers(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sash.autotune",
        description="Measure KV cache precision and capacity on this GPU and save the best setting for sash.server.")
    parser.add_argument("--model-path", default=None,
                        help="checkpoint directory (default: MODEL_PATH, then the path the installer saved)")
    parser.add_argument("--reserve-gib", type=float, default=6.0,
                        help="VRAM to leave free for the game, measured with the game closed (default: 6)")
    parser.add_argument("--target-ms", type=float, default=200.0, help="time per client frame (default: 200)")
    parser.add_argument("--headroom-ms", type=float, default=30.0,
                        help="part of --target-ms kept for capture, HTTP and the game's GPU load (default: 30)")
    parser.add_argument("--dry-run", action="store_true", help="measure and report, but do not save")
    parser.add_argument("--clear", action="store_true", help=f"delete {TUNED_PATH} and exit")
    parser.add_argument("--port", type=int, default=8000,
                        help="refuse to measure while a server answers on this port (default: 8000)")
    args = parser.parse_args(argv)

    if args.clear:
        TUNED_PATH.unlink(missing_ok=True)
        print(f"[autotune] removed {TUNED_PATH}")
        return 0
    model_path = args.model_path or config.get_str("MODEL_PATH") or saved_model_path()
    if not model_path:
        parser.error("pass --model-path or set MODEL_PATH")
    if config.get_int("TP_SIZE") != 1:
        parser.error("autotune measures a single GPU; unset TP_SIZE")
    if server_answers(args.port):
        print(f"[autotune] a server answers on port {args.port}; stop it first: it holds VRAM and would skew the results")
        return 1
    for key in TUNED_KEYS:
        if key in os.environ:
            print(f"[autotune] note: {key}={os.environ[key]} is set in this shell; sash.server keeps it over the tuned value")
    budget = args.target_ms - args.headroom_ms
    print(f"[autotune] targets: {args.reserve_gib:g} GiB VRAM left free, action p95 <= {budget:g} ms. "
          "Close the game while measuring.")
    with tempfile.TemporaryDirectory(prefix="sash-autotune-") as tmp:
        results = sweep(bench_runner(model_path, Path(tmp), dict(os.environ)), args.reserve_gib, budget)
    chosen, met = choose(results, args.reserve_gib, budget)
    if chosen is None:
        print("[autotune] every candidate failed; nothing saved. Run python -m sash.bench --smoke for details.")
        return 1
    settings = " ".join(f"{key}={value}" for key, value in chosen.candidate.env.items())
    shortfall = "" if met else " (best effort: " + "; ".join(misses(chosen, args.reserve_gib, budget)) + ")"
    print(f"[autotune] chosen: {settings}{shortfall}")
    if args.dry_run:
        return 0
    save_record(make_record(chosen, met, model_path, os.environ, args.reserve_gib, args.target_ms, args.headroom_ms))
    print(f"[autotune] saved {TUNED_PATH}; start.sh and start.ps1 apply it to unset variables (undo: --clear)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
