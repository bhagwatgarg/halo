"""Remote execution primitives: adapter folding, crash-resilient HF uploads, dual-GPU eval, and Baseten proxy."""

from __future__ import annotations

import argparse
import ast
import http.server
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.appworld_ul.scaffold.protocol import extract_think_blocks, has_unbalanced_think_tags
from projects.appworld_ul.scripts.cloud_runner.config_builder import (
    DEFAULT_USER_SIM_MODEL,
    DEFAULT_USER_SIM_PROVIDER,
    TOPOLOGY_2X_80GB,
    ConfigContractError,
    GpuTopology,
    resolve_topology,
)
from projects.appworld_ul.scripts.cloud_runner.paths import WorkPaths, load_runner_defaults, local_endpoint

_DEFAULTS = load_runner_defaults()
HARD_MAX_COST_USD = 10.0
DEFAULT_WATCHDOG_BUFFER_S = 300
MISTRAL_SERVING_FILES: tuple[str, ...] = (
    "params.json",
    "tekken.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
CORE_ADAPTER_FILES: tuple[str, ...] = ("adapter_model.safetensors", "adapter_config.json")
ADAPTER_CHAIN_MARKER = ".adapter_chain_complete.json"
CHAMPION_RFT_V3_8_ADAPTER_CHAIN: tuple[str, ...] = (
    "v3_3/sft_v3_3",
    "v3_3/grpo_v3_3_r1",
    "v3_3/opsd_v3_3_r1_jsd_ckpt46",
    "v3_3/prorl_v3_4_r1",
    "v3_3/prorl_v3_4_r2",
    "v3_3/prorl_v3_4_r3",
    "v3_3/rft_v3_8_tgc",
)
ADAPTER_CHAIN_PRESETS: dict[str, tuple[str, ...]] = {
    "rft_v3_8_tgc": CHAMPION_RFT_V3_8_ADAPTER_CHAIN,
}
DEFAULT_BASETEN_BASE_URL = _DEFAULTS["baseten_base_url"]
DEFAULT_LOCAL_HOST = _DEFAULTS["local_host"]

_STEP_RE = re.compile(r"^checkpoint-(\d+)$")
_LOG_DICT_RE = re.compile(r"(\{'loss':.*\})")


def _log(msg: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


def compute_watchdog_seconds(
    *,
    max_cost_usd: float = HARD_MAX_COST_USD,
    hourly_usd: float,
    buffer_s: int = DEFAULT_WATCHDOG_BUFFER_S,
) -> int:
    """Compute wall-clock watchdog ``floor((max_cost_usd / hourly_usd) * 3600) - buffer_s`` enforcing the $10 cap."""
    if max_cost_usd <= 0 or max_cost_usd > HARD_MAX_COST_USD:
        raise ConfigContractError(
            f"max_cost_usd must be in (0, {HARD_MAX_COST_USD:.2f}]; got {max_cost_usd}"
        )
    if hourly_usd <= 0:
        raise ConfigContractError(f"hourly_usd must be > 0; got {hourly_usd}")
    return max(60, math.floor((max_cost_usd / hourly_usd) * 3600.0) - int(buffer_s))


# ---------------------------------------------------------------------------
# Ministral-3 adapter folding
# ---------------------------------------------------------------------------


def normalize_ministral_module_key(base_key: str, adapter_modules: Mapping[str, Any]) -> str | None:
    """Map HF shard weight keys to PEFT adapter module keys across Ministral-3 prefix conventions."""
    if not base_key.endswith(".weight"):
        return None
    stem = base_key[: -len(".weight")]
    candidates = [stem]
    if stem.startswith("model."):
        candidates.append(stem[len("model.") :])
    else:
        candidates.append(f"model.{stem}")
    if stem.startswith("language_model.model."):
        tail = stem[len("language_model.model.") :]
        candidates.extend((f"model.language_model.{tail}", f"language_model.{tail}"))
    elif stem.startswith("model.language_model."):
        tail = stem[len("model.language_model.") :]
        candidates.extend((f"language_model.model.{tail}", f"language_model.{tail}"))
    for cand in candidates:
        if cand in adapter_modules:
            return cand
    return None


def resolve_adapter_chain(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Resolve an adapter chain preset name (e.g. ``rft_v3_8_tgc``) or comma-separated HF subpaths."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        cleaned_raw = raw.strip()
        if not cleaned_raw:
            return ()
        if cleaned_raw in ADAPTER_CHAIN_PRESETS:
            return ADAPTER_CHAIN_PRESETS[cleaned_raw]
        items = [part.strip().strip("/") for part in cleaned_raw.split(",") if part.strip()]
        return tuple(items)
    out: list[str] = []
    for item in raw:
        s = str(item).strip().strip("/")
        if s in ADAPTER_CHAIN_PRESETS:
            out.extend(ADAPTER_CHAIN_PRESETS[s])
        elif s:
            out.append(s)
    return tuple(out)


def _load_lora_mod_map(adapter_dir: Path, *, expected_modules: int) -> tuple[dict[str, tuple[Any, Any]], float]:
    from safetensors.torch import load_file  # noqa: PLC0415

    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scale = alpha / math.sqrt(r) if bool(adapter_cfg.get("use_rslora", False)) else alpha / r

    raw_adapter = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in raw_adapter.items():
        clean = key.removeprefix("base_model.model.")
        if clean.endswith(".lora_A.weight"):
            pairs.setdefault(clean[: -len(".lora_A.weight")], {})["A"] = tensor
        elif clean.endswith(".lora_B.weight"):
            pairs.setdefault(clean[: -len(".lora_B.weight")], {})["B"] = tensor
        else:
            raise ValueError(f"Unexpected LoRA key in {adapter_dir}: {key}")

    mod_map = {mod: (ab["A"], ab["B"]) for mod, ab in pairs.items()}
    if len(mod_map) != expected_modules:
        raise ValueError(f"Expected {expected_modules} LoRA modules in {adapter_dir}; found {len(mod_map)}")
    return mod_map, scale


def fold_adapter_chain(
    base_model: Path,
    adapter_dirs: Sequence[Path],
    out_dir: Path,
    *,
    adapter_labels: Sequence[str] | None = None,
    expected_modules: int = 280,
) -> dict[str, Any]:
    """Fold one or more rsLoRA/LoRA adapters sequentially into ``base_model`` -> ``out_dir``.

    Rounds to the base shard dtype after each adapter link (matching sequential PEFT ``merge_and_unload``),
    verifies ``expected_modules`` matched / 0 unmatched / non-zero ``||dW||_F`` at every link, and writes
    ``.adapter_chain_complete.json`` so warm disks cache the folded model safely.
    """
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    dirs = [Path(d) for d in adapter_dirs]
    if not dirs:
        raise ValueError("adapter_dirs must contain at least one adapter directory")
    labels = list(adapter_labels) if adapter_labels is not None else [d.name for d in dirs]
    if len(labels) != len(dirs):
        raise ValueError(f"adapter_labels length ({len(labels)}) != adapter_dirs length ({len(dirs)})")

    loaded: list[tuple[str, dict[str, tuple[Any, Any]], float, set[str], list[float]]] = []
    for label, adir in zip(labels, dirs, strict=True):
        mod_map, scale = _load_lora_mod_map(adir, expected_modules=expected_modules)
        loaded.append((label, mod_map, scale, set(), [0.0]))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in sorted(base_model.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.startswith("."):
            shutil.copy2(item, out_dir / item.name)
    for req in (*MISTRAL_SERVING_FILES, "config.json", "model.safetensors.index.json"):
        if not (out_dir / req).is_file():
            raise FileNotFoundError(f"Missing required Mistral serving/meta file after copy: {req}")

    idx = json.loads((base_model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx["weight_map"].values()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for sname in shards:
        tensors = load_file(str(base_model / sname), device="cpu")
        merged = {}
        for key, weight in tensors.items():
            cur = weight
            for _label, mod_map, scale, matched, norm_sq in loaded:
                mkey = normalize_ministral_module_key(key, mod_map)
                if mkey is None:
                    continue
                matched.add(mkey)
                a, b = mod_map[mkey]
                delta = (b.to(device=device, dtype=torch.float32) @ a.to(device=device, dtype=torch.float32)) * scale
                norm_sq[0] += float(torch.sum(delta * delta).item())
                cur = (cur.to(device=device, dtype=torch.float32) + delta).to(dtype=weight.dtype).cpu()
            merged[key] = cur
        save_file(merged, str(out_dir / sname))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    links: list[dict[str, Any]] = []
    for label, mod_map, scale, matched, norm_sq in loaded:
        unmatched = sorted(set(mod_map) - matched)
        if unmatched or len(matched) != expected_modules:
            raise RuntimeError(
                f"Ministral-3 fold verification failed for {label}: matched={len(matched)}/{expected_modules}, "
                f"unmatched={len(unmatched)} (sample={unmatched[:5]})"
            )
        frob = math.sqrt(max(0.0, norm_sq[0]))
        if frob <= 0.0:
            raise RuntimeError(f"Ministral-3 fold verification failed for {label}: zero Frobenius norm (||dW||_F=0)")
        links.append(
            {
                "adapter": label,
                "matched": len(matched),
                "unmatched": 0,
                "delta_frobenius_norm": round(frob, 6),
                "scale": round(scale, 6),
            }
        )

    marker_payload = {
        "base_model": str(base_model),
        "adapter_chain": labels,
        "links": links,
        "shards": len(shards),
        "output_dir": str(out_dir),
    }
    (out_dir / ADAPTER_CHAIN_MARKER).write_text(json.dumps(marker_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "matched": links[-1]["matched"],
        "unmatched": 0,
        "shards": len(shards),
        "output_dir": str(out_dir),
        "links": links,
    }


def fold_adapter(paths: WorkPaths, *, expected_modules: int = 280) -> dict[str, Any]:
    """Fold ``paths.sft_adapter`` into ``paths.base_model`` -> ``paths.sft_merged`` with exact key verification."""
    return fold_adapter_chain(
        paths.base_model,
        [paths.sft_adapter],
        paths.sft_merged,
        adapter_labels=[paths.sft_adapter.name],
        expected_modules=expected_modules,
    )


# ---------------------------------------------------------------------------
# Checkpoint discovery, NaN/Inf log audit, and crash-resilient HF uploads
# ---------------------------------------------------------------------------


def discover_saved_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Return complete ``checkpoint-<step>`` directories sorted ascending by step number."""
    if not checkpoints_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in checkpoints_dir.iterdir():
        if not child.is_dir():
            continue
        match = _STEP_RE.match(child.name)
        if not match:
            continue
        if all((child / fname).is_file() for fname in CORE_ADAPTER_FILES):
            found.append((int(match.group(1)), child))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def upload_checkpoint_to_hf(
    api: Any,
    ckpt_dir: Path,
    *,
    repo_id: str,
    path_in_repo: str,
    commit_message: str,
    repo_type: str = "model",
) -> list[str]:
    """Upload one checkpoint folder excluding ``README.md``, with file-by-file core adapter fallback."""
    readme = ckpt_dir / "README.md"
    if readme.exists():
        readme.unlink()
    try:
        api.upload_folder(
            folder_path=str(ckpt_dir),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            ignore_patterns=["README.md"],
            commit_message=commit_message,
        )
        return [f"{path_in_repo}/{p.name}" for p in sorted(ckpt_dir.iterdir()) if p.is_file() and p.name != "README.md"]
    except Exception as exc:
        _log(f"upload_folder failed for {ckpt_dir.name} ({exc}); falling back to file-by-file core adapter upload")
        uploaded: list[str] = []
        for fname in CORE_ADAPTER_FILES:
            fp = ckpt_dir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"Missing core adapter file for fallback upload: {fp}") from exc
            remote_path = f"{path_in_repo}/{fname}"
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=f"{commit_message} ({fname})",
            )
            uploaded.append(remote_path)
        return uploaded


class CheckpointUploader:
    """Background watcher that uploads each newly saved checkpoint immediately and flushes in ``finally``."""

    def __init__(
        self,
        *,
        checkpoints_dir: Path,
        hf_api: Any,
        repo_id: str,
        path_prefix: str,
        poll_interval_s: float = 10.0,
    ) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.hf_api = hf_api
        self.repo_id = repo_id
        self.path_prefix = path_prefix.strip("/")
        self.poll_interval_s = poll_interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._uploaded: dict[str, list[str]] = {}
        self._thread: threading.Thread | None = None

    @property
    def uploaded_checkpoints(self) -> list[str]:
        with self._lock:
            return list(self._uploaded.keys())

    def scan_once(self) -> list[str]:
        """Upload any newly completed checkpoints not yet uploaded."""
        newly_uploaded: list[str] = []
        for ckpt in discover_saved_checkpoints(self.checkpoints_dir):
            with self._lock:
                if ckpt.name in self._uploaded:
                    continue
            remote_sub = f"{self.path_prefix}/{ckpt.name}"
            files = upload_checkpoint_to_hf(
                self.hf_api,
                ckpt,
                repo_id=self.repo_id,
                path_in_repo=remote_sub,
                commit_message=f"Upload {ckpt.name}",
            )
            with self._lock:
                self._uploaded[ckpt.name] = files
            newly_uploaded.append(ckpt.name)
        return newly_uploaded

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception as exc:
                _log(f"CheckpointUploader background scan error: {exc}")
            self._stop.wait(self.poll_interval_s)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="ckpt-uploader", daemon=True)
        self._thread.start()

    def flush(self, extra_files: Sequence[Path] = ()) -> list[str]:
        """Stop watcher, flush all remaining checkpoints, and upload trailing logs/telemetry."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None
        self.scan_once()
        for fpath in extra_files:
            if fpath.is_file() and fpath.name != "README.md":
                self.hf_api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"{self.path_prefix}/logs/{fpath.name}",
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=f"Upload log {fpath.name}",
                )
        return self.uploaded_checkpoints

    def __enter__(self) -> CheckpointUploader:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.flush()


def parse_nan_inf_count(log_text: str) -> int:
    """Count NaN/Inf metric values in Halo/TRL training logs."""
    count = 0
    for line in log_text.splitlines():
        match = _LOG_DICT_RE.search(line)
        if not match:
            continue
        raw = match.group(1)
        # Replace bare Python nan/inf tokens that ast.literal_eval cannot parse directly.
        sanitized = re.sub(r"\b(?:float\(['\"]nan['\"]\)|nan|NaN)\b", "'nan'", raw)
        sanitized = re.sub(r"\b(?:float\(['\"]-?inf['\"]\)|-?inf|Inf)\b", "'inf'", sanitized)
        try:
            rec = ast.literal_eval(sanitized)
        except Exception:
            if re.search(r"\b(?:nan|inf)\b", raw, flags=re.IGNORECASE):
                count += 1
            continue
        if not isinstance(rec, dict):
            continue
        for val in rec.values():
            if isinstance(val, (int, float)):
                fv = float(val)
                if math.isnan(fv) or math.isinf(fv):
                    count += 1
            elif isinstance(val, str) and val.strip().lower() in ("nan", "inf", "-inf"):
                count += 1
    return count


# ---------------------------------------------------------------------------
# Dual-GPU evaluation, <think> transcript stats, Seed-0 fast-fail gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Seed0GateConfig:
    """Owner's Seed-0 fast-fail gate thresholds on ``dev_ul_45``."""

    min_passed: int = 24
    max_loops: int = 0
    min_mean_think_chars: float = 350.0


@dataclass(frozen=True)
class EvalGateStats:
    """True ``<think>`` and pass statistics extracted from ``episodes.jsonl``."""

    total_episodes: int
    passed_episodes: int
    loop_count: int
    mean_think_chars: float


def extract_think_stats_from_episodes(
    episodes_jsonl: Path,
    *,
    loop_think_threshold: int = 10000,
) -> EvalGateStats:
    """Compute true ``<think>`` stats directly from ``ep['transcript']['messages']``."""
    total = 0
    passed = 0
    loops = 0
    think_lengths: list[int] = []

    for line in episodes_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        total += 1
        score = ep.get("score") or {}
        if bool(score.get("i_tgc")) or bool(score.get("full_pass")):
            passed += 1

        transcript = ep.get("transcript") or {}
        messages = transcript.get("messages") or []
        ep_has_loop = False
        for msg in messages:
            if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
                continue
            content = str(msg.get("content") or "")
            if has_unbalanced_think_tags(content):
                ep_has_loop = True
            blocks = extract_think_blocks(content)
            for block in blocks:
                think_lengths.append(len(block))
                if len(block) > loop_think_threshold:
                    ep_has_loop = True
        if ep_has_loop:
            loops += 1

    mean_think = (sum(think_lengths) / len(think_lengths)) if think_lengths else 0.0
    return EvalGateStats(
        total_episodes=total,
        passed_episodes=passed,
        loop_count=loops,
        mean_think_chars=round(mean_think, 2),
    )


_DEFAULT_SEED0_GATE = Seed0GateConfig()


def evaluate_seed0_gate(stats: EvalGateStats, gate: Seed0GateConfig = _DEFAULT_SEED0_GATE) -> bool:
    """Return True iff Seed-0 stats satisfy pass count, zero loops, and mean ``<think>`` length."""
    return (
        stats.passed_episodes >= gate.min_passed
        and stats.loop_count <= gate.max_loops
        and stats.mean_think_chars >= gate.min_mean_think_chars
    )


def terminate_process_cleanly(proc: Any, *, timeout_s: float = 15.0) -> None:
    """Gracefully stop a vLLM subprocess (terminate -> wait -> kill); never shell ``pkill -9 -f vllm``."""
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()


def build_dual_eval_commands(
    paths: WorkPaths,
    *,
    model_dir: Path,
    gpu_index: int,
    port: int,
    seed: int,
    served_model: str = "policy",
    user_sim_base_url: str | None = None,
    include_general: bool = False,
    gpu_devices: str | None = None,
    tensor_parallel_size: int = 1,
    max_model_len: int = 65536,
    gpu_memory_utilization: float = 0.90,
    policy_max_tokens: int = 4096,
) -> dict[str, Any]:
    """Build vLLM, AppWorld ``dev_ul_45``, and optional General Canary commands bound to ``paths``."""
    vllm_cmd = [
        "vllm",
        "serve",
        str(model_dir),
        "--host",
        DEFAULT_LOCAL_HOST,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--config-format",
        "mistral",
        "--tokenizer-mode",
        "mistral",
        "--reasoning-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--enable-prefix-caching",
        "--served-model-name",
        served_model,
    ]
    eval_out = paths.evals_dir / f"{model_dir.name}_seed{seed}"
    appworld_cmd = [
        sys.executable,
        str(paths.repo_dir / "projects" / "appworld_ul" / "scripts" / "run_eval.py"),
        "--suite",
        "appworld_ul",
        "--manifest",
        "dev_ul_45",
        "--overlay-jsonl",
        str(paths.dev_ul_45),
        "--seed",
        str(seed),
        "--policy-backend",
        "local_vllm",
        "--policy-provider",
        "local_vllm",
        "--policy-base-url",
        local_endpoint(port, path="/v1"),
        "--policy-model",
        served_model,
        "--policy-max-tokens",
        str(policy_max_tokens),
        "--policy-keep-think-history",
        "--user-sim-backend",
        "openai",
        "--user-sim-provider",
        DEFAULT_USER_SIM_PROVIDER,
        "--user-sim-model",
        DEFAULT_USER_SIM_MODEL,
        "--output-dir",
        str(eval_out),
    ]
    if user_sim_base_url:
        appworld_cmd.extend(["--user-sim-base-url", user_sim_base_url])

    cmds: dict[str, Any] = {
        "env": {"CUDA_VISIBLE_DEVICES": gpu_devices if gpu_devices is not None else str(gpu_index)},
        "vllm_serve": vllm_cmd,
        "appworld_eval": appworld_cmd,
    }
    if include_general:
        cmds["general_canary"] = [
            sys.executable,
            str(paths.repo_dir / "projects" / "appworld_ul" / "scripts" / "general_canary.py"),
            "run",
            "--provider",
            "local_vllm",
            "--base-url",
            local_endpoint(port, path="/v1"),
            "--model",
            served_model,
            "--seed",
            str(seed),
            "--output-dir",
            str(paths.evals_dir / f"{model_dir.name}_general"),
        ]
    return cmds


def _select_midpoint_and_final(ckpt_dirs: Sequence[Path]) -> list[Path]:
    ordered = list(ckpt_dirs)
    if len(ordered) <= 1:
        return ordered
    mid = ordered[len(ordered) // 2 - 1]
    final = ordered[-1]
    return [mid, final] if mid != final else [final]


def run_dual_gpu_eval(
    paths: WorkPaths,
    ckpt_dirs: Sequence[Path],
    *,
    run_single_eval: Callable[[Path, int, int, int, bool], EvalGateStats],
    gate: Seed0GateConfig = _DEFAULT_SEED0_GATE,
) -> dict[str, Any]:
    """Run Phase A (Midpoint vs Final Seed 0 in parallel on GPU 0/1) and gated Phase B (Seed 1+General / Seed 2)."""
    candidates = _select_midpoint_and_final(ckpt_dirs)
    if not candidates:
        return {"phase_a_passed": False, "winner": None, "phase_a": {}, "phase_b": {}}

    phase_a: dict[str, EvalGateStats] = {}
    with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
        futures = {
            pool.submit(run_single_eval, ckpt, idx, 8000 + idx, 0, False): ckpt
            for idx, ckpt in enumerate(candidates)
        }
        for fut, ckpt in futures.items():
            phase_a[ckpt.name] = fut.result()

    passing = [(ckpt, phase_a[ckpt.name]) for ckpt in candidates if evaluate_seed0_gate(phase_a[ckpt.name], gate)]
    if not passing:
        return {
            "phase_a_passed": False,
            "winner": None,
            "phase_a": {k: vars(v) for k, v in phase_a.items()},
            "phase_b": {},
        }

    passing.sort(key=lambda item: (item[1].passed_episodes, -item[1].loop_count, item[1].mean_think_chars), reverse=True)
    winner_ckpt = passing[0][0]

    phase_b: dict[str, EvalGateStats] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_seed1 = pool.submit(run_single_eval, winner_ckpt, 0, 8000, 1, True)
        f_seed2 = pool.submit(run_single_eval, winner_ckpt, 1, 8001, 2, False)
        phase_b["seed1_plus_general"] = f_seed1.result()
        phase_b["seed2"] = f_seed2.result()

    return {
        "phase_a_passed": True,
        "winner": winner_ckpt.name,
        "phase_a": {k: vars(v) for k, v in phase_a.items()},
        "phase_b": {k: vars(v) for k, v in phase_b.items()},
    }


@dataclass(frozen=True)
class PipelineResult:
    """Outcome of one remote train + flush + gated dual-GPU eval run."""

    train_rc: int
    nan_inf_count: int
    uploaded_checkpoints: list[str]
    eval_ran: bool
    eval_result: dict[str, Any] | None


def execute_train_and_eval_pipeline(
    *,
    paths: WorkPaths,
    train_fn: Callable[[WorkPaths], int],
    eval_fn: Callable[[WorkPaths, list[Path]], dict[str, Any]],
    hf_api: Any,
    hf_repo_id: str,
    hf_path_prefix: str,
    watcher_poll_s: float = 10.0,
) -> PipelineResult:
    """Run training with live checkpoint uploading; always flush to HF and run eval if clean checkpoints exist."""
    uploader = CheckpointUploader(
        checkpoints_dir=paths.checkpoints_dir,
        hf_api=hf_api,
        repo_id=hf_repo_id,
        path_prefix=hf_path_prefix,
        poll_interval_s=watcher_poll_s,
    )
    train_rc = 1
    nan_inf_count = 0
    uploaded: list[str] = []
    eval_ran = False
    eval_result: dict[str, Any] | None = None

    uploader.start()
    try:
        train_rc = int(train_fn(paths))
    finally:
        paths.run_rc.parent.mkdir(parents=True, exist_ok=True)
        paths.run_rc.write_text(f"{train_rc}\n", encoding="utf-8")
        if paths.master_log.is_file():
            nan_inf_count = parse_nan_inf_count(paths.master_log.read_text(encoding="utf-8", errors="replace"))
        uploaded = uploader.flush(extra_files=(paths.master_log, paths.train_yaml, paths.run_rc))
        saved_ckpts = discover_saved_checkpoints(paths.checkpoints_dir)
        if saved_ckpts and nan_inf_count == 0:
            eval_ran = True
            eval_result = eval_fn(paths, saved_ckpts)

    return PipelineResult(
        train_rc=train_rc,
        nan_inf_count=nan_inf_count,
        uploaded_checkpoints=uploaded,
        eval_ran=eval_ran,
        eval_result=eval_result,
    )


def build_remote_stage_commands(
    paths: WorkPaths,
    *,
    topology: GpuTopology = TOPOLOGY_2X_80GB,
) -> dict[str, str]:
    """Build shell command templates referencing ``WorkPaths`` and ``GpuTopology`` so stages cannot diverge."""
    vllm_serve_cmd = (
        f"CUDA_VISIBLE_DEVICES={topology.vllm_gpus} vllm serve {paths.sft_merged} "
        f"--host {DEFAULT_LOCAL_HOST} --port 8000 "
        f"--tensor-parallel-size {topology.vllm_tp_size} "
        f"--config-format mistral --tokenizer-mode mistral --max-model-len {topology.vllm_max_model_len} "
        f"--gpu-memory-utilization {topology.vllm_gpu_memory_utilization:.2f} --dtype auto "
        f"--weight-transfer-config '{{\"backend\": \"nccl\"}}' "
        f"--return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching"
    )
    if topology.trainer_world_size > 1:
        launcher = f"torchrun --nproc_per_node={topology.trainer_world_size}"
    else:
        launcher = "python"
    train_cmd = (
        f"CUDA_VISIBLE_DEVICES={topology.trainer_gpus} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"{launcher} {paths.repo_dir}/projects/appworld_ul/scripts/train_grpo_wrapper.py {paths.train_yaml} "
        f"2>&1 | tee {paths.master_log}; echo ${{PIPESTATUS[0]}} > {paths.run_rc}"
    )
    return {
        "download_assets": (
            f"python -m projects.appworld_ul.scripts.cloud_runner.remote_ops download "
            f"--work-dir {paths.work_dir} "
            f"--base-model {paths.base_model} --sft-adapter {paths.sft_adapter} "
            f"--tasks-jsonl {paths.tasks_jsonl} --dev-ul-45 {paths.dev_ul_45}"
        ),
        "fold_adapter": (
            f"python -m projects.appworld_ul.scripts.cloud_runner.remote_ops fold "
            f"--work-dir {paths.work_dir} "
            f"--base-model {paths.base_model} --sft-adapter {paths.sft_adapter} "
            f"--sft-merged {paths.sft_merged}"
        ),
        "vllm_serve": vllm_serve_cmd,
        "train_cispo": train_cmd,
        "dual_eval": (
            f"python -m projects.appworld_ul.scripts.cloud_runner.remote_ops eval "
            f"--work-dir {paths.work_dir} --topology {topology.name} "
            f"--checkpoints-dir {paths.checkpoints_dir} --dev-ul-45 {paths.dev_ul_45} "
            f"--evals-dir {paths.evals_dir}"
        ),
    }


# ---------------------------------------------------------------------------
# Built-in localhost Baseten rate-limit proxy (120 RPM / 2.1M TPM + 429 retry)
# ---------------------------------------------------------------------------

UpstreamSender = Callable[[str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]]


class BasetenRateLimitProxy:
    """Localhost OpenAI-compatible proxy enforcing 120 RPM / 2.1M TPM and 429 backoff for Baseten Flash-Fast."""

    def __init__(
        self,
        *,
        api_key: str,
        upstream_base: str = DEFAULT_BASETEN_BASE_URL,
        host: str = DEFAULT_LOCAL_HOST,
        port: int = 0,
        rpm: int = 120,
        tpm: int = 2_100_000,
        max_retries: int = 5,
        upstream_sender: UpstreamSender | None = None,
    ) -> None:
        self._api_key = api_key
        self.upstream_base = upstream_base.rstrip("/")
        self.host = host
        self.requested_port = port
        self.rpm = rpm
        self.tpm = tpm
        self.max_retries = max_retries
        self._sender = upstream_sender or self._http_forward
        self._lock = threading.Lock()
        self._req_times: deque[float] = deque()
        self._tok_events: deque[tuple[float, int]] = deque()
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("BasetenRateLimitProxy is not started")
        addr, bound_port = self._server.server_address[:2]
        return local_endpoint(int(bound_port), host=str(addr))

    def _acquire_slot(self, est_tokens: int) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self._req_times and self._req_times[0] < cutoff:
                    self._req_times.popleft()
                while self._tok_events and self._tok_events[0][0] < cutoff:
                    self._tok_events.popleft()
                used_tokens = sum(t for _, t in self._tok_events)
                if len(self._req_times) < self.rpm and used_tokens + est_tokens <= self.tpm:
                    self._req_times.append(now)
                    self._tok_events.append((now, est_tokens))
                    return
                wait_s = 0.05
            time.sleep(wait_s)

    def _resolve_upstream_url(self, path: str) -> str:
        rel = path.lstrip("/")
        if self.upstream_base.endswith("/v1") and (rel == "v1" or rel.startswith("v1/")):
            rel = rel[3:] if rel.startswith("v1/") else ""
        return f"{self.upstream_base}/{rel}" if rel else self.upstream_base

    def _http_forward(self, path: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        url = self._resolve_upstream_url(path)
        fwd_headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": headers.get("Content-Type", "application/json"),
        }
        req = urllib.request.Request(url, data=body, headers=fwd_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), exc.read()

    def forward_with_retries(self, path: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        est_tokens = max(1, len(body) // 4)
        for attempt in range(self.max_retries + 1):
            self._acquire_slot(est_tokens)
            status, resp_headers, resp_body = self._sender(path, headers, body)
            if status not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                return status, resp_headers, resp_body
            retry_after = resp_headers.get("Retry-After") or resp_headers.get("retry-after")
            delay = float(retry_after) if retry_after is not None else min(30.0, 0.5 * (2**attempt))
            time.sleep(delay)
        raise RuntimeError("Unreachable retry loop exit")

    def start(self) -> None:
        proxy = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                status, resp_headers, resp_body = proxy.forward_with_retries(self.path, dict(self.headers), body)
                self.send_response(status)
                self.send_header("Content-Type", resp_headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = http.server.ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="baseten-proxy", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> BasetenRateLimitProxy:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Remote container CLI subcommands (download, fold, proxy, train-watch, eval-upload)
# ---------------------------------------------------------------------------


def _hf_api_from_env() -> Any:
    from huggingface_hub import HfApi  # noqa: PLC0415

    token = os.environ.get("HF_TOKEN") or None
    return HfApi(token=token)


def _has_complete_sharded_weights(model_dir: Path) -> bool:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return False
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = idx.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        return False
    return all((model_dir / shard).is_file() and (model_dir / shard).stat().st_size > 0 for shard in set(weight_map.values()))


def _has_matching_adapter_chain_cache(out_dir: Path, expected_chain: Sequence[str]) -> bool:
    if not (_has_complete_sharded_weights(out_dir) and all((out_dir / f).is_file() for f in MISTRAL_SERVING_FILES)):
        return False
    marker = out_dir / ADAPTER_CHAIN_MARKER
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return list(data.get("adapter_chain") or []) == list(expected_chain)


def _cmd_download(args: argparse.Namespace) -> int:
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    token = os.environ.get("HF_TOKEN") or None
    paths = WorkPaths(args.work_dir)
    base_dir = Path(args.base_model)
    adapter_dir = Path(args.sft_adapter)
    tasks_path = Path(args.tasks_jsonl)
    dev_path = Path(args.dev_ul_45)
    eval_only = bool(getattr(args, "eval_only", False))
    chain = resolve_adapter_chain(getattr(args, "adapter_chain", None))
    chain_dir = Path(getattr(args, "adapter_chain_dir", None) or (paths.work_dir / "adapter_chain"))
    merged_dir = Path(getattr(args, "sft_merged", None) or paths.sft_merged)
    for d in (paths.work_dir, base_dir, adapter_dir, chain_dir, tasks_path.parent, dev_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    merged_ready = (
        _has_matching_adapter_chain_cache(merged_dir, chain)
        if chain
        else (
            _has_complete_sharded_weights(merged_dir)
            and all((merged_dir / f).is_file() for f in MISTRAL_SERVING_FILES)
        )
    )
    if eval_only and merged_ready:
        _log(f"Eval-only: merged base already complete at {merged_dir}; skipping base_model/adapters/tasks download")
    else:
        if not _has_complete_sharded_weights(base_dir):
            _log(f"Downloading base model {_DEFAULTS['base_model_id']} -> {base_dir}")
            snapshot_download(
                repo_id=_DEFAULTS["base_model_id"],
                local_dir=str(base_dir),
                ignore_patterns=["consolidated*.safetensors", "*.pt", "*.bin"],
                token=token,
            )
        else:
            _log(f"Base model already present at {base_dir}")

        if chain:
            missing = [
                sub for sub in chain if not all((chain_dir / sub / f).is_file() for f in CORE_ADAPTER_FILES)
            ]
            if missing:
                _log(f"Downloading {len(missing)}/{len(chain)} chain adapters from {_DEFAULTS['sft_adapters_repo']} -> {chain_dir}")
                snapshot_download(
                    repo_id=_DEFAULTS["sft_adapters_repo"],
                    repo_type="model",
                    allow_patterns=[f"{sub}/*" for sub in missing],
                    local_dir=str(chain_dir),
                    token=token,
                )
            for sub in chain:
                if not all((chain_dir / sub / f).is_file() for f in CORE_ADAPTER_FILES):
                    raise FileNotFoundError(f"Chain adapter missing core files after download: {chain_dir / sub}")
            _log(f"All {len(chain)} adapter-chain links ready under {chain_dir}")
        elif not all((adapter_dir / f).is_file() for f in CORE_ADAPTER_FILES):
            subpath = _DEFAULTS["sft_adapter_subpath"].strip("/")
            _log(f"Downloading SFT adapter {_DEFAULTS['sft_adapters_repo']}/{subpath} -> {adapter_dir}")
            stage = paths.work_dir / "_sft_dl"
            snapshot_download(
                repo_id=_DEFAULTS["sft_adapters_repo"],
                repo_type="model",
                allow_patterns=[f"{subpath}/*"],
                local_dir=str(stage),
                token=token,
            )
            src = stage / subpath
            for item in sorted(src.iterdir()):
                if item.is_file():
                    shutil.copy2(item, adapter_dir / item.name)
            shutil.rmtree(stage, ignore_errors=True)
        else:
            _log(f"SFT adapter already present at {adapter_dir}")

        if not eval_only:
            if not tasks_path.is_file() or tasks_path.stat().st_size == 0:
                _log(f"Downloading tasks pool {_DEFAULTS['tasks_bucket_id']}/{_DEFAULTS['tasks_bucket_path']} -> {tasks_path}")
                api = _hf_api_from_env()
                api.download_bucket_files(
                    _DEFAULTS["tasks_bucket_id"],
                    [(_DEFAULTS["tasks_bucket_path"], str(tasks_path))],
                )
            else:
                _log(f"Tasks JSONL already present at {tasks_path}")

    if not dev_path.is_file() or dev_path.stat().st_size == 0:
        _log(f"Downloading dev_ul_45 {_DEFAULTS['evals_repo']}/{_DEFAULTS['dev_ul_45_path']} -> {dev_path}")
        dl = hf_hub_download(
            repo_id=_DEFAULTS["evals_repo"],
            filename=_DEFAULTS["dev_ul_45_path"],
            repo_type="dataset",
            revision=_DEFAULTS["evals_revision"],
            token=token,
        )
        shutil.copy2(dl, dev_path)
    else:
        _log(f"dev_ul_45 already present at {dev_path}")
    return 0


def ensure_checkpoint_local(
    work_dir: Path,
    checkpoint: str,
    *,
    hf_ckpt_repo: str | None = None,
    hf_ckpt_prefix: str | None = None,
    download_fn: Callable[..., Any] | None = None,
) -> Path:
    """Ensure ``work_dir/checkpoints/<checkpoint>`` has core adapter files (reuse local/archived or pull from HF)."""
    paths = WorkPaths(work_dir)
    dst = paths.checkpoints_dir / checkpoint
    if all((dst / f).is_file() for f in CORE_ADAPTER_FILES):
        _log(f"Checkpoint already present locally at {dst}")
        return dst

    # Recover from warm-disk archived prev_checkpoints_* directories before hitting HF.
    for prev_dir in sorted(work_dir.glob("prev_checkpoints_*"), reverse=True):
        candidate = prev_dir / checkpoint
        if all((candidate / f).is_file() for f in CORE_ADAPTER_FILES):
            dst.mkdir(parents=True, exist_ok=True)
            for item in sorted(candidate.iterdir()):
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
            _log(f"Recovered {checkpoint} from warm-disk archive {candidate} -> {dst}")
            return dst

    repo_id = hf_ckpt_repo or _DEFAULTS["sft_adapters_repo"]
    prefix = (hf_ckpt_prefix or _DEFAULTS["hf_ckpt_prefix"]).strip("/")
    subpath = f"{prefix}/{checkpoint}"
    _log(f"Downloading {checkpoint} from {repo_id}/{subpath} -> {dst}")
    stage = work_dir / f"_ckpt_dl_{checkpoint}"
    dl_fn = download_fn
    if dl_fn is None:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        dl_fn = snapshot_download
    dl_fn(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[f"{subpath}/*"],
        local_dir=str(stage),
        token=os.environ.get("HF_TOKEN") or None,
    )
    src = stage / subpath
    if not all((src / f).is_file() for f in CORE_ADAPTER_FILES):
        raise FileNotFoundError(f"Downloaded checkpoint missing core adapter files at {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.is_file():
            shutil.copy2(item, dst / item.name)
    shutil.rmtree(stage, ignore_errors=True)
    return dst


def _cmd_download_ckpt(args: argparse.Namespace) -> int:
    ensure_checkpoint_local(
        Path(args.work_dir),
        str(args.checkpoint),
        hf_ckpt_repo=args.hf_ckpt_repo,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
    )
    return 0


def select_seed0_winner(
    evals_dir: Path,
    checkpoints: Sequence[str],
    *,
    min_passed: int = 24,
    max_loops: int = 0,
    min_mean_think_chars: float = 0.0,
) -> dict[str, Any]:
    """Evaluate Seed-0 ``episodes.jsonl`` across checkpoints and pick the best checkpoint passing the gate."""
    gate = Seed0GateConfig(min_passed=min_passed, max_loops=max_loops, min_mean_think_chars=min_mean_think_chars)
    results: dict[str, dict[str, Any]] = {}
    passing: list[tuple[str, EvalGateStats]] = []
    for ckpt in checkpoints:
        ep_path = evals_dir / f"{ckpt}_seed0" / "episodes.jsonl"
        if not ep_path.is_file():
            results[ckpt] = {"missing": True, "passed": False}
            continue
        stats = extract_think_stats_from_episodes(ep_path)
        ok = evaluate_seed0_gate(stats, gate)
        results[ckpt] = {"passed": ok, **vars(stats)}
        if ok:
            passing.append((ckpt, stats))
    passing.sort(key=lambda item: (item[1].passed_episodes, -item[1].loop_count, item[1].mean_think_chars), reverse=True)
    winner = passing[0][0] if passing else None
    return {"passed": winner is not None, "winner": winner, "results": results}


def _cmd_select_winner(args: argparse.Namespace) -> int:
    ckpts = [c.strip() for c in str(args.checkpoints).split(",") if c.strip()]
    out = select_seed0_winner(
        Path(args.evals_dir),
        ckpts,
        min_passed=int(args.min_passed),
        max_loops=int(args.max_loops),
        min_mean_think_chars=float(args.min_mean_think_chars),
    )
    sys.stdout.write(json.dumps(out) + "\n")
    return 0 if out["passed"] else 2


def _cmd_fold(args: argparse.Namespace) -> int:
    paths = WorkPaths(args.work_dir)
    base_dir = Path(args.base_model)
    adapter_dir = Path(args.sft_adapter)
    out_dir = Path(args.sft_merged)
    chain = resolve_adapter_chain(getattr(args, "adapter_chain", None))

    if chain:
        if _has_matching_adapter_chain_cache(out_dir, chain):
            _log(f"Merged adapter-chain checkpoint already cached at {out_dir} ({len(chain)} links)")
            return 0
        chain_dir = Path(getattr(args, "adapter_chain_dir", None) or (paths.work_dir / "adapter_chain"))
        adapter_dirs = [chain_dir / sub for sub in chain]
        res = fold_adapter_chain(base_dir, adapter_dirs, out_dir, adapter_labels=chain)
        _log(f"Sequential chain fold complete ({len(chain)} links): {json.dumps(res)}")
        return 0

    @dataclass(frozen=True)
    class _FoldView:
        base_model: Path
        sft_adapter: Path
        sft_merged: Path

    target_paths: Any = (
        paths
        if (base_dir == paths.base_model and adapter_dir == paths.sft_adapter and out_dir == paths.sft_merged)
        else _FoldView(base_model=base_dir, sft_adapter=adapter_dir, sft_merged=out_dir)
    )
    if _has_complete_sharded_weights(out_dir) and all((out_dir / f).is_file() for f in MISTRAL_SERVING_FILES):
        _log(f"Merged checkpoint already complete at {out_dir}")
        return 0
    res = fold_adapter(target_paths)
    _log(f"Fold complete: {json.dumps(res)}")
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY is required to run BasetenRateLimitProxy")
    proxy = BasetenRateLimitProxy(api_key=api_key, host=args.host, port=args.port)
    stop_evt = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_evt.set())
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())
    with proxy:
        _log(f"BasetenRateLimitProxy listening at {proxy.base_url}")
        while not stop_evt.is_set():
            stop_evt.wait(1.0)
    return 0


def _upload_evals_tree(api: Any, local_dir: Path, *, repo_id: str, path_prefix: str) -> None:
    if not local_dir.is_dir():
        return
    for fp in sorted(local_dir.rglob("*")):
        if not fp.is_file() or fp.name == "README.md":
            continue
        rel = fp.relative_to(local_dir).as_posix()
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"{path_prefix.strip('/')}/{rel}",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload eval artifact {rel}",
        )


def _cmd_train_watch(args: argparse.Namespace) -> int:
    paths = WorkPaths(args.work_dir)
    topo = resolve_topology(args.topology)
    api = _hf_api_from_env()
    ckpt_repo = args.hf_ckpt_repo or _DEFAULTS["sft_adapters_repo"]
    ckpt_prefix = (args.hf_ckpt_prefix or _DEFAULTS["hf_ckpt_prefix"]).strip("/")
    evals_repo = args.hf_evals_repo or _DEFAULTS["evals_repo"]
    evals_prefix = (args.hf_evals_prefix or _DEFAULTS["hf_evals_prefix"]).strip("/")
    watchdog_s = int(args.watchdog_seconds)

    if topo.trainer_world_size > 1:
        cmd = [
            "torchrun",
            f"--nproc_per_node={topo.trainer_world_size}",
            str(paths.repo_dir / "projects" / "appworld_ul" / "scripts" / "train_grpo_wrapper.py"),
            str(paths.train_yaml),
        ]
    else:
        cmd = [
            sys.executable,
            str(paths.repo_dir / "projects" / "appworld_ul" / "scripts" / "train_grpo_wrapper.py"),
            str(paths.train_yaml),
        ]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = topo.trainer_gpus
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = f"{paths.repo_dir}:/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")

    uploader = CheckpointUploader(
        checkpoints_dir=paths.checkpoints_dir,
        hf_api=api,
        repo_id=ckpt_repo,
        path_prefix=ckpt_prefix,
        poll_interval_s=15.0,
    )
    train_rc = 1
    uploader.start()
    try:
        _log(f"Launching training (max_attempts=1, watchdog={watchdog_s}s): {shlex.join(cmd)}")
        paths.master_log.parent.mkdir(parents=True, exist_ok=True)
        with paths.master_log.open("a", encoding="utf-8") as logf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            deadline = time.monotonic() + watchdog_s
            timed_out = False

            def _drain() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    logf.write(line)
                    logf.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()

            reader = threading.Thread(target=_drain, daemon=True)
            reader.start()
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    timed_out = True
                    _log(f"Watchdog {watchdog_s}s reached; sending SIGTERM to trainer")
                    terminate_process_cleanly(proc, timeout_s=30.0)
                    break
                time.sleep(2.0)
            reader.join(timeout=15.0)
            train_rc = 124 if timed_out else int(proc.returncode or 0)
    finally:
        paths.run_rc.write_text(f"{train_rc}\n", encoding="utf-8")
        uploaded = uploader.flush()
        _log(f"Flushed checkpoints to {ckpt_repo}/{ckpt_prefix}: {uploaded}")
        for extra in (paths.master_log, paths.train_yaml, paths.run_rc, paths.work_dir / "vllm.log"):
            if extra.is_file() and extra.name != "README.md":
                try:
                    api.upload_file(
                        path_or_fileobj=str(extra),
                        path_in_repo=f"{evals_prefix}/logs/{extra.name}",
                        repo_id=evals_repo,
                        repo_type="dataset",
                        commit_message=f"Upload train log {extra.name}",
                    )
                except Exception as exc:
                    _log(f"Warning: failed uploading log {extra.name}: {exc}")
    return train_rc


def _cmd_eval_upload(args: argparse.Namespace) -> int:
    api = _hf_api_from_env()
    evals_repo = args.hf_evals_repo or _DEFAULTS["evals_repo"]
    evals_prefix = (args.hf_evals_prefix or _DEFAULTS["hf_evals_prefix"]).strip("/")
    remote_prefix = evals_prefix if getattr(args, "exact_prefix", False) else f"{evals_prefix}/evals"
    _upload_evals_tree(api, Path(args.evals_dir), repo_id=evals_repo, path_prefix=remote_prefix)
    _log(f"Uploaded evals from {args.evals_dir} to {evals_repo}/{remote_prefix}")
    return 0


def _cmd_check_gate(args: argparse.Namespace) -> int:
    stats = extract_think_stats_from_episodes(Path(args.episodes_jsonl))
    gate = Seed0GateConfig(
        min_passed=int(getattr(args, "min_passed", 24)),
        max_loops=int(getattr(args, "max_loops", 0)),
    )
    passed = evaluate_seed0_gate(stats, gate)
    out = {"passed": passed, **vars(stats)}
    sys.stdout.write(json.dumps(out) + "\n")
    return 0 if passed else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remote CloudRift container operations.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--work-dir", type=Path, default=Path("/work"))
    p_dl.add_argument("--base-model", type=Path, default=Path("/work/base_model"))
    p_dl.add_argument("--sft-adapter", type=Path, default=Path("/work/sft_adapter"))
    p_dl.add_argument("--sft-merged", type=Path, default=None)
    p_dl.add_argument("--adapter-chain", default=None)
    p_dl.add_argument("--adapter-chain-dir", type=Path, default=None)
    p_dl.add_argument("--tasks-jsonl", type=Path, default=Path("/work/tasks.jsonl"))
    p_dl.add_argument("--dev-ul-45", type=Path, default=Path("/work/dev_ul_45.jsonl"))
    p_dl.add_argument("--eval-only", action="store_true")

    p_dc = sub.add_parser("download-ckpt")
    p_dc.add_argument("--work-dir", type=Path, default=Path("/work"))
    p_dc.add_argument("--checkpoint", required=True)
    p_dc.add_argument("--hf-ckpt-repo", default=None)
    p_dc.add_argument("--hf-ckpt-prefix", default=None)

    p_fold = sub.add_parser("fold")
    p_fold.add_argument("--work-dir", type=Path, default=Path("/work"))
    p_fold.add_argument("--base-model", type=Path, default=Path("/work/base_model"))
    p_fold.add_argument("--sft-adapter", type=Path, default=Path("/work/sft_adapter"))
    p_fold.add_argument("--sft-merged", type=Path, default=Path("/work/sft_merged"))
    p_fold.add_argument("--adapter-chain", default=None)
    p_fold.add_argument("--adapter-chain-dir", type=Path, default=None)

    p_px = sub.add_parser("proxy")
    p_px.add_argument("--host", default=DEFAULT_LOCAL_HOST)
    p_px.add_argument("--port", type=int, default=8899)

    p_tw = sub.add_parser("train-watch")
    p_tw.add_argument("--work-dir", type=Path, default=Path("/work"))
    p_tw.add_argument("--topology", default=TOPOLOGY_2X_80GB.name)
    p_tw.add_argument("--watchdog-seconds", type=int, default=10800)
    p_tw.add_argument("--hf-ckpt-repo", default=None)
    p_tw.add_argument("--hf-ckpt-prefix", default=None)
    p_tw.add_argument("--hf-evals-repo", default=None)
    p_tw.add_argument("--hf-evals-prefix", default=None)

    p_eu = sub.add_parser("eval-upload")
    p_eu.add_argument("--evals-dir", type=Path, default=Path("/work/evals"))
    p_eu.add_argument("--hf-evals-repo", default=None)
    p_eu.add_argument("--hf-evals-prefix", default=None)
    p_eu.add_argument("--exact-prefix", action="store_true")

    p_gate = sub.add_parser("check-gate")
    p_gate.add_argument("--episodes-jsonl", type=Path, required=True)
    p_gate.add_argument("--min-passed", type=int, default=24)
    p_gate.add_argument("--max-loops", type=int, default=0)

    p_win = sub.add_parser("select-winner")
    p_win.add_argument("--evals-dir", type=Path, default=Path("/work/evals"))
    p_win.add_argument("--checkpoints", required=True)
    p_win.add_argument("--min-passed", type=int, default=24)
    p_win.add_argument("--max-loops", type=int, default=0)
    p_win.add_argument("--min-mean-think-chars", type=float, default=0.0)

    ns = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {
        "download": _cmd_download,
        "download-ckpt": _cmd_download_ckpt,
        "fold": _cmd_fold,
        "proxy": _cmd_proxy,
        "train-watch": _cmd_train_watch,
        "eval-upload": _cmd_eval_upload,
        "check-gate": _cmd_check_gate,
        "select-winner": _cmd_select_winner,
    }
    return handlers[ns.command](ns)


if __name__ == "__main__":
    raise SystemExit(main())
