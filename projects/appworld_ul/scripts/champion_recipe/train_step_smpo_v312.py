#!/usr/bin/env python3
"""Step 3: 1-epoch Halo Native SMPO surgical preference polish (step_smpo_v3_12) on HF 1x H200 (hopper-1.3.0).

Length-agnostic SimPO + SFT-anchor hybrid (scripts/training/preference/smpo.py, SMPOConfig):
  - Reference-free (single 14B folded rft_v3_8_tgc model in VRAM!)
  - Exact per-token mean log-prob (100% length-agnostic!)
  - loss_type: smooth_lower_bound (squared hinge, exact zero gradient once separated, zero collapse!)
  - Built-in SFT anchor (chosen_sft_ratio: 0.85) + unbiased clipping (lower_clip_percentile: 0.01, min_log_prob: null)
  - Linear margin curriculum (0.02 -> 0.25), lr=2.0e-6 cosine, 1 epoch, rsLoRA r=32 alpha=32 (280 modules).

ZERO 26 GiB merged checkpoint written to bucket!
Saves ONLY lightweight LoRA adapter (~244 MB) to <BUCKET_ROOT>/step_smpo_v3_12/adapter/ AND uploads to
<ADAPTERS_REPO>/v3_3/step_smpo_v3_12 (stripping README.md + file-by-file fallback).
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from projects.appworld_ul.hub_repos import EVALS_REPO  # noqa: E402

BUCKET_ROOT = Path(os.environ.get("HALO_BUCKET_ROOT", "/mnt/halo"))
MERGED_BUCKET_DIR = BUCKET_ROOT / "checkpoints" / "prorl_v3_4" / "round_3_merged"
CODE_BUCKET_TAR = Path(os.environ.get("HALO_CODE_TAR", str(BUCKET_ROOT / "cispo_v3_5" / "halo_code_65648d1b.tar.gz")))
PAIRS_BUCKET_PATH = BUCKET_ROOT / "step_smpo_v3_12" / "step_smpo_v3_12_pairs.jsonl"

RUN_DIR = BUCKET_ROOT / "step_smpo_v3_12"
BUCKET_ADAPTER_DIR = RUN_DIR / "adapter"
BUCKET_LOGS_DIR = RUN_DIR / "train_logs"

WORK = Path(os.environ.get("HALO_WORK_DIR", "/tmp/work"))
LOCAL_RFT_DIR = WORK / "rft_local"
ADAPTERS_DIR = WORK / "adapters"
FORK_DIR = WORK / "fork"
LOCAL_OUT = WORK / "train_out_step_smpo_v312"

ADAPTERS_REPO = os.environ.get("HALO_ADAPTERS_REPO", "livingweights/appworld-ul-v3-adapters")
RFT_ADAPTER_SUB = "v3_3/rft_v3_8_tgc"

MISTRAL_SERVING_FILES = (
    "params.json",
    "tekken.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def log(msg: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


def is_merged_complete(d: Path) -> bool:
    if not d.is_dir():
        return False
    idx_path = d / "model.safetensors.index.json"
    if not idx_path.is_file() or not (d / "config.json").is_file() or (d / "consolidated.safetensors").exists():
        return False
    for name in MISTRAL_SERVING_FILES:
        if not (d / name).is_file():
            return False
    shards = sorted(set(json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {}).values()))
    return bool(shards) and all((d / s).is_file() and (d / s).stat().st_size >= 1_000_000 for s in shards)


def _copy_file_buffered(src: Path, dst: Path, buf_bytes: int = 16 * 1024 * 1024) -> int:
    with src.open("rb") as fsrc, dst.open("wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=buf_bytes)
    return dst.stat().st_size


def copy_merged_to_local_nvme(src: Path, dst: Path) -> None:
    assert is_merged_complete(src), f"Missing/incomplete checkpoint: {src}"
    t0 = time.time()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(p for p in src.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
    others = sorted(p for p in src.iterdir() if p.is_file() and not p.name.endswith(".safetensors"))
    with ThreadPoolExecutor(max_workers=max(1, min(6, len(shards)))) as ex:
        total_bytes = sum(f.result() for f in [ex.submit(_copy_file_buffered, s, dst / s.name) for s in shards])
    for item in others:
        shutil.copy2(item, dst / item.name)
    assert is_merged_complete(dst)
    dt = max(time.time() - t0, 1e-3)
    log(f"Staged {total_bytes / (1024**3):.2f} GiB -> NVMe {dst} in {dt:.1f}s")


def map_adapter_module_to_base_key(adapter_module_prefix: str, weight_map: dict[str, str]) -> str:
    candidates = []
    if adapter_module_prefix.startswith("base_model.model.model.language_model."):
        tail = adapter_module_prefix[len("base_model.model.model.language_model.") :]
        candidates.append(f"language_model.model.{tail}.weight")
        candidates.append(f"model.language_model.{tail}.weight")
    if adapter_module_prefix.startswith("base_model.model."):
        tail = adapter_module_prefix[len("base_model.model.") :]
        candidates.append(f"{tail}.weight")
    candidates.append(f"{adapter_module_prefix}.weight")
    for cand in candidates:
        if cand in weight_map:
            return cand
    raise KeyError(f"Unmatched adapter module {adapter_module_prefix!r}")


def fold_adapter_into_local_shards(model_dir: Path, adapter_dir: Path, alpha: float = 1.0) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    lora_scale = (lora_alpha / math.sqrt(r)) if use_rslora else (lora_alpha / float(r))

    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118
            if k.endswith(".lora_A.weight"):
                pairs[k[: -len(".lora_A.weight")]]["A"] = f.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                pairs[k[: -len(".lora_B.weight")]]["B"] = f.get_tensor(k)
    assert len(pairs) == 280, f"Expected 280 modules, got {len(pairs)}"

    shard_tasks: dict[str, list[tuple[str, torch.Tensor, torch.Tensor]]] = defaultdict(list)
    for mod, ab in pairs.items():
        bk = map_adapter_module_to_base_key(mod, weight_map)
        shard_tasks[weight_map[bk]].append((bk, ab["A"], ab["B"]))

    raw_sq = scl_sq = 0.0
    folded = 0
    for shard_name, entries in sorted(shard_tasks.items()):
        sp = model_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():  # noqa: SIM118
                tensors[k] = f.get_tensor(k)
        for bk, a_cpu, b_cpu in entries:
            w_orig = tensors[bk]
            w_fp32 = w_orig.to(device=device, dtype=torch.float32)
            raw_d = (b_cpu.to(device=device, dtype=torch.float32) @ a_cpu.to(device=device, dtype=torch.float32)) * lora_scale
            scl_d = raw_d * alpha
            raw_sq += float(torch.linalg.norm(raw_d).item()) ** 2
            scl_sq += float(torch.linalg.norm(scl_d).item()) ** 2
            tensors[bk] = (w_fp32 + scl_d).to(dtype=w_orig.dtype).cpu()
            folded += 1
        tmp = sp.with_suffix(".safetensors.tmp")
        save_file(tensors, str(tmp), metadata=meta or {"format": "pt"})
        tmp.replace(sp)
        del tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert folded == 280
    rep = {
        "modules_folded": folded,
        "alpha": alpha,
        "global_raw_delta_frob": round(math.sqrt(raw_sq), 6),
        "global_scaled_delta_frob": round(math.sqrt(scl_sq), 6),
        "global_ratio": round(math.sqrt(scl_sq) / max(math.sqrt(raw_sq), 1e-12), 6),
        "fold_seconds": round(time.time() - t0, 2),
    }
    assert abs(rep["global_ratio"] - alpha) < 1e-4, rep
    log("FOLD VERIFIED (rft_v3_8_tgc -> SMPO base): " + json.dumps(rep))
    return rep


def parse_smpo_train_log(log_path: Path) -> dict[str, Any]:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    step_records: list[dict[str, Any]] = []
    nan_inf_steps: list[dict[str, Any]] = []
    tracked_keys = (
        "loss",
        "grad_norm",
        "rewards/margins",
        "rewards/accuracies",
        "logps/chosen",
        "logps/rejected",
        "sft_loss/chosen",
        "sft_loss/rejected",
        "target_margin",
    )
    series: dict[str, list[float]] = {k: [] for k in tracked_keys}
    for line in lines:
        m = re.search(r"(\{'loss':.*\})", line)
        if not m:
            continue
        try:
            rec = ast.literal_eval(m.group(1))
        except Exception:
            continue
        if not isinstance(rec, dict) or "loss" not in rec:
            continue
        parsed: dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, (int, float)):
                fv = float(v)
                if fv != fv or abs(fv) == float("inf"):
                    nan_inf_steps.append({"step": len(step_records) + 1, "key": k, "val": str(v)})
                parsed[k] = fv
            elif isinstance(v, str):
                low = v.strip().lower()
                if low in ("nan", "inf", "-inf"):
                    nan_inf_steps.append({"step": len(step_records) + 1, "key": k, "val": v})
                    parsed[k] = v
                else:
                    try:
                        fv = float(v)
                        if fv != fv or abs(fv) == float("inf"):
                            nan_inf_steps.append({"step": len(step_records) + 1, "key": k, "val": v})
                        parsed[k] = fv
                    except ValueError:
                        parsed[k] = v
            else:
                parsed[k] = v
        step_records.append(parsed)
        for k in tracked_keys:
            if isinstance(parsed.get(k), float):
                series[k].append(parsed[k])

    out: dict[str, Any] = {
        "logged_steps": len(step_records),
        "nan_inf_count": len(nan_inf_steps),
        "nan_inf_steps": nan_inf_steps[:10],
    }
    for k, vals in series.items():
        if vals:
            out[k] = {
                "first": round(vals[0], 5),
                "last": round(vals[-1], 5),
                "mean": round(sum(vals) / len(vals), 5),
                "min": round(min(vals), 5),
                "max": round(max(vals), 5),
            }
    out["first_step"] = step_records[0] if step_records else None
    out["last_step"] = step_records[-1] if step_records else None
    return out


def copy_adapter_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.is_file() and item.name != "README.md":
            shutil.copy2(item, dst / item.name)
    assert (dst / "adapter_model.safetensors").is_file()
    assert (dst / "adapter_config.json").is_file()


def upload_adapter_dir(api: HfApi, local_dir: Path, repo_sub: str, commit_msg: str) -> None:
    readme = local_dir / "README.md"
    if readme.exists():
        readme.unlink()
    for attempt in range(1, 4):
        try:
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=repo_sub,
                repo_id=ADAPTERS_REPO,
                repo_type="model",
                ignore_patterns=["README.md"],
                commit_message=commit_msg,
            )
            log(f"Uploaded folder {local_dir} -> {ADAPTERS_REPO}/{repo_sub}")
            return
        except Exception as exc:
            log(f"upload_folder attempt {attempt}/3 failed ({type(exc).__name__}: {exc})")
            time.sleep(random.uniform(3.0, 8.0) * attempt)
    log(f"Fallback file-by-file upload -> {ADAPTERS_REPO}/{repo_sub}")
    for item in sorted(local_dir.rglob("*")):
        if not item.is_file() or item.name == "README.md":
            continue
        rel = item.relative_to(local_dir).as_posix()
        api.upload_file(
            path_or_fileobj=str(item),
            path_in_repo=f"{repo_sub}/{rel}",
            repo_id=ADAPTERS_REPO,
            repo_type="model",
            commit_message=f"{commit_msg} ({rel})",
        )


def build_step_smpo_yaml(
    *,
    local_rft_dir: Path,
    local_pairs: Path,
    local_out: Path,
    max_length: int = 32768,
    max_prompt_length: int = 28672,
    max_completion_length: int = 4096,
) -> str:
    if max_prompt_length + max_completion_length > max_length:
        raise ValueError(
            f"max_prompt_length ({max_prompt_length}) + max_completion_length ({max_completion_length}) > max_length ({max_length})"
        )
    return f"""# SMPO v3.12 — Length-Agnostic Halo Native SMPO on folded rft_v3_8_tgc (FA2 padding-free, unbiased clipping)

model_name_or_path: {local_rft_dir}
attn_implementation: flash_attention_2
bf16: true
use_liger_kernel: false

dataset: {local_pairs}
test_size: 0.043

beta: 1.0
loss_type: smooth_lower_bound
use_margin_schedule: true
initial_margin: 0.02
target_margin: 0.25
chosen_sft_ratio: 0.85
lower_clip_percentile: 0.01
min_log_prob: null
padding_free: true

max_length: {max_length}
max_prompt_length: {max_prompt_length}
max_completion_length: {max_completion_length}
truncation_mode: keep_end

use_peft: true
use_rslora: true
lora_r: 32
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))'

per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 8
max_steps: 22
learning_rate: 2.0e-06
lr_scheduler_type: cosine
warmup_steps: 3
weight_decay: 0.0
adam_beta2: 0.95
max_grad_norm: 1.0
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

output_dir: {local_out}
eval_strategy: "no"
save_strategy: steps
save_steps: 11
save_total_limit: 2
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
seed: 42
"""


def main() -> None:
    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    assert PAIRS_BUCKET_PATH.is_file(), f"Missing {PAIRS_BUCKET_PATH}"

    for d in (WORK, FORK_DIR, ADAPTERS_DIR, LOCAL_OUT, BUCKET_ADAPTER_DIR, BUCKET_LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log("=== 1. Extracting fork code archive ===")
    with tarfile.open(CODE_BUCKET_TAR, "r:gz") as tf:
        tf.extractall(FORK_DIR)
    for extra in ("jinja-templates",):
        src_extra = Path("/workspace") / extra
        dst_extra = FORK_DIR / extra
        if src_extra.is_dir() and not dst_extra.exists():
            shutil.copytree(src_extra, dst_extra)
    ws_halo = Path("/workspace/halo")
    if ws_halo.is_dir() and (FORK_DIR / "halo").is_dir():
        shutil.rmtree(ws_halo)
        shutil.copytree(FORK_DIR / "halo", ws_halo)

    log("=== 2. Staging round_3_merged -> NVMe & folding v3_3/rft_v3_8_tgc (SMPO base) ===")
    copy_merged_to_local_nvme(MERGED_BUCKET_DIR, LOCAL_RFT_DIR)
    snapshot_download(
        repo_id=ADAPTERS_REPO,
        repo_type="model",
        allow_patterns=[f"{RFT_ADAPTER_SUB}/*"],
        local_dir=str(ADAPTERS_DIR),
        token=token,
    )
    fold_rep = fold_adapter_into_local_shards(LOCAL_RFT_DIR, ADAPTERS_DIR / RFT_ADAPTER_SUB, alpha=1.0)
    (BUCKET_LOGS_DIR / "train_base_fold_verification.json").write_text(
        json.dumps(fold_rep, indent=2) + "\n", encoding="utf-8"
    )

    local_pairs = WORK / "step_smpo_v3_12_pairs.jsonl"
    shutil.copy2(PAIRS_BUCKET_PATH, local_pairs)
    n_pairs = sum(1 for ln in local_pairs.read_text(encoding="utf-8").splitlines() if ln.strip())
    log(f"Staged {n_pairs} surgical preference pairs -> {local_pairs}")

    yaml_text = build_step_smpo_yaml(
        local_rft_dir=LOCAL_RFT_DIR,
        local_pairs=local_pairs,
        local_out=LOCAL_OUT,
    )
    cfg_path = WORK / "step_smpo_v3_12.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    shutil.copy2(cfg_path, BUCKET_LOGS_DIR / "step_smpo_v3_12.yaml")

    os.chdir(FORK_DIR)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(FORK_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    train_log_path = WORK / "train.log"
    t_train = time.time()
    cmd = [sys.executable, str(FORK_DIR / "scripts" / "training" / "preference" / "smpo.py"), str(cfg_path)]
    log("TRAIN CMD: " + " ".join(cmd))
    with train_log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
        rc = proc.wait()
    if rc != 0:
        shutil.copy2(train_log_path, BUCKET_LOGS_DIR / "train.log")
        raise RuntimeError(f"preference/smpo.py failed rc={rc}")
    train_sec = time.time() - t_train
    log(f"Halo SMPO v3.12 training finished in {train_sec:.1f}s")

    telemetry = parse_smpo_train_log(train_log_path)
    telemetry["run_name"] = "step_smpo_v3_12"
    telemetry["train_seconds"] = round(train_sec, 1)
    telemetry["fold_verification"] = fold_rep
    ckpts = sorted(
        (p for p in LOCAL_OUT.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    telemetry["checkpoints_found"] = [p.name for p in ckpts]
    telemetry_path = WORK / "train_telemetry.json"
    telemetry_path.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(train_log_path, BUCKET_LOGS_DIR / "train.log")
    shutil.copy2(telemetry_path, BUCKET_LOGS_DIR / "train_telemetry.json")

    for fname, fpath in (
        ("train.log", train_log_path),
        ("train_telemetry.json", telemetry_path),
        ("step_smpo_v3_12.yaml", cfg_path),
    ):
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=f"v3_2_v3_3/step_smpo_v3_12/train_logs/{fname}",
            repo_id=EVALS_REPO,
            repo_type="dataset",
            commit_message=f"Upload step_smpo_v3_12 {fname}",
        )

    assert telemetry["nan_inf_count"] == 0, f"NaN/Inf detected: {telemetry['nan_inf_steps']}"

    final_ckpt = ckpts[-1] if ckpts else LOCAL_OUT
    copy_adapter_clean(final_ckpt, BUCKET_ADAPTER_DIR)
    log(f"Saved clean lightweight LoRA adapter -> {BUCKET_ADAPTER_DIR} (from {final_ckpt.name})")
    upload_adapter_dir(
        api,
        BUCKET_ADAPTER_DIR,
        "v3_3/step_smpo_v3_12",
        f"Upload step_smpo_v3_12 1-epoch length-agnostic Halo SMPO rsLoRA ({final_ckpt.name})",
    )
    log(f"ALL DONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
