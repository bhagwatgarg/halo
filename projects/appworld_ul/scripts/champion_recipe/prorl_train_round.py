#!/usr/bin/env python3
"""STEP 2B: Fixed-Loss ProRL Training + Reference Policy Reset Merge for Round k in [1, 2, 3]
on HF 1x H200 (public.ecr.aws/whitecircle/halo:hopper-1.3.0).

Volumes:
  -v hf://buckets/sinisterbandit01/halo-runs:/mnt/halo:rw
  -v hf://mistralai/Ministral-3-14B-Instruct-2512-BF16:/models/base:ro
Secrets:
  HF_TOKEN
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from merge_utils import (  # noqa: E402
    BUCKET_ROOT,
    PRORL_CKPT_ROOT,
    atomic_persist_merged_dir,
    extract_fork_code,
    is_merged_complete,
    log,
    sequential_merge_safetensors,
    stage_checkpoint_locally,
    upload_adapter_safely,
)

from projects.appworld_ul.hub_repos import EVALS_REPO  # noqa: E402

WORK = Path(os.environ.get("HALO_WORK_DIR", "/tmp/work"))
FORK_DIR = WORK / "fork"


def parse_grpo_train_log(log_path: Path) -> dict[str, Any]:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    step_records: list[dict[str, Any]] = []
    nan_inf_steps: list[dict[str, Any]] = []
    pos_kls: list[float] = []
    neg_kls: list[float] = []
    grad_norms: list[float] = []
    losses: list[float] = []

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
        if isinstance(parsed.get("loss"), float):
            losses.append(parsed["loss"])
        if isinstance(parsed.get("grad_norm"), float):
            grad_norms.append(parsed["grad_norm"])
        if isinstance(parsed.get("positive/kl_mean"), float):
            pos_kls.append(parsed["positive/kl_mean"])
        if isinstance(parsed.get("negative/kl_mean"), float):
            neg_kls.append(parsed["negative/kl_mean"])

    return {
        "logged_steps": len(step_records),
        "nan_inf_count": len(nan_inf_steps),
        "nan_inf_steps": nan_inf_steps[:10],
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "grad_norm_mean": round(sum(grad_norms) / len(grad_norms), 5) if grad_norms else None,
        "grad_norm_max": round(max(grad_norms), 5) if grad_norms else None,
        "pos_kl_mean": round(sum(pos_kls) / len(pos_kls), 6) if pos_kls else None,
        "pos_kl_max": round(max(pos_kls), 6) if pos_kls else None,
        "pos_kl_last": round(pos_kls[-1], 6) if pos_kls else None,
        "neg_kl_mean": round(sum(neg_kls) / len(neg_kls), 6) if neg_kls else None,
        "neg_kl_max": round(max(neg_kls), 6) if neg_kls else None,
        "neg_kl_last": round(neg_kls[-1], 6) if neg_kls else None,
        "pos_kl_trajectory": [round(x, 6) for x in pos_kls],
        "neg_kl_trajectory": [round(x, 6) for x in neg_kls],
        "grad_norm_trajectory": [round(x, 4) for x in grad_norms],
        "first_step": step_records[0] if step_records else None,
        "last_step": step_records[-1] if step_records else None,
    }


def build_prorl_train_yaml(
    *,
    round_num: int,
    base_ckpt: Path,
    local_base_ckpt: Path,
    local_rows: Path,
    local_out: Path,
    seed: int,
    loss_type: str = "dr_grpo",
    pg_formulation: str = "reinforce",
    learning_rate: float = 2.5e-6,
    max_completion_length: int = 32768,
) -> str:
    if loss_type not in ("dr_grpo", "dapo", "grpo"):
        raise ValueError(f"Unsupported loss_type={loss_type!r}")
    if pg_formulation not in ("reinforce", "prob_weighted"):
        raise ValueError(f"Unsupported pg_formulation={pg_formulation!r}")
    return f"""# ProRL Round {round_num} — Length-Unbiased Offline GRPO with Reference Policy Reset
# Base & Reference Policy (pi_ref): {base_ckpt}

model_name_or_path: {local_base_ckpt}
bf16: true
use_liger_kernel: false

dataset:
  - {local_rows}
test_size: null

assistant_message_template: "[/INST]"
loss_type: {loss_type}
policy_gradient_formulation: {pg_formulation}
best_completion_emphasis: 0.0
advantage_method: z_norm
kl_beta: 0.05
min_log_prob: -3.0
drop_degenerate_groups: true

max_prompt_length: 2048
max_completion_length: {max_completion_length}
use_chunked_grpo_logprobs: true

use_peft: true
use_rslora: true
lora_r: 32
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))'

per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 1.0
learning_rate: {learning_rate:.6e}
lr_scheduler_type: cosine
warmup_steps: 0.05
weight_decay: 0.0
adam_beta2: 0.95
max_grad_norm: 1.0
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

output_dir: {local_out}
eval_strategy: "no"
save_strategy: epoch
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
remove_unused_columns: false
seed: {seed}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--loss-type", choices=("dr_grpo", "dapo", "grpo"), default="dr_grpo")
    parser.add_argument("--pg-formulation", choices=("reinforce", "prob_weighted"), default="reinforce")
    parser.add_argument("--learning-rate", type=float, default=2.5e-6)
    parser.add_argument("--max-completion-length", type=int, default=32768)
    parser.add_argument("--pos-kl-max", type=float, default=0.10)
    args = parser.parse_args()
    k = args.round

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)

    base_ckpt = PRORL_CKPT_ROOT / f"round_{k - 1}_merged"
    next_ckpt = PRORL_CKPT_ROOT / f"round_{k}_merged"
    round_dir = BUCKET_ROOT / "prorl_v3_4" / f"round_{k}"
    rows_path = round_dir / "rows.jsonl"
    summary_path = round_dir / "summary.json"
    local_out = WORK / f"train_out_r{k}"
    local_merged = WORK / f"round_{k}_merged_local"

    assert is_merged_complete(base_ckpt), f"Missing/incomplete base checkpoint: {base_ckpt}"
    assert rows_path.is_file(), f"Missing rows.jsonl: {rows_path}"
    assert summary_path.is_file(), f"Missing summary.json: {summary_path}"
    rsummary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert rsummary.get("guardrails_passed") is True, f"Round {k} guardrails not passed!"

    for d in (WORK, FORK_DIR, local_out):
        d.mkdir(parents=True, exist_ok=True)

    log(f"=== ProRL v3.4 Round {k} Training (base/pi_ref={base_ckpt}, rows={rsummary['dynamic_sampling']['final_rows']}) ===")
    extract_fork_code(token, FORK_DIR)
    for extra in ("scripts", "jinja-templates"):
        src_extra = Path("/workspace") / extra
        dst_extra = FORK_DIR / extra
        if src_extra.is_dir() and not dst_extra.exists():
            shutil.copytree(src_extra, dst_extra)
    # Overlay /workspace/halo editable copy so any subprocess resolves our fork
    ws_halo = Path("/workspace/halo")
    if ws_halo.is_dir():
        shutil.rmtree(ws_halo)
    shutil.copytree(FORK_DIR / "halo", ws_halo)

    # Stage base checkpoint locally on NVMe so PyTorch loading & post-train merge avoid FUSE mmap latency
    local_base_ckpt = stage_checkpoint_locally(base_ckpt, WORK / f"round_{k - 1}_local")

    # Copy rows.jsonl locally for fast IO
    local_rows = WORK / "rows.jsonl"
    shutil.copy2(rows_path, local_rows)

    seed = 42 + k
    yaml_text = build_prorl_train_yaml(
        round_num=k,
        base_ckpt=base_ckpt,
        local_base_ckpt=local_base_ckpt,
        local_rows=local_rows,
        local_out=local_out,
        seed=seed,
        loss_type=args.loss_type,
        pg_formulation=args.pg_formulation,
        learning_rate=args.learning_rate,
        max_completion_length=args.max_completion_length,
    )
    cfg_path = WORK / f"prorl_v3_4_r{k}.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    shutil.copy2(cfg_path, round_dir / f"prorl_v3_4_r{k}.yaml")

    os.chdir(FORK_DIR)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(FORK_DIR)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    # Verify Halo imports from fork
    expected_prefix = str(FORK_DIR / "halo") + "/"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import halo; print('HALO_ORIGIN:', halo.__file__); "
            f"assert halo.__file__.startswith({expected_prefix!r}), halo.__file__",
        ],
        env=env,
        check=True,
    )

    train_log_path = WORK / "train.log"
    t_train = time.time()
    cmd = [sys.executable, str(FORK_DIR / "scripts" / "training" / "grpo" / "offline.py"), str(cfg_path)]
    log("TRAIN CMD: " + " ".join(cmd))
    with train_log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
        rc = proc.wait()
    if rc != 0:
        shutil.copy2(train_log_path, round_dir / "train.log")
        raise RuntimeError(f"Offline GRPO training failed with rc={rc}")
    train_sec = time.time() - t_train
    log(f"Round {k} training finished in {train_sec:.1f}s")

    telemetry = parse_grpo_train_log(train_log_path)
    telemetry["round"] = k
    telemetry["seed"] = seed
    telemetry["base_checkpoint"] = str(base_ckpt)
    telemetry["train_seconds"] = round(train_sec, 1)
    telemetry_path = WORK / "train_telemetry.json"
    telemetry_path.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")

    # Persist logs & telemetry to bucket and HF evals repo BEFORE assertions
    shutil.copy2(train_log_path, round_dir / "train.log")
    shutil.copy2(telemetry_path, round_dir / "train_telemetry.json")
    for fname, fpath in (("train.log", train_log_path), ("train_telemetry.json", telemetry_path)):
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=f"v3_2_v3_3/prorl_v3_4/round_{k}/{fname}",
            repo_id=EVALS_REPO,
            repo_type="dataset",
            commit_message=f"Upload prorl_v3_4 round_{k} {fname}",
        )

    log(
        f"Round {k} Telemetry: steps={telemetry['logged_steps']} nan_inf={telemetry['nan_inf_count']} "
        f"grad_norm_mean={telemetry['grad_norm_mean']} max={telemetry['grad_norm_max']} "
        f"pos_kl_max={telemetry['pos_kl_max']} pos_kl_last={telemetry['pos_kl_last']} "
        f"neg_kl_last={telemetry['neg_kl_last']}"
    )

    assert telemetry["nan_inf_count"] == 0, f"ABORT: NaN/Inf detected: {telemetry['nan_inf_steps']}"
    assert telemetry["logged_steps"] > 0, "ABORT: 0 logged training steps!"
    assert telemetry["pos_kl_max"] is not None and telemetry["pos_kl_max"] <= args.pos_kl_max, (
        f"ABORT: pos_kl exceeded {args.pos_kl_max}! max={telemetry['pos_kl_max']} last={telemetry['pos_kl_last']}"
    )

    # Locate saved final adapter (either checkpoint-N or local_out root)
    ckpts = sorted(
        (p for p in local_out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    adapter_src = None
    if ckpts and (ckpts[-1] / "adapter_model.safetensors").is_file():
        adapter_src = ckpts[-1]
    elif (local_out / "adapter_model.safetensors").is_file():
        adapter_src = local_out
    assert adapter_src is not None, f"Could not find adapter_model.safetensors in {local_out} (ckpts={ckpts})"
    log(f"Found final Round {k} adapter at {adapter_src}")

    # Strip README.md before persisting or uploading
    readme = adapter_src / "README.md"
    if readme.exists():
        readme.unlink()

    # Persist adapter to <BUCKET_ROOT>/prorl_v3_4/round_{k}/adapter/
    bucket_adapter = round_dir / "adapter"
    if bucket_adapter.exists():
        shutil.rmtree(bucket_adapter)
    shutil.copytree(adapter_src, bucket_adapter, ignore=shutil.ignore_patterns("README.md"))
    log(f"Persisted Round {k} adapter to {bucket_adapter}")

    # Upload adapter to ADAPTERS_REPO under v3_3/prorl_v3_4_r{k}/
    upload_adapter_safely(
        api,
        adapter_src,
        f"v3_3/prorl_v3_4_r{k}",
        f"Upload prorl_v3_4 round_{k} adapter ({adapter_src.name})",
    )

    # Immediately merge adapter into local_base_ckpt -> round_{k}_merged (ProRL Reference Policy Reset!)
    log(f"=== Merging Round {k} adapter into {local_base_ckpt} -> {next_ckpt} (ProRL pi_ref reset) ===")
    sequential_merge_safetensors(local_base_ckpt, [adapter_src], local_merged)
    atomic_persist_merged_dir(local_merged, next_ckpt, token=token)
    shutil.rmtree(local_merged, ignore_errors=True)

    log(f"ROUND {k} TRAIN + UPLOAD + RESET MERGE COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
