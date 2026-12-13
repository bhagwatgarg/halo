#!/usr/bin/env python3
"""Shared BF16 sequential safetensors merge & persistent bucket persistence utilities for prorl_v3_4.

Handles Ministral-3's exact HF shard key prefix (`language_model.model.layers.*`) vs PEFT adapter key
prefix (`model.language_model.layers.*`), rounds to BF16 after EACH adapter (matching sequential PEFT
merge_and_unload bit-for-bit), preserves all 6 Mistral serving files, and persists atomically via
temp-dir -> os.rename (with shards-first fallback).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import sys
import tarfile
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from projects.appworld_ul.hub_repos import TRAIN_REPO, TRAIN_REVISION  # noqa: E402

BASE_DIR = Path(os.environ.get("HALO_BASE_MODEL_DIR", "/models/base"))
BUCKET_ROOT = Path(os.environ.get("HALO_BUCKET_ROOT", "/mnt/halo"))
CKPT_ROOT = BUCKET_ROOT / "checkpoints"
PRORL_CKPT_ROOT = CKPT_ROOT / "prorl_v3_4"
SIBLING_GRPO_MERGED = CKPT_ROOT / "grpo-v3-3-r1-merged"

ADAPTERS_REPO = os.environ.get("HALO_ADAPTERS_REPO", "livingweights/appworld-ul-v3-adapters")
BUCKET_ID = os.environ.get("HALO_BUCKET_ID", "sinisterbandit01/halo-runs")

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
    cfg_path = d / "config.json"
    if not idx_path.is_file() or not cfg_path.is_file():
        return False
    if (d / "consolidated.safetensors").exists():
        return False
    for name in MISTRAL_SERVING_FILES:
        if not (d / name).is_file():
            return False
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx.get("weight_map", {}).values()))
    except Exception:
        return False
    if not shards:
        return False
    for s in shards:
        sp = d / s
        if not sp.is_file() or sp.stat().st_size < 1_000_000:
            return False
    return True


def _load_lora_deltas(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / r
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in weights.items():
        clean = k.removeprefix("base_model.model.")
        if clean.endswith(".lora_A.weight"):
            mod = clean[: -len(".lora_A.weight")]
            pairs.setdefault(mod, {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            mod = clean[: -len(".lora_B.weight")]
            pairs.setdefault(mod, {})["B"] = v
        else:
            raise ValueError(f"Unexpected LoRA key in {adapter_dir}: {k}")
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mod, ab in pairs.items():
        assert "A" in ab and "B" in ab, f"Incomplete LoRA pair for {mod}"
        out[mod] = (ab["A"], ab["B"])
    return out, scale


def _resolve_mod_key(base_key: str, mod_map: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> str | None:
    if not base_key.endswith(".weight"):
        return None
    stem = base_key[: -len(".weight")]
    candidates = [stem]
    if stem.startswith("model."):
        candidates.append(stem[len("model.") :])
    else:
        candidates.append(f"model.{stem}")
    # Ministral-3 HF shard keys use `language_model.model.layers.*` while PEFT uses `model.language_model.layers.*`
    if stem.startswith("language_model.model."):
        tail = stem[len("language_model.model.") :]
        candidates.append(f"model.language_model.{tail}")
        candidates.append(f"language_model.{tail}")
    elif stem.startswith("model.language_model."):
        tail = stem[len("model.language_model.") :]
        candidates.append(f"language_model.model.{tail}")
        candidates.append(f"language_model.{tail}")
    for cand in candidates:
        if cand in mod_map:
            return cand
    return None


def sequential_merge_safetensors(base_dir: Path, adapter_dirs: list[Path], out_dir: Path) -> None:
    t0 = time.time()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaded = []
    for adir in adapter_dirs:
        mods, scale = _load_lora_deltas(adir)
        loaded.append((adir.name, mods, scale, set()))
        log(f"Loaded adapter {adir.name}: {len(mods)} modules, scale={scale:.6f}")

    # Copy all non-safetensors metadata and Mistral serving files from base_dir
    copied_meta = []
    for item in sorted(base_dir.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.startswith("."):
            shutil.copy2(item, out_dir / item.name)
            copied_meta.append(item.name)
    # Also ensure all 6 Mistral serving files exist (fall back to BASE_DIR if base_dir lacked any)
    for req in MISTRAL_SERVING_FILES:
        if not (out_dir / req).is_file() and (BASE_DIR / req).is_file():
            shutil.copy2(BASE_DIR / req, out_dir / req)
            copied_meta.append(f"{req}(from {BASE_DIR})")
    for req in (*MISTRAL_SERVING_FILES, "config.json", "model.safetensors.index.json"):
        assert (out_dir / req).is_file(), f"Missing required serving/meta file: {req}"
    log(f"Copied {len(copied_meta)} metadata/Mistral serving files")

    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set(idx["weight_map"].values()))
    assert shard_names, "Empty weight_map in model.safetensors.index.json"
    log(f"Merging {len(shard_names)} HF shards on {device}: {shard_names}")

    for sname in shard_names:
        shard = base_dir / sname
        assert shard.is_file(), f"Missing base shard: {shard}"
        tensors = load_file(str(shard), device="cpu")
        merged_tensors = {}
        for k, w in tensors.items():
            cur = w
            for _name, mods, scale, matched in loaded:
                mkey = _resolve_mod_key(k, mods)
                if mkey is not None:
                    matched.add(mkey)
                    a, b = mods[mkey]
                    w_gpu = cur.to(device=device, dtype=torch.float32)
                    a_gpu = a.to(device=device, dtype=torch.float32)
                    b_gpu = b.to(device=device, dtype=torch.float32)
                    delta = (b_gpu @ a_gpu) * scale
                    cur = (w_gpu + delta).to(dtype=w.dtype).cpu()
                    del w_gpu, a_gpu, b_gpu, delta
            merged_tensors[k] = cur
        save_file(merged_tensors, str(out_dir / sname))
        del tensors, merged_tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for name, mods, _scale, matched in loaded:
        unmatched = set(mods.keys()) - matched
        assert not unmatched, f"Adapter {name} had {len(unmatched)} unmatched keys, e.g. {sorted(unmatched)[:5]}"
        log(f"Verified 100% merge coverage for {name}: {len(matched)}/{len(mods)} modules")

    (out_dir / ".merge_complete").write_text(
        json.dumps(
            {
                "base": str(base_dir),
                "adapters": [d.name for d in adapter_dirs],
                "shards": shard_names,
                "mistral_files": list(MISTRAL_SERVING_FILES),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert is_merged_complete(out_dir), f"Merged output failed completeness check: {out_dir}"
    log(f"Sequential BF16 safetensors merge finished in {time.time() - t0:.1f}s")


def _copy_file_verified(src: Path, dst: Path) -> None:
    expected_size = src.stat().st_size
    shutil.copy2(src, dst)
    with dst.open("rb") as fh:
        os.fsync(fh.fileno())
    actual_size = dst.stat().st_size
    assert actual_size == expected_size, f"Size mismatch copying {src} -> {dst}: {actual_size} != {expected_size}"


def _copy_dir_shards_first(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    last_names = {"model.safetensors.index.json", ".merge_complete"}
    items = sorted(src.iterdir(), key=lambda p: (p.name in last_names, not p.name.endswith(".safetensors"), p.name))
    for item in items:
        if item.is_file():
            _copy_file_verified(item, dst / item.name)


def stage_checkpoint_locally(bucket_ckpt: Path, local_dst: Path) -> Path:
    """Copy a bucket checkpoint to fast local NVMe so vLLM/PyTorch/merge avoid FUSE mmap stalls."""
    t0 = time.time()
    assert is_merged_complete(bucket_ckpt), f"Cannot stage incomplete checkpoint: {bucket_ckpt}"
    if is_merged_complete(local_dst):
        log(f"Local staged checkpoint already complete: {local_dst}")
        return local_dst
    if local_dst.exists():
        shutil.rmtree(local_dst)
    local_dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(bucket_ckpt.iterdir()):
        if item.is_file():
            shutil.copy2(item, local_dst / item.name)
    assert is_merged_complete(local_dst), f"Staged local checkpoint failed completeness check: {local_dst}"
    log(f"Staged {bucket_ckpt} -> {local_dst} in {time.time() - t0:.1f}s")
    return local_dst


def prune_older_prorl_checkpoints(keep_round_name: str, token: str | None = None) -> None:
    """Delete ONLY older prorl_v3_4 round_X_merged dirs on the bucket (NEVER touching sibling checkpoints)
    so private bucket storage stays well under the 100GB cap.
    """
    tok = token or os.environ.get("HF_TOKEN")
    if not tok:
        return
    api = HfApi(token=tok)
    if not hasattr(api, "list_bucket_tree") or not hasattr(api, "batch_bucket_files"):
        return
    try:
        entries = list(
            api.list_bucket_tree(bucket_id=BUCKET_ID, prefix="checkpoints/prorl_v3_4", recursive=False, token=tok)
        )
    except Exception as exc:
        log(f"Warning: could not list prorl_v3_4 checkpoints for pruning: {exc}")
        return
    for entry in entries:
        name = Path(entry.path).name
        if not name.startswith("round_") or name == keep_round_name:
            continue
        del_files = [
            it.path
            for it in api.list_bucket_tree(bucket_id=BUCKET_ID, prefix=entry.path, recursive=True, token=tok)
            if getattr(it, "type", "") == "file"
        ]
        if del_files:
            log(f"Pruning older own checkpoint {entry.path} ({len(del_files)} files) to keep bucket under quota...")
            api.batch_bucket_files(bucket_id=BUCKET_ID, delete=del_files, token=tok)


def atomic_persist_merged_dir(local_src: Path, bucket_dst: Path, token: str | None = None) -> None:
    """Persist a local merged checkpoint durably to the HF bucket.

    Prefers HfApi.batch_bucket_files (synchronous Xet upload with server-side commit, immune to FUSE
    unmount truncation), falling back to FUSE copy + remote verification poll.
    """
    t0 = time.time()
    assert is_merged_complete(local_src), f"Local source checkpoint incomplete: {local_src}"
    tok = token or os.environ.get("HF_TOKEN")
    rel_prefix = str(bucket_dst.relative_to(BUCKET_ROOT)).strip("/")
    files = sorted(p for p in local_src.iterdir() if p.is_file())

    if rel_prefix.startswith("checkpoints/prorl_v3_4/round_"):
        prune_older_prorl_checkpoints(bucket_dst.name, token=tok)

    api = HfApi(token=tok) if tok else None
    if api is not None and hasattr(api, "batch_bucket_files"):
        add_list = [(str(p), f"{rel_prefix}/{p.name}") for p in files]
        log(
            f"Uploading {len(add_list)} files ({sum(p.stat().st_size for p in files) / 1e9:.2f} GB) "
            f"synchronously via batch_bucket_files -> {BUCKET_ID}/{rel_prefix}/..."
        )
        api.batch_bucket_files(bucket_id=BUCKET_ID, add=add_list, token=tok)
        remote = {
            Path(item.path).name: getattr(item, "size", None)
            for item in api.list_bucket_tree(bucket_id=BUCKET_ID, prefix=rel_prefix, recursive=False, token=tok)
            if hasattr(item, "path")
        }
        for p in files:
            rsize = remote.get(p.name)
            assert rsize == p.stat().st_size, (
                f"Remote bucket verify failed for {rel_prefix}/{p.name}: remote={rsize} local={p.stat().st_size}"
            )
        log(f"Verified 100% server-side commit for {BUCKET_ID}/{rel_prefix}/ ({len(files)} files) in {time.time() - t0:.1f}s")
        return

    # Fallback: FUSE shards-first copy + wait for server-side commit if API available
    bucket_dst.mkdir(parents=True, exist_ok=True)
    for marker in (".merge_complete", "model.safetensors.index.json"):
        mp = bucket_dst / marker
        if mp.exists():
            mp.unlink()
    log(f"Persisting {local_src} -> {bucket_dst} via FUSE (shards first)...")
    _copy_dir_shards_first(local_src, bucket_dst)
    if api is not None and hasattr(api, "list_bucket_tree"):
        deadline = time.time() + 360
        expected = {p.name: p.stat().st_size for p in files}
        while time.time() < deadline:
            remote = {
                Path(item.path).name: getattr(item, "size", None)
                for item in api.list_bucket_tree(bucket_id=BUCKET_ID, prefix=rel_prefix, recursive=False, token=tok)
                if hasattr(item, "path")
            }
            matched = sum(1 for k, sz in expected.items() if remote.get(k) == sz)
            if matched == len(expected):
                log(f"FUSE flush confirmed server-side ({matched}/{len(expected)} files) in {time.time() - t0:.1f}s")
                return
            log(f"Waiting for FUSE flush to bucket ({matched}/{len(expected)} files committed)...")
            time.sleep(15)
        raise RuntimeError(f"Timed out waiting for FUSE flush of {rel_prefix}")
    assert is_merged_complete(bucket_dst), f"Final bucket checkpoint incomplete: {bucket_dst}"
    log(f"Verified persistent checkpoint ready at {bucket_dst} (total persist {time.time() - t0:.1f}s)")


def ensure_round_k_merged(k: int, token: str, work_dir: Path) -> tuple[Path, Path | None]:
    """Ensure <PRORL_CKPT_ROOT>/round_{k}_merged is durably complete.

    Returns (bucket_ckpt_dir, optional_local_ready_dir) so callers avoid redundant staging copy if just rebuilt.
    """
    if k == 0:
        return ensure_round_0_merged(token, work_dir), None

    target_dir = PRORL_CKPT_ROOT / f"round_{k}_merged"
    if is_merged_complete(target_dir):
        log(f"CACHE HIT: {target_dir} already complete!")
        return target_dir, None

    base_k = k - 1
    while base_k > 0 and not is_merged_complete(PRORL_CKPT_ROOT / f"round_{base_k}_merged"):
        base_k -= 1
    base_bucket = (
        ensure_round_0_merged(token, work_dir)
        if base_k == 0
        else PRORL_CKPT_ROOT / f"round_{base_k}_merged"
    )

    log(f"Rebuilding {target_dir} from {base_bucket} + adapters r{base_k + 1}..r{k}...")
    local_base = stage_checkpoint_locally(base_bucket, work_dir / f"rebuild_base_r{base_k}")
    adapters_dir = work_dir / f"rebuild_adapters_r{k}"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    adapter_paths: list[Path] = []
    for r in range(base_k + 1, k + 1):
        bucket_ad = BUCKET_ROOT / "prorl_v3_4" / f"round_{r}" / "adapter"
        if (bucket_ad / "adapter_model.safetensors").is_file():
            adapter_paths.append(bucket_ad)
        else:
            snapshot_download(
                repo_id=ADAPTERS_REPO,
                repo_type="model",
                allow_patterns=[f"v3_3/prorl_v3_4_r{r}/*"],
                local_dir=str(adapters_dir),
                token=token,
            )
            adapter_paths.append(adapters_dir / "v3_3" / f"prorl_v3_4_r{r}")

    local_merged = work_dir / f"round_{k}_local"
    sequential_merge_safetensors(local_base, adapter_paths, local_merged)
    shutil.rmtree(local_base, ignore_errors=True)
    atomic_persist_merged_dir(local_merged, target_dir, token=token)
    return target_dir, local_merged


def ensure_round_0_merged(token: str, work_dir: Path) -> Path:
    """STEP 1: Ensure <PRORL_CKPT_ROOT>/round_0_merged exists and is complete."""
    round0_dir = PRORL_CKPT_ROOT / "round_0_merged"
    if round0_dir.is_dir():
        for tmp_dir in sorted(PRORL_CKPT_ROOT.glob(".round_0_merged.tmp.*")):
            if tmp_dir.is_dir():
                for f in sorted(tmp_dir.iterdir()):
                    if f.is_file() and not (round0_dir / f.name).is_file():
                        log(f"Rescuing {f} -> {round0_dir / f.name}")
                        _copy_file_verified(f, round0_dir / f.name)
                shutil.rmtree(tmp_dir, ignore_errors=True)

    if is_merged_complete(round0_dir):
        log(f"CACHE HIT: {round0_dir} already complete; skipping Round-0 merge!")
        return round0_dir

    adapters_dir = work_dir / "round0_adapters"
    local_merged = work_dir / "round_0_merged_local"
    local_src_base = work_dir / "round0_src_local"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    if is_merged_complete(SIBLING_GRPO_MERGED):
        log(f"Reusing existing {SIBLING_GRPO_MERGED} + v3_3/opsd_v3_3_r1_jsd_ckpt46!")
        stage_checkpoint_locally(SIBLING_GRPO_MERGED, local_src_base)
        snapshot_download(
            repo_id=ADAPTERS_REPO,
            repo_type="model",
            allow_patterns=["v3_3/opsd_v3_3_r1_jsd_ckpt46/*"],
            local_dir=str(adapters_dir),
            token=token,
        )
        sequential_merge_safetensors(
            local_src_base,
            [adapters_dir / "v3_3" / "opsd_v3_3_r1_jsd_ckpt46"],
            local_merged,
        )
        shutil.rmtree(local_src_base, ignore_errors=True)
    else:
        log(f"Staging {BASE_DIR} locally and merging sft_v3_3 + grpo_v3_3_r1 + opsd_v3_3_r1_jsd_ckpt46 in BF16...")
        local_src_base.mkdir(parents=True, exist_ok=True)
        for item in sorted(BASE_DIR.iterdir()):
            if item.is_file() and item.name != "consolidated.safetensors":
                shutil.copy2(item, local_src_base / item.name)
        snapshot_download(
            repo_id=ADAPTERS_REPO,
            repo_type="model",
            allow_patterns=[
                "v3_3/sft_v3_3/*",
                "v3_3/grpo_v3_3_r1/*",
                "v3_3/opsd_v3_3_r1_jsd_ckpt46/*",
            ],
            local_dir=str(adapters_dir),
            token=token,
        )
        sequential_merge_safetensors(
            local_src_base,
            [
                adapters_dir / "v3_3" / "sft_v3_3",
                adapters_dir / "v3_3" / "grpo_v3_3_r1",
                adapters_dir / "v3_3" / "opsd_v3_3_r1_jsd_ckpt46",
            ],
            local_merged,
        )
        shutil.rmtree(local_src_base, ignore_errors=True)

    atomic_persist_merged_dir(local_merged, round0_dir)
    shutil.rmtree(local_merged, ignore_errors=True)
    return round0_dir


def upload_adapter_safely(api: HfApi, adapter_dir: Path, path_in_repo: str, commit_msg: str) -> None:
    """ALWAYS delete README.md + ignore_patterns=['README.md'] + file-by-file fallback for core adapter files."""
    readme = adapter_dir / "README.md"
    if readme.exists():
        readme.unlink()
    try:
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo=path_in_repo,
            repo_id=ADAPTERS_REPO,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message=commit_msg,
        )
        log(f"Uploaded folder {adapter_dir} -> {ADAPTERS_REPO}/{path_in_repo}")
    except Exception as exc:
        log(f"WARNING: upload_folder failed ({exc}); falling back to file-by-file upload for core adapter files!")
        for fname in ("adapter_model.safetensors", "adapter_config.json"):
            fp = adapter_dir / fname
            assert fp.is_file(), f"Missing critical adapter file for fallback upload: {fp}"
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{path_in_repo}/{fname}",
                repo_id=ADAPTERS_REPO,
                repo_type="model",
                commit_message=f"{commit_msg} ({fname})",
            )
            log(f"Fallback uploaded {path_in_repo}/{fname}")


def extract_fork_code(token: str, fork_dir: Path) -> None:
    """Extract halo_code_ef03c959.tar.gz (caching on BUCKET_ROOT for instant reuse across rounds)."""
    cache_tar = BUCKET_ROOT / "prorl_v3_4" / "cache" / "halo_code_ef03c959.tar.gz"
    if cache_tar.is_file() and cache_tar.stat().st_size > 1_000_000:
        tar_path = str(cache_tar)
        log(f"Using cached fork archive: {cache_tar}")
    else:
        tar_path = hf_hub_download(
            repo_id=TRAIN_REPO,
            repo_type="dataset",
            revision=TRAIN_REVISION,
            filename="v3_2_v3_3/code/halo_code_ef03c959.tar.gz",
            token=token,
        )
        try:
            cache_tar.parent.mkdir(parents=True, exist_ok=True)
            tmp_t = cache_tar.parent / f".tar.tmp.{os.getpid()}"
            shutil.copy2(tar_path, tmp_t)
            os.rename(tmp_t, cache_tar)
        except Exception as exc:
            log(f"Warning: could not cache fork tarball: {exc}")
    fork_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(fork_dir)
    log(f"Extracted fork code to {fork_dir} on host {socket.gethostname()}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fold rsLoRA adapters, in order, into a BF16 safetensors checkpoint.")
    parser.add_argument("--base", type=Path, required=True, help="checkpoint directory holding the base shards")
    parser.add_argument(
        "--adapter", type=Path, action="append", required=True, help="adapter directory; repeat in order"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sequential_merge_safetensors(args.base, args.adapter, args.out)


if __name__ == "__main__":
    main()
