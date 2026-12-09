#!/usr/bin/env python
"""Ephemeral Modal CPU driver for AppWorld-UL evals and GRPO rollout sorting ($0 GPU).

Runs AppWorld Python workers on a dedicated 16-vCPU / 32 GiB Modal CPU container hitting an
external vLLM endpoint, keeping SQLite experiment writes on local container SSD and persisting
results to the shared ``halo-runs`` volume.

Usage (load Modal auth first via ``source projects/appworld_ul/scripts/modal_env.sh``):
  # Smoke-verify image, AppWorld pins, baked data, 32 GiB cgroup RAM, and worker cap ($0 GPU)
  "${MODAL_CMD[@]}" run projects/appworld_ul/scripts/modal_cpu_eval.py --mode smoke

  # Run dev_ul_45 evaluation (auto-uploads local /tmp/dev_ul_45.jsonl or reads /mnt/halo/...)
  "${MODAL_CMD[@]}" run projects/appworld_ul/scripts/modal_cpu_eval.py --mode eval \
      --base-url <MODAL_VLLM_ENDPOINT_URL>/v1 --model base --run-name dev_base_s42

  # Run GRPO rollout sorting on compiled tasks
  "${MODAL_CMD[@]}" run projects/appworld_ul/scripts/modal_cpu_eval.py --mode grpo-sort \
      --base-url <MODAL_VLLM_ENDPOINT_URL>/v1 --model ep2 --num-rollouts 4 --run-name grpo_ep2
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - host unit-test venv without modal installed
    modal = None  # type: ignore[assignment]

APP_NAME = os.environ.get("APPWORLD_CPU_APP_NAME", "").strip() or "halo-appworld-ul-cpu-driver"
VOLUME_NAME = "halo-runs"
VOLUME_MOUNT = "/mnt/halo"
WORKSPACE_ROOT = "/workspace"
BAKED_APPWORLD_DATA_ROOT = "/opt/appworld_data"
LOCAL_APPWORLD_WORK_ROOT = "/tmp/appworld_work"

CONTAINER_CPU = 16
CONTAINER_MEMORY_MB = 32768
# Pass (request, limit) so Modal enforces a hard 32 GiB cgroup cap instead of bursting to host RAM.
CONTAINER_MEMORY_SPEC: tuple[int, int] = (CONTAINER_MEMORY_MB, CONTAINER_MEMORY_MB)
CONTAINER_TIMEOUT_S = 5400
CONTAINER_RAM_BUDGET_FRACTION = "0.55"

DEFAULT_DEV_UL_JSONL = "/tmp/dev_ul_45.jsonl"
DEFAULT_GRPO_TASKS_PATH = f"{VOLUME_MOUNT}/datasets/appworld_ul/grpo_tasks/tasks.jsonl"
DEFAULT_SECRETS_DIR = Path.home() / ".config" / "secrets" / "halo"
DEFAULT_EVAL_WORKERS = 16
DEFAULT_GRPO_SORT_WORKERS = 24
DEFAULT_COMMIT_INTERVAL_S = 30.0
DEFAULT_COMMIT_EVERY_TASKS = 4

# Dev/training-only packages in requirements-appworld.txt that the CPU eval/sort driver does not need.
_IMAGE_SKIP_PACKAGES: frozenset[str] = frozenset(
    {"pytest", "pytest-xdist", "ruff", "datasets", "transformers", "tokenizers", "jinja2"}
)
# Match Halo's uv.lock; newer fastapi<0.165 drops **extra on Path(embed=True) used by appworld/apps/__init__.py.
_IMAGE_PIN_OVERRIDES: dict[str, str] = {"fastapi": "fastapi==0.136.3"}
LOCAL_DIR_IGNORE: tuple[str, ...] = (
    ".venv",
    ".appworld_data",
    ".cache",
    "__pycache__",
    "*.pyc",
    ".git",
)
CONTAINER_ENV: dict[str, str] = {
    "PYTHONPATH": WORKSPACE_ROOT,
    "APPWORLD_RAM_BUDGET_FRACTION": CONTAINER_RAM_BUDGET_FRACTION,
    "APPWORLD_ROOT": LOCAL_APPWORLD_WORK_ROOT,
    "APPWORLD_DATA_ROOT": LOCAL_APPWORLD_WORK_ROOT,
    "HF_HOME": f"{VOLUME_MOUNT}/hf",
}

if modal is not None and not modal.is_local():  # pragma: no cover - remote Modal container
    _REPO_ROOT = Path(WORKSPACE_ROOT)
else:
    _REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def prepare_local_appworld_work_dir(
    *,
    baked_root: Path | str = BAKED_APPWORLD_DATA_ROOT,
    work_root: Path | str = LOCAL_APPWORLD_WORK_ROOT,
) -> Path:
    """Create a local-SSD AppWorld work root with ``data`` symlinked to baked read-only data."""
    baked_data = Path(baked_root) / "data"
    if not baked_data.is_dir():
        raise FileNotFoundError(f"Baked AppWorld data directory not found: {baked_data}")
    work = Path(work_root)
    work.mkdir(parents=True, exist_ok=True)
    data_link = work / "data"
    if data_link.is_symlink():
        if data_link.resolve() != baked_data.resolve():
            data_link.unlink()
            data_link.symlink_to(baked_data)
    elif data_link.exists():
        raise FileExistsError(f"Expected symlink or absent path at {data_link}")
    else:
        data_link.symlink_to(baked_data)
    (work / "experiments").mkdir(exist_ok=True)
    return work


def volume_relative_path(remote_path: str) -> str:
    """Convert an absolute ``/mnt/halo/...`` path to a Modal Volume-relative ``/...`` path."""
    prefix = f"{VOLUME_MOUNT.rstrip('/')}/"
    if not remote_path.startswith(prefix):
        raise ValueError(f"Expected path under {prefix}, got {remote_path!r}")
    return "/" + remote_path[len(prefix) :]


def resolve_input_jsonl_target(
    path_str: str,
    *,
    volume_staging_dir: str,
) -> tuple[str, Path | None]:
    """Return ``(remote_path_or_uri, local_file_to_upload)`` for an eval overlay or GRPO task file."""
    cleaned = path_str.strip()
    if cleaned.startswith(f"{VOLUME_MOUNT}/") or cleaned.startswith("hf://"):
        return cleaned, None
    local_path = Path(cleaned).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(f"Local input JSONL not found: {local_path}")
    staging = volume_staging_dir.strip("/")
    return f"{VOLUME_MOUNT}/{staging}/{local_path.name}", local_path


def collect_provider_secrets(
    primary_provider: str | None,
    *,
    extra_providers: Sequence[str] = ("openrouter",),
    secrets_dir: Path | str | None = None,
    config_path: Path | str | None = None,
) -> dict[str, str]:
    """Resolve only the API key env vars needed for the selected providers without logging them."""
    from projects.appworld_ul.compiler.providers import load_provider_registry  # noqa: PLC0415
    from projects.appworld_ul.compiler.secrets import resolve_secret  # noqa: PLC0415

    registry = load_provider_registry(config_path)
    queue: list[tuple[str, bool]] = []
    if primary_provider and primary_provider.strip():
        queue.append((primary_provider.strip(), True))
    for name in extra_providers:
        if name and name.strip():
            queue.append((name.strip(), False))

    seen: set[str] = set()
    resolved: dict[str, str] = {}
    while queue:
        name, is_required = queue.pop(0)
        if name in seen or name not in registry.providers:
            continue
        seen.add(name)
        pcfg = registry.providers[name]
        fallback = str(pcfg.get("fallback_provider") or "").strip()
        if fallback:
            queue.append((fallback, False))
        if bool(pcfg.get("keyless", False)):
            continue
        env_var = str(pcfg.get("api_key_env") or "").strip()
        secret_file = str(pcfg.get("secret_file") or "").strip()
        if not env_var:
            continue
        value = resolve_secret(
            env_var=env_var,
            secret_file=secret_file,
            secrets_dir=secrets_dir,
            required=is_required,
        )
        if value:
            resolved[env_var] = value
    return resolved


def build_eval_command(
    *,
    base_url: str,
    model: str,
    overlay_jsonl: str,
    remote_output_dir: str,
    workers: int = DEFAULT_EVAL_WORKERS,
    policy_max_tokens: int = 4096,
    policy_temperature: float = 0.6,
    policy_top_p: float = 0.95,
    policy_keep_think_history: bool = True,
    policy_thinking_budget: int = 0,
    max_turns: int = 30,
    seed: int = 42,
    user_sim_provider: str = "nebius",
    budget_cap_usd: float = 5.0,
    limit: int | None = None,
    resume: bool = True,
    data_root: str = LOCAL_APPWORLD_WORK_ROOT,
    repo_root: Path | str = WORKSPACE_ROOT,
) -> list[str]:
    """Build the ``run_eval.py`` subprocess command for the CPU container."""
    cmd = [
        sys.executable,
        str(Path(repo_root) / "projects/appworld_ul/scripts/run_eval.py"),
        "--overlay-jsonl",
        overlay_jsonl,
        "--policy-provider",
        "local_vllm",
        "--policy-base-url",
        base_url,
        "--policy-model",
        model,
        "--policy-temperature",
        str(policy_temperature),
        "--policy-top-p",
        str(policy_top_p),
        "--policy-max-tokens",
        str(int(policy_max_tokens)),
        "--seed",
        str(int(seed)),
        "--max-workers",
        str(int(workers)),
        "--max-turns",
        str(int(max_turns)),
        "--max-consecutive-truncated-no-code",
        "3",
        "--episode-timeout-s",
        "600",
        "--user-sim-provider",
        user_sim_provider,
        "--budget-cap-usd",
        str(budget_cap_usd),
        "--data-root",
        data_root,
        "--output-dir",
        remote_output_dir,
    ]
    if policy_keep_think_history:
        cmd.append("--policy-keep-think-history")
    if policy_thinking_budget > 0:
        cmd.extend(["--policy-thinking-budget", str(int(policy_thinking_budget))])
    if limit is not None:
        cmd.extend(["--limit", str(int(limit))])
    if resume:
        cmd.append("--resume")
    return cmd


def default_grpo_sort_workers(suite: str) -> int:
    """Default CPU worker count for ``grpo-sort`` matching the suite's per-worker RSS."""
    if suite == "compiled":
        return DEFAULT_GRPO_SORT_WORKERS
    if suite == "appworld_ul":
        return DEFAULT_EVAL_WORKERS
    raise ValueError(f"Unsupported --suite {suite!r}; expected 'compiled' or 'appworld_ul'")


def build_grpo_sort_command(
    *,
    base_url: str,
    model: str,
    tasks_path: str,
    remote_output_dir: str,
    workers: int = DEFAULT_GRPO_SORT_WORKERS,
    policy_max_tokens: int = 4096,
    policy_keep_think_history: bool = True,
    num_rollouts: int = 4,
    user_sim_provider: str = "nebius",
    budget_cap_usd: float = 5.0,
    suite: str = "compiled",
    resume: bool = True,
    data_root: str = LOCAL_APPWORLD_WORK_ROOT,
    repo_root: Path | str = WORKSPACE_ROOT,
) -> list[str]:
    """Build the ``sort_grpo_tasks.py`` subprocess command for the CPU container."""
    default_grpo_sort_workers(suite)
    out_dir = remote_output_dir.rstrip("/")
    cmd = [
        sys.executable,
        str(Path(repo_root) / "projects/appworld_ul/scripts/sort_grpo_tasks.py"),
        "--suite",
        suite,
        "--tasks",
        tasks_path,
        "--output",
        f"{out_dir}/kept_tasks.jsonl",
        "--eval-root",
        out_dir,
        "--policy-base-url",
        base_url,
        "--policy-model",
        model,
        "--user-sim-provider",
        user_sim_provider,
        "--attempts",
        str(int(num_rollouts)),
        "--max-workers",
        str(int(workers)),
        "--policy-max-tokens",
        str(int(policy_max_tokens)),
        "--policy-keep-think-history" if policy_keep_think_history else "--no-policy-keep-think-history",
        "--budget-cap-usd",
        str(budget_cap_usd),
        "--data-root",
        data_root,
    ]
    if not resume:
        cmd.append("--no-resume")
    return cmd


def load_appworld_image_spec(project_dir: Path | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive pinned pip packages and LFS/data hydration commands from requirements-appworld.txt and setup_appworld.sh."""
    root = project_dir if project_dir is not None else (_REPO_ROOT / "projects" / "appworld_ul")
    req_lines = (root / "requirements-appworld.txt").read_text(encoding="utf-8").splitlines()
    packages: list[str] = []
    for raw in req_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg_name = re.split(r"[<>=!~@\s]", line, maxsplit=1)[0].strip().lower()
        if pkg_name not in _IMAGE_SKIP_PACKAGES:
            packages.append(_IMAGE_PIN_OVERRIDES.get(pkg_name, line))
    if "huggingface_hub" not in packages:
        packages.append("huggingface_hub")

    setup_text = (root / "setup_appworld.sh").read_text(encoding="utf-8")

    def _extract(pattern: str, label: str) -> str:
        match = re.search(pattern, setup_text, flags=re.MULTILINE)
        if not match:
            raise ValueError(f"Could not extract {label} from {root / 'setup_appworld.sh'}")
        return match.group(1)

    commit = _extract(r'^APPWORLD_COMMIT="([0-9a-f]{40})"$', "APPWORLD_COMMIT")
    apps_sha = _extract(r'^APPS_BUNDLE_SHA256="([0-9a-f]{64})"$', "APPS_BUNDLE_SHA256")
    tests_sha = _extract(r'^TESTS_BUNDLE_SHA256="([0-9a-f]{64})"$', "TESTS_BUNDLE_SHA256")
    raw_url = _extract(r'url\s*=\s*f"([^"]+)/\{name\}"', "bundle base URL")
    bundle_base_url = raw_url.replace("${APPWORLD_COMMIT}", commit)

    hydrate_commands = (
        (
            "python -c '"
            "import hashlib, os, urllib.request, appworld; "
            's = os.path.join(os.path.dirname(str(appworld.__file__)), ".source"); '
            f'bundles = (("apps.bundle", "{apps_sha}"), ("tests.bundle", "{tests_sha}")); '
            f'base = "{bundle_base_url}"; '
            '[open(os.path.join(s, n), "wb").write(d) '
            "for n, sha in bundles "
            'for d in (urllib.request.urlopen(f"{base}/{n}", timeout=120).read(),) '
            'if hashlib.sha256(d).hexdigest() == sha or (_ for _ in ()).throw(RuntimeError(f"sha256 mismatch: {n}"))]'
            "'"
        ),
        "appworld install",
        f"mkdir -p {BAKED_APPWORLD_DATA_ROOT} && APPWORLD_ROOT={BAKED_APPWORLD_DATA_ROOT} "
        f"appworld download data --root {BAKED_APPWORLD_DATA_ROOT}",
    )
    return tuple(packages), hydrate_commands


def _checkpoint_progress(watch_dir: Path) -> tuple[int, int]:
    """Return ``(completed_lines, total_bytes)`` across all ``episodes.jsonl`` files under ``watch_dir``."""
    if not watch_dir.is_dir():
        return 0, 0
    lines = 0
    total_bytes = 0
    for ep_path in watch_dir.rglob("episodes.jsonl"):
        if not ep_path.is_file():
            continue
        raw = ep_path.read_bytes()
        total_bytes += len(raw)
        lines += raw.count(b"\n")
    return lines, total_bytes


def _run_and_commit(
    cmd: Sequence[str],
    *,
    commit_fn: Any,
    cwd: str | Path = WORKSPACE_ROOT,
    watch_dir: Path | str | None = None,
    commit_interval_s: float = DEFAULT_COMMIT_INTERVAL_S,
    commit_every_tasks: int = DEFAULT_COMMIT_EVERY_TASKS,
    poll_interval_s: float = 1.0,
) -> None:
    """Run ``cmd``, committing volume checkpoints periodically without blocking workers, and always commit in ``finally``."""
    commit_lock = threading.Lock()
    stop_event = threading.Event()
    watcher: threading.Thread | None = None

    def _locked_commit() -> None:
        with commit_lock:
            commit_fn()

    if watch_dir is not None:
        watch_path = Path(watch_dir)
        last_lines, last_bytes = _checkpoint_progress(watch_path)
        last_commit_t = time.monotonic()

        def _watch_loop() -> None:
            nonlocal last_lines, last_bytes, last_commit_t
            while not stop_event.wait(poll_interval_s):
                cur_lines, cur_bytes = _checkpoint_progress(watch_path)
                if cur_lines < last_lines:
                    last_lines = cur_lines
                new_tasks = cur_lines - last_lines
                changed = cur_lines != last_lines or cur_bytes != last_bytes
                if new_tasks >= commit_every_tasks or (
                    changed and time.monotonic() - last_commit_t >= commit_interval_s
                ):
                    try:
                        _locked_commit()
                    except Exception as exc:
                        sys.stderr.write(f"[modal_cpu_eval] periodic volume commit failed: {exc}\n")
                        sys.stderr.flush()
                    else:
                        last_lines, last_bytes = cur_lines, cur_bytes
                        last_commit_t = time.monotonic()

        watcher = threading.Thread(target=_watch_loop, name="volume-checkpoint-committer", daemon=True)
        watcher.start()

    try:
        subprocess.run(cmd, cwd=cwd, check=True)
    finally:
        stop_event.set()
        if watcher is not None:
            watcher.join(timeout=max(5.0, poll_interval_s * 2))
        _locked_commit()


if modal is not None:  # pragma: no cover - requires Modal runtime
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    _pip_packages, _hydrate_commands = load_appworld_image_spec()

    cpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(*_pip_packages)
        .run_commands(*_hydrate_commands)
        .env(CONTAINER_ENV)
        # Keep local code copy last so edits do not invalidate the cached AppWorld layer.
        .add_local_dir(
            str(_REPO_ROOT / "projects" / "appworld_ul"),
            remote_path=f"{WORKSPACE_ROOT}/projects/appworld_ul",
            ignore=list(LOCAL_DIR_IGNORE),
        )
    )

    @app.function(
        image=cpu_image,
        cpu=CONTAINER_CPU,
        memory=CONTAINER_MEMORY_SPEC,
        timeout=CONTAINER_TIMEOUT_S,
        volumes={VOLUME_MOUNT: volume},
    )
    def run_smoke() -> dict[str, Any]:
        """Verify AppWorld import, pins, baked data symlink, 32 GiB cgroup RAM, and worker caps ($0 GPU)."""
        import appworld  # noqa: PLC0415

        from projects.appworld_ul.appworld_ul.runtime import verify_appworld_pins  # noqa: PLC0415
        from projects.appworld_ul.scripts._cli_common import (  # noqa: PLC0415
            APPWORLD_WORKER_RSS_MB,
            COMPILED_WORKER_RSS_MB,
            cap_worker_concurrency,
            cgroup_memory_limit_bytes,
            host_total_ram_bytes,
            ram_budget_fraction,
        )

        work_dir = prepare_local_appworld_work_dir()
        pins = verify_appworld_pins()
        appworld.update_root(str(work_dir))
        smoke_task_id = appworld.load_task_ids("dev")[0]
        world = appworld.AppWorld(task_id=smoke_task_id, experiment_name="modal_cpu_smoke")
        try:
            smoke_app_count = len(world.apis.api_docs.show_app_descriptions())
        finally:
            world.close()
        cgroup_bytes = cgroup_memory_limit_bytes()
        eff_ram_bytes = host_total_ram_bytes()
        frac = ram_budget_fraction()
        cap_aw_16 = cap_worker_concurrency(16, worker_rss_mb=APPWORLD_WORKER_RSS_MB, label="appworld")
        cap_comp_24 = cap_worker_concurrency(24, worker_rss_mb=COMPILED_WORKER_RSS_MB, label="compiled")
        cap_aw_100 = cap_worker_concurrency(100, worker_rss_mb=APPWORLD_WORKER_RSS_MB, label="appworld")

        expected_ram = CONTAINER_MEMORY_MB * 1024 * 1024
        if cgroup_bytes != expected_ram or eff_ram_bytes != expected_ram:
            raise RuntimeError(
                f"Expected 32 GiB cgroup RAM ({expected_ram}), got cgroup={cgroup_bytes} eff={eff_ram_bytes}"
            )
        if cap_aw_16 != 16 or cap_comp_24 != 24 or cap_aw_100 >= 100:
            raise RuntimeError(f"Unexpected worker caps: aw16={cap_aw_16}, comp24={cap_comp_24}, aw100={cap_aw_100}")

        return {
            "status": "ok",
            "appworld_file": str(appworld.__file__),
            "pins": pins,
            "baked_data_present": (Path(BAKED_APPWORLD_DATA_ROOT) / "data").is_dir(),
            "work_data_symlink": str((work_dir / "data").resolve()),
            "cgroup_ram_gib": round(cgroup_bytes / (1024**3), 2),
            "ram_budget_fraction": frac,
            "cap_appworld_16": cap_aw_16,
            "cap_compiled_24": cap_comp_24,
            "cap_appworld_100": cap_aw_100,
            "smoke_task_id": smoke_task_id,
            "smoke_app_count": smoke_app_count,
        }

    @app.function(
        image=cpu_image,
        cpu=CONTAINER_CPU,
        memory=CONTAINER_MEMORY_SPEC,
        timeout=CONTAINER_TIMEOUT_S,
        volumes={VOLUME_MOUNT: volume},
    )
    def run_remote_eval(
        *,
        base_url: str,
        model: str,
        overlay_jsonl: str,
        remote_output_dir: str,
        workers: int = DEFAULT_EVAL_WORKERS,
        policy_max_tokens: int = 4096,
        policy_temperature: float = 0.6,
        policy_top_p: float = 0.95,
        policy_keep_think_history: bool = True,
        policy_thinking_budget: int = 0,
        max_turns: int = 30,
        seed: int = 42,
        user_sim_provider: str = "nebius",
        budget_cap_usd: float = 5.0,
        limit: int | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run ``run_eval.py`` on the CPU container with local-SSD AppWorld workers and commit results to volume."""
        volume.reload()
        work_root = prepare_local_appworld_work_dir()
        out_dir = Path(remote_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_eval_command(
            base_url=base_url,
            model=model,
            overlay_jsonl=overlay_jsonl,
            remote_output_dir=str(out_dir),
            workers=workers,
            policy_max_tokens=policy_max_tokens,
            policy_temperature=policy_temperature,
            policy_top_p=policy_top_p,
            policy_keep_think_history=policy_keep_think_history,
            policy_thinking_budget=policy_thinking_budget,
            max_turns=max_turns,
            seed=seed,
            user_sim_provider=user_sim_provider,
            budget_cap_usd=budget_cap_usd,
            limit=limit,
            resume=resume,
            data_root=str(work_root),
        )
        _run_and_commit(cmd, commit_fn=volume.commit, watch_dir=out_dir)

        report_path = out_dir / "eval_report.json"
        metrics = json.loads(report_path.read_text(encoding="utf-8")).get("metrics") if report_path.is_file() else None
        files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
        return {"remote_output_dir": str(out_dir), "files": files, "metrics": metrics}

    @app.function(
        image=cpu_image,
        cpu=CONTAINER_CPU,
        memory=CONTAINER_MEMORY_SPEC,
        timeout=CONTAINER_TIMEOUT_S,
        volumes={VOLUME_MOUNT: volume},
    )
    def run_remote_grpo_sort(
        *,
        base_url: str,
        model: str,
        tasks_path: str,
        remote_output_dir: str,
        workers: int = DEFAULT_GRPO_SORT_WORKERS,
        policy_max_tokens: int = 4096,
        policy_keep_think_history: bool = True,
        num_rollouts: int = 4,
        user_sim_provider: str = "nebius",
        budget_cap_usd: float = 5.0,
        suite: str = "compiled",
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run ``sort_grpo_tasks.py`` on the CPU container and commit kept tasks + rollouts to volume."""
        volume.reload()
        work_root = prepare_local_appworld_work_dir()
        out_dir = Path(remote_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_grpo_sort_command(
            base_url=base_url,
            model=model,
            tasks_path=tasks_path,
            remote_output_dir=str(out_dir),
            workers=workers,
            policy_max_tokens=policy_max_tokens,
            policy_keep_think_history=policy_keep_think_history,
            num_rollouts=num_rollouts,
            user_sim_provider=user_sim_provider,
            budget_cap_usd=budget_cap_usd,
            suite=suite,
            resume=resume,
            data_root=str(work_root),
        )
        _run_and_commit(cmd, commit_fn=volume.commit, watch_dir=out_dir)

        summary_path = out_dir / "kept_tasks.summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
        files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
        return {"remote_output_dir": str(out_dir), "files": files, "summary": summary}

    def _stage_file_to_volume(local_path: Path, remote_path: str) -> None:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(str(local_path), volume_relative_path(remote_path))

    def _download_volume_files(remote_dir: str, filenames: Sequence[str], local_dir: Path) -> list[str]:
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[str] = []
        for name in filenames:
            dest = local_dir / name
            rel = volume_relative_path(f"{remote_dir.rstrip('/')}/{name}")
            with dest.open("wb") as fh:
                volume.read_file_into_fileobj(rel, fh)
            downloaded.append(str(dest))
        return downloaded

    @app.local_entrypoint()
    def main(
        mode: str = "smoke",
        base_url: str = "",
        model: str = "",
        dev_ul_jsonl: str = DEFAULT_DEV_UL_JSONL,
        tasks: str = DEFAULT_GRPO_TASKS_PATH,
        overlay_jsonl: str = "",
        suite: str = "compiled",
        workers: int = 0,
        policy_max_tokens: int = 4096,
        policy_temperature: float = 0.6,
        policy_top_p: float = 0.95,
        policy_keep_think_history: bool = True,
        policy_thinking_budget: int = 0,
        max_turns: int = 30,
        seed: int = 42,
        limit: int | None = None,
        resume: bool = True,
        num_rollouts: int = 4,
        user_sim_provider: str = "nebius",
        budget_cap_usd: float = 5.0,
        secrets_dir: str = "",
        run_name: str = "",
        output_dir: str = "",
    ) -> None:
        """Dispatch ``smoke``, ``eval``, or ``grpo-sort`` on an ephemeral 16-vCPU / 32 GiB Modal CPU container."""
        if mode == "smoke":
            sys.stdout.write(json.dumps(run_smoke.remote(), indent=2) + "\n")
            return

        if mode not in ("eval", "grpo-sort"):
            raise ValueError(f"Unsupported --mode {mode!r}; expected 'smoke', 'eval', or 'grpo-sort'")
        if not base_url.strip() or not model.strip():
            raise ValueError(f"--base-url and --model are required for --mode {mode}")

        resolved_secrets_dir: Path | str | None = secrets_dir.strip() or (
            DEFAULT_SECRETS_DIR if DEFAULT_SECRETS_DIR.is_dir() else None
        )
        secret_env = collect_provider_secrets(user_sim_provider, secrets_dir=resolved_secrets_dir)
        ephemeral_secrets = [modal.Secret.from_dict(secret_env)] if secret_env else []

        tag = run_name.strip() or f"{mode}_{model}_{time.strftime('%Y%m%d_%H%M%S')}"
        local_out = (
            Path(output_dir).expanduser().resolve() if output_dir.strip() else Path("/tmp/modal_cpu_eval") / tag
        )

        if mode == "eval":
            remote_out = f"{VOLUME_MOUNT}/evals/{tag}"
            remote_overlay, local_overlay = resolve_input_jsonl_target(
                dev_ul_jsonl,
                volume_staging_dir=f"/evals/{tag}/inputs",
            )
            if local_overlay is not None:
                _stage_file_to_volume(local_overlay, remote_overlay)
            result = run_remote_eval.with_options(secrets=ephemeral_secrets).remote(
                base_url=base_url.strip(),
                model=model.strip(),
                overlay_jsonl=remote_overlay,
                remote_output_dir=remote_out,
                workers=workers if workers > 0 else DEFAULT_EVAL_WORKERS,
                policy_max_tokens=policy_max_tokens,
                policy_temperature=policy_temperature,
                policy_top_p=policy_top_p,
                policy_keep_think_history=policy_keep_think_history,
                policy_thinking_budget=policy_thinking_budget,
                max_turns=max_turns,
                seed=seed,
                user_sim_provider=user_sim_provider,
                budget_cap_usd=budget_cap_usd,
                limit=limit,
                resume=resume,
            )
            wanted = [f for f in ("eval_report.json", "episodes.jsonl") if f in result["files"]]
            result["downloaded_files"] = _download_volume_files(remote_out, wanted, local_out)
            sys.stdout.write(json.dumps(result, indent=2) + "\n")
            return

        remote_out = f"{VOLUME_MOUNT}/grpo_sort/{tag}"
        eff_workers = workers if workers > 0 else default_grpo_sort_workers(suite)
        remote_tasks, local_tasks = resolve_input_jsonl_target(
            overlay_jsonl.strip() or tasks,
            volume_staging_dir=f"/grpo_sort/{tag}/inputs",
        )
        if local_tasks is not None:
            _stage_file_to_volume(local_tasks, remote_tasks)
        result = run_remote_grpo_sort.with_options(secrets=ephemeral_secrets).remote(
            base_url=base_url.strip(),
            model=model.strip(),
            tasks_path=remote_tasks,
            remote_output_dir=remote_out,
            workers=eff_workers,
            policy_max_tokens=policy_max_tokens,
            policy_keep_think_history=policy_keep_think_history,
            num_rollouts=num_rollouts,
            user_sim_provider=user_sim_provider,
            budget_cap_usd=budget_cap_usd,
            suite=suite,
            resume=resume,
        )
        wanted = [
            f
            for f in ("kept_tasks.summary.json", "kept_tasks.jsonl", "kept_tasks.rollouts.jsonl")
            if f in result["files"]
        ]
        result["downloaded_files"] = _download_volume_files(remote_out, wanted, local_out)
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
