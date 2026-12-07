#!/usr/bin/env python
"""One command per dataset: SFT data (generate, teacher rollout, Halo SFT export) or GRPO tasks (generate, export).

``sft --from-tasks RUN`` reruns the teacher on an earlier run's worlds and tasks instead of generating, keeping the
tasks today's generator would still accept.

Every stage runs as a child process under a USD cap, a stall watchdog and a wall-clock limit; a rerun with the same
``--out`` resumes, and refuses to mix in output from a different generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.providers import resolve_provider_config  # noqa: E402
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.datagen.verification import expects_single_value  # noqa: E402
from projects.appworld_ul.llm.decision import DecisionGate  # noqa: E402
from projects.appworld_ul.scripts._cli_common import load_budget_ledger  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent
_PROJECT = _SCRIPTS.parent
# Code and config whose content decides what the generator and the teacher produce.
_GENERATOR_SOURCES = ("compiler", "configs", "datagen", "llm", "scaffold", "user_sim", "scripts")
_MODEL_ROLES = ("world_codegen", "task_codegen", "policy", "user_sim")
_DEFAULT_EVAL_JSONL = (
    _PROJECT / ".cache/eval_frozen_v82/dev_ul_45.jsonl",
    _PROJECT / ".cache/eval_frozen_v82/test_ul_60.jsonl",
)


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


class StageStopped(RuntimeError):
    """A stage was stopped by the stall watchdog or its wall-clock limit."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("sft", "grpo"))
    parser.add_argument("--out", type=Path, required=True, help="Output directory; rerun with the same one to resume.")
    parser.add_argument("--num-worlds", type=int, required=True)
    parser.add_argument(
        "--seed", type=int, required=True, help="World w uses seed + 101*w; keep SFT and GRPO ranges apart."
    )
    parser.add_argument("--max-cost-usd", type=float, required=True, help="Hard USD cap for the whole build.")
    parser.add_argument("--tasks-per-world", type=int, default=10)
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="with --from-tasks: rerun only this many tasks, spread over the categories in proportion.",
    )
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--user-sim-provider",
        default=None,
        help="sft: the simulated user's provider from configs/providers.yaml (default: the user_sim role's provider).",
    )
    parser.add_argument(
        "--from-tasks",
        type=Path,
        default=None,
        help="sft: an earlier run's folder; rerun the teacher on its gen/train.jsonl instead of generating.",
    )
    parser.add_argument(
        "--gen-share", type=float, default=0.6, help="sft: share of the cap for generation; the rollout gets the rest."
    )
    parser.add_argument(
        "--stall-minutes", type=float, default=10.0, help="Stop a stage whose output has not changed for this long."
    )
    parser.add_argument("--stage-timeout-hours", type=float, default=6.0)
    parser.add_argument(
        "--secrets-dir", default=os.environ.get("HALO_SECRETS_DIR") or str(Path.home() / ".config/secrets/halo")
    )
    parser.add_argument(
        "--exclude-worlds-from",
        nargs="*",
        type=Path,
        default=None,
        help="JSONL files whose worlds never enter the export (default: the frozen dev/test eval files, when present).",
    )
    return parser.parse_args(argv)


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def generator_hash(commit: str | None = None) -> str:
    """Hash the generator's code and config: the working tree's, or ``commit``'s as git stores it."""
    digest = hashlib.sha256()
    prefix = _PROJECT.relative_to(_REPO_ROOT).as_posix()
    for sub in _GENERATOR_SOURCES:
        if commit is None:
            rels = [p.relative_to(_PROJECT).as_posix() for p in (_PROJECT / sub).rglob("*") if p.is_file()]
        else:
            listed = _git("ls-tree", "-r", "--name-only", commit, "--", f"{prefix}/{sub}")
            if not listed:
                raise SystemExit(f"git has no {prefix}/{sub} at {commit}; fetch the commit first.")
            rels = [line[len(prefix) + 1 :] for line in listed.splitlines()]
        for rel in sorted(rels, key=lambda r: PurePosixPath(r).parts):
            if PurePosixPath(rel).suffix in (".py", ".yaml", ".yml", ".json") and "__pycache__" not in rel:
                digest.update(rel.encode())
                digest.update(
                    _PROJECT.joinpath(rel).read_bytes() if commit is None else _git_bytes(commit, f"{prefix}/{rel}")
                )
    return digest.hexdigest()


def _git_bytes(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=_REPO_ROOT, capture_output=True, check=True).stdout


def _provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve every model the build calls; raise before any spend when a key is missing, the gate's included."""
    models = {}
    for role in _MODEL_ROLES:
        provider = args.user_sim_provider if role == "user_sim" else None
        cfg = resolve_provider_config(role, provider=provider, secrets_dir=args.secrets_dir, require_api_key=True)
        models[role] = f"{cfg.provider}:{cfg.model}"
    gate = DecisionGate(secrets_dir=args.secrets_dir)
    if not gate.available:
        raise SystemExit(
            "The decision gate has no OpenRouter key, and without it generation and grading would quietly change. "
            "Set OPENROUTER_API_KEY or put openrouter.key in --secrets-dir."
        )
    decision = gate.model
    return {
        "mode": args.mode,
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", str(_PROJECT.relative_to(_REPO_ROOT)))),
        "generator_hash": generator_hash(),
        "models": {**models, "decision_gate": decision},
        "num_worlds": args.num_worlds,
        "seed": args.seed,
        "tasks_per_world": args.tasks_per_world,
        "max_cost_usd": args.max_cost_usd,
        **({"from_tasks": _from_tasks_record(args)} if args.from_tasks else {}),
    }


def _from_tasks_record(args: argparse.Namespace) -> dict[str, Any]:
    tasks = args.from_tasks.resolve() / "gen/train.jsonl"
    if not tasks.is_file():
        raise SystemExit(f"--from-tasks {args.from_tasks}: {tasks} is missing.")
    record = {"path": str(tasks), "sha256": hashlib.sha256(tasks.read_bytes()).hexdigest()}
    if args.sample is not None:
        record["sample"] = {"tasks": args.sample, "seed": args.sample_seed}
    return record


def stratified_sample(lines: list[bytes], n: int, seed: int) -> list[bytes]:
    """``n`` of ``lines`` spread over their task categories in proportion (largest remainder), drawn with ``seed``
    within each category and kept in source order."""
    if n > len(lines):
        raise SystemExit(f"--sample {n} exceeds the {len(lines)} tasks selected.")
    by_cat: dict[str, list[int]] = {}
    for i, line in enumerate(lines):
        by_cat.setdefault(json.loads(line)["category"], []).append(i)
    quota = {c: n * len(ix) / len(lines) for c, ix in sorted(by_cat.items())}
    take = {c: int(q) for c, q in quota.items()}
    for c in sorted(quota, key=lambda c: (take[c] - quota[c], c))[: n - sum(take.values())]:
        take[c] += 1
    rng = random.Random(seed)
    picked = sorted(i for c, ix in sorted(by_cat.items()) for i in rng.sample(ix, take[c]))
    return [lines[i] for i in picked]


def select_rerun_tasks(source: Path) -> tuple[bytes, list[str]]:
    """The lines of ``source`` whose expected answer today's generator still accepts (one value an exact check can
    grade, as ``expects_single_value`` rules), byte for byte, and the task ids it leaves out."""
    kept, dropped = [], []
    for line in source.read_bytes().splitlines(keepends=True):
        spec = CompiledTaskSpec.model_validate_json(json.loads(line)["spec_json"])
        if expects_single_value(spec.verifier.expected_answer, spec.world_ir):
            kept.append(line)
        else:
            dropped.append(spec.task_id)
    return b"".join(kept), dropped


def _record_provenance(out: Path, prov: dict[str, Any]) -> None:
    path = out / "provenance.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        keys = ("mode", "generator_hash", "num_worlds", "seed", "tasks_per_world", "from_tasks", "models")
        changed = [k for k in keys if old.get(k) != prov.get(k)]
        if changed:
            raise SystemExit(
                f"{out} holds a build made with different {changed}; resuming would mix two datasets. "
                "Use a new --out, or delete this one."
            )
    path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")


def _newest_mtime(paths: list[Path]) -> float:
    newest = 0.0
    for root in paths:
        if root.is_file():
            newest = max(newest, root.stat().st_mtime)
        elif root.is_dir():
            for p in root.rglob("*"):
                if p.is_file():
                    newest = max(newest, p.stat().st_mtime)
    return newest


def _run_stage(name: str, cmd: list[str], *, watch: Path, log: Path, stall_s: float, timeout_s: float) -> float:
    """Run one stage, stopping it when ``watch`` and its log go quiet for ``stall_s`` or it outlives ``timeout_s``."""
    _say(f"[{name}] started; log: {log}")
    t0 = time.monotonic()
    with log.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=_REPO_ROOT, start_new_session=True)
        last_change, last_seen = time.time(), 0.0
        try:
            while proc.poll() is None:
                time.sleep(min(15.0, stall_s / 4))
                seen = _newest_mtime([watch, log])
                if seen > last_seen:
                    last_seen, last_change = seen, time.time()
                if time.time() - last_change > stall_s:
                    raise StageStopped(f"[{name}] stopped: no new output for {stall_s / 60:.0f} min. Rerun to resume.")
                if time.monotonic() - t0 > timeout_s:
                    raise StageStopped(f"[{name}] stopped: ran past {timeout_s / 3600:.1f} h. Rerun to resume.")
        except BaseException:
            # A stopped stage, or a driver that is itself stopped, takes the stage's whole process group with it.
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            raise
    if proc.returncode != 0:
        raise SystemExit(f"[{name}] failed with exit code {proc.returncode}; see {log}")
    wall = time.monotonic() - t0
    _say(f"[{name}] done in {wall / 60:.1f} min")
    return wall


def _spent_usd(stage_dir: Path) -> float:
    return float(load_budget_ledger(stage_dir / "budget_ledger.json")["cumulative"]["estimated_cost_usd"])


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _summary(out: Path, mode: str, walls: dict[str, float], excluded_from: list[Path]) -> dict[str, Any]:
    audit = _read_json(out / "gen/diversity_audit.json")
    funnel = audit.get("acceptance_funnel") or {}
    gen_cost = _spent_usd(out / "gen")
    summary: dict[str, Any] = {
        "generation": {
            "worlds": f"{funnel.get('worlds_compiled', 0)}/{funnel.get('worlds_attempted', 0)} built",
            "task_slots": f"{funnel.get('coherent_slots_passed', 0)}/{funnel.get('coherent_slots_attempted', 0)} accepted",
            "tasks": audit.get("total_tasks", 0),
            "cost_usd": round(gen_cost, 4),
            "wall_min": round(walls.get("generate", 0.0) / 60, 1),
            "stopped_by_budget": bool(funnel.get("stopped_by_budget")),
            "errors": audit.get("errors") or [],
        }
    }
    total = gen_cost
    if mode == "sft":
        ro = _read_json(out / "rollout/summary.json")
        ro_cost = _spent_usd(out / "rollout")
        total += ro_cost
        sft = _read_json(out / "sft_exports/ministral3_sft_ul.summary.json")
        clean = int(ro.get("sft_passing") or 0)
        summary["teacher_rollout"] = {
            "tasks": ro.get("evaluated", 0),
            "solved_first_try": ro.get("blind_pass_at_1_count", 0),
            "solved_within_two_tries": ro.get("blind_pass_at_2_count", 0),
            "clean_rows": clean,
            "review_rows": ro.get("sft_review", 0),
            "cost_usd": round(ro_cost, 4),
            "wall_min": round(walls.get("rollout", 0.0) / 60, 1),
        }
        summary["sft_export"] = {
            "rows": sft.get("train_rows", 0),
            "by_category": sft.get("train_by_category", {}),
            "dropped": sft.get("dropped_reasons", {}),
            "excluded_worlds_from": [str(p) for p in excluded_from],
        }
        summary["cost_per_clean_row_usd"] = round(total / clean, 4) if clean else None
    else:
        grpo = _read_json(out / "grpo_tasks.summary.json")
        summary["grpo_export"] = {**grpo, "excluded_worlds_from": [str(p) for p in excluded_from]}
    summary["total_cost_usd"] = round(total, 4)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.from_tasks is not None and args.mode != "sft":
        raise SystemExit("--from-tasks reruns the SFT teacher; GRPO tasks have no teacher to rerun.")
    if args.sample is not None and args.from_tasks is None:
        raise SystemExit("--sample draws from --from-tasks; a generated build has nothing to sample from.")
    # A TERM (a scheduler, a closed terminal) unwinds like Ctrl-C, so the running stage is stopped with the driver.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prov = _provenance(args)
    _record_provenance(out, prov)
    _say(f"generator {prov['git_commit'][:12]} (hash {prov['generator_hash'][:12]}), models {prov['models']}")
    if prov["uncommitted_changes"]:
        _say("warning: the generator has uncommitted changes; this build cannot be reproduced from a commit.")

    exclude = (
        args.exclude_worlds_from
        if args.exclude_worlds_from is not None
        else [p for p in _DEFAULT_EVAL_JSONL if p.is_file()]
    )
    missing = [p for p in exclude if not p.is_file()]
    if missing:
        raise SystemExit(f"--exclude-worlds-from files not found: {missing}")
    if args.exclude_worlds_from is None and len(exclude) < len(_DEFAULT_EVAL_JSONL):
        _say(
            "note: the frozen eval files are absent, so no eval worlds are excluded (synthetic world ids cannot match them)."
        )

    py, stall_s, timeout_s = sys.executable, args.stall_minutes * 60, args.stage_timeout_hours * 3600
    common = ["--secrets-dir", args.secrets_dir, "--resume"]
    gen_cap = args.max_cost_usd * (args.gen_share if args.mode == "sft" else 1.0)
    walls: dict[str, float] = {}
    if args.from_tasks is None:
        walls["generate"] = _run_stage(
            "generate",
            [
                py,
                str(_SCRIPTS / "generate.py"),
                "--num-worlds",
                str(args.num_worlds),
                "--tasks-per-world",
                str(args.tasks_per_world),
                "--seed",
                str(args.seed),
                "--max-cost-usd",
                f"{gen_cap:.4f}",
                "--max-calls",
                "1000000",
                "--max-total-tokens",
                "10000000000",
                "--output-dir",
                str(out / "gen"),
                *common,
            ],
            watch=out / "gen",
            log=out / "generate.log",
            stall_s=stall_s,
            timeout_s=timeout_s,
        )
    else:
        selected, dropped = select_rerun_tasks(Path(prov["from_tasks"]["path"]))
        if args.sample is not None:
            lines = selected.splitlines(keepends=True)
            selected = b"".join(stratified_sample(lines, args.sample, args.sample_seed))
        gen_tasks = out / "gen/train.jsonl"
        if gen_tasks.is_file() and gen_tasks.read_bytes() != selected:
            raise SystemExit(f"{gen_tasks} differs from the tasks --from-tasks selects; use a new --out.")
        gen_tasks.parent.mkdir(exist_ok=True)
        gen_tasks.write_bytes(selected)
        kept = selected.count(b"\n")
        _say(f"[select] {kept} tasks from {args.from_tasks}; answer keys today's generator refuses: {dropped}")
    tasks_jsonl = out / "gen/train.jsonl"
    if args.mode == "sft":
        ro_cap = args.max_cost_usd - _spent_usd(out / "gen")
        if ro_cap <= 0:
            raise SystemExit(
                f"Generation spent the whole ${args.max_cost_usd:.2f}; nothing is left for the teacher rollout."
            )
        walls["rollout"] = _run_stage(
            "rollout",
            [
                py,
                str(_SCRIPTS / "rollout.py"),
                "--dataset-jsonl",
                str(tasks_jsonl),
                "--max-tasks",
                "1000000",
                "--enable-thinking",
                "--pass-k",
                "2",
                "--max-cost-usd",
                f"{ro_cap:.4f}",
                "--max-calls",
                "1000000",
                "--max-total-tokens",
                "10000000000",
                "--output-dir",
                str(out / "rollout"),
                *(["--user-sim-provider", args.user_sim_provider] if args.user_sim_provider else []),
                *common,
            ],
            watch=out / "rollout",
            log=out / "rollout.log",
            stall_s=stall_s,
            timeout_s=timeout_s,
        )
        (out / "sft_exports").mkdir(exist_ok=True)
        _run_stage(
            "export",
            [
                py,
                str(_SCRIPTS / "format_sft.py"),
                "--input-jsonl",
                str(out / "rollout/sft_filtered.jsonl"),
                str(out / "rollout/sft_review.jsonl"),
                "--output-jsonl",
                str(out / "sft_exports/ministral3_sft_ul.jsonl"),
                "--conversation-field",
                "messages",
                "--max-normal-ratio",
                "0.30",
                "--seed",
                "42",
                "--summary-out",
                str(out / "sft_exports/ministral3_sft_ul.summary.json"),
                *(["--exclude-worlds-from-jsonl", *map(str, exclude)] if exclude else []),
            ],
            watch=out / "sft_exports",
            log=out / "export.log",
            stall_s=stall_s,
            timeout_s=timeout_s,
        )
    else:
        _run_stage(
            "export",
            [
                py,
                str(_SCRIPTS / "export_grpo_tasks.py"),
                "--tasks-jsonl",
                str(tasks_jsonl),
                "--output-jsonl",
                str(out / "grpo_tasks.jsonl"),
                "--summary-out",
                str(out / "grpo_tasks.summary.json"),
                *(["--exclude-worlds-from", *map(str, exclude)] if exclude else []),
            ],
            watch=out,
            log=out / "export.log",
            stall_s=stall_s,
            timeout_s=timeout_s,
        )

    summary = _summary(out, args.mode, walls, exclude)
    summary["provenance"] = prov
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _say(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StageStopped as exc:
        sys.stderr.write(f"{exc}\n")
        sys.exit(3)
