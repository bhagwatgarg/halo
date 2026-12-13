#!/usr/bin/env python3
"""Strict validator for Halo Competition submission.yaml, SUBMISSION.md, and WRITEUP.md."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

EXPECTED_SCHEMA = 1
EXPECTED_TRACK = "ft-mistral"
EXPECTED_BASE_COMMIT = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
EXPECTED_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
EXPECTED_ACKNOWLEDGMENT = "bhagwatgarg, 2026-12-07; @lockedin25, 2026-12-06"

ALLOWED_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
ALLOWED_PARTNER_TRACKS = frozenset({"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"})
INTERPRETER_PREFIXES = frozenset({"bash", "sh", "python", "python3", "python3.12", "torchrun", "halo"})

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_CHANGED_BYTES = 100 * 1024 * 1024
MAX_COMMITTERS = 4

MAX_SUBMISSION_MD_LINES = 100
MAX_SUBMISSION_MD_WORDS = 700

TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
)

NESTED_KEYS: dict[str, frozenset[str]] = {
    "run": frozenset({"command", "config", "gpus", "hardware", "minutes"}),
    "result": frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}),
    "optimization": frozenset({"category", "dataset", "subset", "dataset_reason", "post"}),
    "finetune": frozenset(
        {
            "checkpoint",
            "recipe",
            "command",
            "dataset",
            "dataset_code",
            "generated_with",
            "eval_command",
            "eval_data",
            "post",
        }
    ),
    "partner": frozenset({"used", "url", "video"}),
}

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+(?!EMPTY|YOUR_|<|\$\{?)[A-Za-z0-9._-]{24,})"
)
_PRIVATE_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/bhagwat/)")
_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|TBD_[A-Z0-9_]+|FIXME)\b|\[PLACEHOLDER\]|\[WRITEUP_URL\]|<!--")
_X_STATUS_PATH_RE = re.compile(r"^/[A-Za-z0-9_]+/status/\d+/?$")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SECRET_FILE_RE = re.compile(r"(?:^|/)(?:\.env|[^/]+\.(?:key|pem))$")


def _is_https_url(val: Any) -> bool:
    if not isinstance(val, str) or any(ch.isspace() for ch in val):
        return False
    parsed = urllib.parse.urlparse(val)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _is_hf_url(val: Any) -> bool:
    if not _is_https_url(val):
        return False
    parsed = urllib.parse.urlparse(val)
    return parsed.netloc == "huggingface.co" and len(parsed.path.strip("/")) > 0


def _is_x_post_url(val: Any) -> bool:
    if not _is_https_url(val):
        return False
    parsed = urllib.parse.urlparse(val)
    return parsed.netloc in {"x.com", "twitter.com"} and bool(_X_STATUS_PATH_RE.match(parsed.path))


@dataclass
class ValidationReport:
    """Structured result from validating the competition submission bundle."""

    errors: list[str] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_secrets_and_paths(label: str, text: str, errors: list[str]) -> None:
    if _SECRET_RE.search(text):
        errors.append(f"{label}: potential secret or credential token detected")
    if _PRIVATE_PATH_RE.search(text):
        errors.append(f"{label}: private local path (/Users/... or /home/bhagwat/...) detected")


def _check_command_hygiene(
    field_name: str,
    cmd: Any,
    *,
    require_no_wandb: bool,
    errors: list[str],
) -> None:
    if not isinstance(cmd, str) or not cmd.strip():
        errors.append(f"{field_name}: must be a non-empty command string")
        return
    _check_secrets_and_paths(field_name, cmd, errors)
    try:
        tokens = shlex.split(cmd)
    except ValueError as exc:
        errors.append(f"{field_name}: invalid shell quoting ({exc})")
        return
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        errors.append(f"{field_name}: missing command after environment assignments")
        return
    exe = Path(tokens[idx]).name
    if exe not in INTERPRETER_PREFIXES:
        errors.append(
            f"{field_name}: must invoke scripts through an interpreter ({', '.join(sorted(INTERPRETER_PREFIXES))}), got {tokens[idx]!r}"
        )
    if require_no_wandb and "--report_to=none" not in cmd and "--report_to none" not in cmd:
        errors.append(f"{field_name}: must disable external logging with --report_to=none")


def _command_script(cmd: str) -> str | None:
    tokens = shlex.split(cmd)
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    script = tokens[idx + 1] if idx + 1 < len(tokens) else None
    return script if script and script.endswith((".sh", ".py")) else None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def validate_repository(repo: Path, data: dict[str, Any], head: str = "HEAD") -> list[str]:
    """The git rules of AGENTS.md for the commits from base_commit to head: returns the violations.

    Raises CalledProcessError when git cannot read repo or head."""
    base = data.get("base_commit")
    if (
        not isinstance(base, str)
        or subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", base, head], capture_output=True
        ).returncode
    ):
        return [f"base_commit {base!r} is not an ancestor of {head}"]
    errors: list[str] = []
    span = f"{base}..{head}"

    changed: set[str] = set()
    for line in _git(repo, "diff", "--raw", "--no-renames", base, head).splitlines():
        meta, path = line.split("\t", 1)
        new_mode = meta.split()[1]
        changed.add(path)
        if new_mode == "120000":
            errors.append(f"{path}: adds a symlink")
        elif new_mode == "160000":
            errors.append(f"{path}: adds a git submodule")
    for line in _git(repo, "ls-tree", "-r", "-l", head).splitlines():
        meta, path = line.split("\t", 1)
        size = meta.split()[3]
        if path in changed and size != "-" and int(size) > MAX_FILE_BYTES:
            errors.append(f"{path}: {int(size):,} bytes, over the 10 MB file limit")

    objects = [line.split(" ", 1)[0] for line in _git(repo, "rev-list", "--objects", span).splitlines()]
    sizes = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
        input="\n".join(objects),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    changed_bytes = sum(int(line.split()[1]) for line in sizes if line.startswith("blob "))
    if changed_bytes > MAX_CHANGED_BYTES:
        errors.append(f"history since base_commit adds {changed_bytes:,} bytes of files, over the 100 MB limit")

    for path in _git(repo, "log", "--format=", "--name-only", span).splitlines():
        if _SECRET_FILE_RE.search(path):
            errors.append(f"{path}: a secret file is in the history")
    if _SECRET_RE.search(_git(repo, "log", "-p", "--format=", span)):
        errors.append("history since base_commit holds a secret or credential token")

    committers = set(_git(repo, "log", "--format=%ae%n%ce", span).split())
    if len(committers) > MAX_COMMITTERS:
        errors.append(f"{len(committers)} people committed since base_commit, over the limit of {MAX_COMMITTERS}")

    for field_name, section, key in (
        ("run.command", "run", "command"),
        ("finetune.command", "finetune", "command"),
        ("finetune.eval_command", "finetune", "eval_command"),
    ):
        cmd = (data.get(section) or {}).get(key)
        script = _command_script(cmd) if isinstance(cmd, str) and cmd.strip() else None
        if (
            script
            and subprocess.run(
                ["git", "-C", str(repo), "cat-file", "-e", f"{head}:{script}"], capture_output=True
            ).returncode
        ):
            errors.append(f"{field_name}: {script} is not in {head}")
    return errors


def _extract_section(markdown: str, heading: str) -> str | None:
    pattern = re.compile(rf"^#{{1,6}}\s+{re.escape(heading)}\s*$", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(markdown)
    if not match:
        return None
    start = match.end()
    next_heading = re.search(r"^#{1,6}\s+", markdown[start:], re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(markdown)
    return markdown[start:end]


def _number_variants(val: int | float) -> set[str]:
    f = float(val)
    variants = {f"{f:.2f}", f"{f:.1f}", f"{f:g}"}
    if f.is_integer():
        variants.add(str(int(f)))
    return variants


def _validate_schema_and_types(data: dict[str, Any], errors: list[str]) -> None:
    keys = set(data.keys())
    unknown = sorted(keys - TOP_LEVEL_KEYS)
    missing = sorted(TOP_LEVEL_KEYS - keys)
    if unknown:
        errors.append(f"submission.yaml: unknown top-level keys outside extra: {unknown}")
    if missing:
        errors.append(f"submission.yaml: missing required top-level keys: {missing}")

    for section, expected in NESTED_KEYS.items():
        val = data.get(section)
        if not isinstance(val, dict):
            errors.append(f"submission.yaml: '{section}' must be a mapping")
            continue
        sub_keys = set(val.keys())
        sub_unknown = sorted(sub_keys - expected)
        sub_missing = sorted(expected - sub_keys)
        if sub_unknown:
            errors.append(f"submission.yaml: unknown keys under '{section}': {sub_unknown}")
        if sub_missing:
            errors.append(f"submission.yaml: missing keys under '{section}': {sub_missing}")

    if not _is_real_int(data.get("schema")) or data.get("schema") != EXPECTED_SCHEMA:
        errors.append(f"schema: must be unquoted integer {EXPECTED_SCHEMA}, got {data.get('schema')!r}")
    if data.get("track") != EXPECTED_TRACK:
        errors.append(f"track: expected {EXPECTED_TRACK!r}, got {data.get('track')!r}")
    base_commit = data.get("base_commit")
    if not isinstance(base_commit, str) or not _HEX40_RE.match(base_commit) or base_commit != EXPECTED_BASE_COMMIT:
        errors.append(f"base_commit: expected {EXPECTED_BASE_COMMIT!r}, got {base_commit!r}")
    if not isinstance(data.get("final_review"), bool):
        errors.append(f"final_review: must be a YAML boolean, got {type(data.get('final_review')).__name__}")

    for list_field in ("partner_tracks", "trajectories", "builds_on", "artifacts", "agents"):
        if not isinstance(data.get(list_field), list):
            errors.append(f"{list_field}: must be a YAML list")

    extra = data.get("extra")
    if not isinstance(extra, dict):
        errors.append("extra: must be a YAML mapping")
    else:
        for k, v in extra.items():
            if not isinstance(v, str):
                errors.append(f"extra.{k}: every value under extra must be a quoted string, got {type(v).__name__}")
        if extra.get("model") != EXPECTED_MODEL:
            errors.append(f"extra.model: expected {EXPECTED_MODEL!r}, got {extra.get('model')!r}")


def _validate_run_and_result(data: dict[str, Any], errors: list[str]) -> None:
    run = data.get("run")
    if isinstance(run, dict):
        if run.get("hardware") not in ALLOWED_HARDWARE:
            errors.append(f"run.hardware: must be one of {sorted(ALLOWED_HARDWARE)}, got {run.get('hardware')!r}")
        gpus = run.get("gpus")
        if not _is_real_int(gpus) or not (1 <= gpus <= 8):
            errors.append(f"run.gpus: must be an unquoted integer in 1..8, got {gpus!r}")
        minutes = run.get("minutes")
        if not _is_real_number(minutes) or minutes <= 0:
            errors.append(f"run.minutes: must be a positive unquoted number, got {minutes!r}")
        _check_command_hygiene("run.command", run.get("command"), require_no_wandb=True, errors=errors)

    result = data.get("result")
    if isinstance(result, dict):
        for req_str in ("metric", "unit", "conditions"):
            val = result.get(req_str)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"result.{req_str}: must be a non-empty string")
        for num_field in ("baseline", "value"):
            val = result.get(num_field)
            if not _is_real_number(val):
                errors.append(f"result.{num_field}: must be an unquoted number, got {val!r}")
        repeats = result.get("repeats")
        if not _is_real_int(repeats) or repeats < 3:
            errors.append(f"result.repeats: must be an unquoted integer >= 3, got {repeats!r}")
        seed = result.get("seed")
        if not _is_real_int(seed):
            errors.append(f"result.seed: must be an unquoted integer, got {seed!r}")
        points = result.get("points")
        if not isinstance(points, list) or not points:
            errors.append("result.points: must be a non-empty list of measured points (slowdowns included)")
        else:
            for idx, pt in enumerate(points):
                if not isinstance(pt, dict):
                    errors.append(f"result.points[{idx}]: must be a mapping")
                    continue
                if not isinstance(pt.get("label"), str) or not pt["label"].strip():
                    errors.append(f"result.points[{idx}].label: must be a non-empty string")
                for key in ("baseline", "value"):
                    if not _is_real_number(pt.get(key)):
                        errors.append(f"result.points[{idx}].{key}: must be an unquoted number, got {pt.get(key)!r}")


def _validate_finetune_and_partners(
    data: dict[str, Any],
    *,
    mode: Literal["draft", "final"],
    writeup_text: str | None,
    errors: list[str],
    checklist: list[str],
) -> None:
    ft = data.get("finetune")
    if isinstance(ft, dict):
        _check_command_hygiene("finetune.command", ft.get("command"), require_no_wandb=True, errors=errors)
        _check_command_hygiene("finetune.eval_command", ft.get("eval_command"), require_no_wandb=True, errors=errors)
        if not isinstance(ft.get("generated_with"), list) or not ft["generated_with"]:
            errors.append("finetune.generated_with: must be a non-empty list of '<service>: <model>' entries")
        for req_str in ("recipe", "dataset_code"):
            val = ft.get(req_str)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"finetune.{req_str}: must be a non-empty path string")

        for hf_field in ("checkpoint", "dataset", "eval_data"):
            val = ft.get(hf_field)
            is_live_hf = _is_hf_url(val) and not _PLACEHOLDER_RE.search(str(val))
            if mode == "final":
                if not is_live_hf:
                    errors.append(
                        f"finetune.{hf_field}: final mode requires a public HuggingFace HTTPS URL, got {val!r}"
                    )
            elif not is_live_hf:
                checklist.append(f"Set public HuggingFace URL for finetune.{hf_field} (currently {val!r})")

        post = ft.get("post")
        is_live_post = _is_x_post_url(post)
        if mode == "final":
            if not is_live_post:
                errors.append(f"finetune.post: final mode requires a live X post status URL, got {post!r}")
        elif not is_live_post:
            checklist.append("Publish X post linking writeup and set finetune.post")

    writeup_url = data.get("writeup")
    is_live_writeup = _is_https_url(writeup_url) and not _PLACEHOLDER_RE.search(str(writeup_url))
    if mode == "final":
        if not data.get("final_review"):
            errors.append("final_review: must be true in final mode")
        if not is_live_writeup:
            errors.append(f"writeup: final mode requires a live public HTTPS URL (HF Space or Lovable), got {writeup_url!r}")
    else:
        if not data.get("final_review"):
            checklist.append("Flip final_review: true only on the final commit pushed to the public fork")
        if not is_live_writeup:
            checklist.append("Publish public writeup (HF Space or Lovable) and set writeup URL")

    partners = data.get("partner_tracks")
    if isinstance(partners, list):
        bad_partners = [p for p in partners if p not in ALLOWED_PARTNER_TRACKS]
        if bad_partners:
            errors.append(f"partner_tracks: unknown partner IDs {bad_partners}; allowed: {sorted(ALLOWED_PARTNER_TRACKS)}")
        if partners:
            partner_block = data.get("partner")
            if not isinstance(partner_block, dict) or not str(partner_block.get("used", "")).strip():
                errors.append("partner.used: must describe partner platform usage when partner_tracks is non-empty")
            if writeup_text is None:
                errors.append("WRITEUP.md: required when partner_tracks is non-empty to verify 'Platforms used' section")
            else:
                if "team lead: @" not in writeup_text.lower():
                    errors.append("WRITEUP.md: missing required 'Team lead: @<handle>' line")
                platforms_section = _extract_section(writeup_text, "Platforms used")
                if platforms_section is None:
                    errors.append("WRITEUP.md: missing required 'Platforms used' section")
                else:
                    low_section = platforms_section.lower()
                    for p in partners:
                        needle = p.replace("-", " ")
                        if p.lower() not in low_section and needle.lower() not in low_section:
                            errors.append(
                                f"WRITEUP.md: partner_tracks includes {p!r} but 'Platforms used' section does not document it"
                            )


def _validate_submission_md(
    data: dict[str, Any],
    submission_md_text: str,
    *,
    mode: Literal["draft", "final"],
    errors: list[str],
    checklist: list[str],
) -> None:
    _check_secrets_and_paths("SUBMISSION.md", submission_md_text, errors)
    lines = submission_md_text.splitlines()
    words = submission_md_text.split()
    if len(lines) > MAX_SUBMISSION_MD_LINES:
        errors.append(f"SUBMISSION.md: {len(lines)} lines exceeds 1-page compact budget ({MAX_SUBMISSION_MD_LINES})")
    if len(words) > MAX_SUBMISSION_MD_WORDS:
        errors.append(f"SUBMISSION.md: {len(words)} words exceeds 1-page compact budget ({MAX_SUBMISSION_MD_WORDS})")
    if EXPECTED_ACKNOWLEDGMENT not in submission_md_text:
        errors.append(f"SUBMISSION.md: missing exact Acknowledgment string {EXPECTED_ACKNOWLEDGMENT!r}")
    if EXPECTED_TRACK not in submission_md_text:
        errors.append(f"SUBMISSION.md: must state track {EXPECTED_TRACK!r}")
    if EXPECTED_MODEL not in submission_md_text:
        errors.append(f"SUBMISSION.md: must state model {EXPECTED_MODEL!r}")
    if not re.search(r"branch of the public fork[^:\n]*:\s*`?[A-Za-z0-9._/-]+`?", submission_md_text, re.IGNORECASE):
        errors.append("SUBMISSION.md: must name the branch of the public fork holding the final code")

    result = data.get("result")
    if isinstance(result, dict):
        for key in ("baseline", "value"):
            num = result.get(key)
            if _is_real_number(num):
                variants = _number_variants(num)
                if not any(v in submission_md_text for v in variants):
                    errors.append(
                        f"SUBMISSION.md: headline result.{key}={num} not found in SUBMISSION.md (expected one of {sorted(variants)})"
                    )

    if _PLACEHOLDER_RE.search(submission_md_text):
        if mode == "final":
            errors.append("SUBMISSION.md: contains unresolved TODO/TBD/placeholder/HTML comment marker in final mode")
        else:
            checklist.append("Resolve remaining placeholder markers in competition/SUBMISSION.md before final push")


def validate_submission_bundle(
    manifest_path: Path,
    submission_md_path: Path,
    writeup_md_path: Path | None = None,
    *,
    mode: Literal["draft", "final"] = "draft",
    repo: Path | None = None,
) -> ValidationReport:
    """Validate submission.yaml, SUBMISSION.md, and WRITEUP.md against all competition rules, and with repo the
    git rules of the commits since base_commit."""
    report = ValidationReport()
    if not manifest_path.is_file():
        report.errors.append(f"Missing manifest file: {manifest_path}")
        return report

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    _check_secrets_and_paths("submission.yaml", manifest_raw, report.errors)
    try:
        data = yaml.safe_load(manifest_raw)
    except yaml.YAMLError as exc:
        report.errors.append(f"submission.yaml: invalid YAML ({exc})")
        return report
    if not isinstance(data, dict):
        report.errors.append("submission.yaml: top-level document must be a YAML mapping")
        return report

    if mode == "final" and _PLACEHOLDER_RE.search(manifest_raw):
        report.errors.append("submission.yaml: contains unresolved TODO/TBD/placeholder marker in final mode")

    writeup_text: str | None = None
    if writeup_md_path is not None and writeup_md_path.is_file():
        writeup_text = writeup_md_path.read_text(encoding="utf-8")
        _check_secrets_and_paths("WRITEUP.md", writeup_text, report.errors)
        if mode == "final" and _PLACEHOLDER_RE.search(writeup_text):
            report.errors.append("WRITEUP.md: contains unresolved TODO/TBD/placeholder marker in final mode")
        elif _PLACEHOLDER_RE.search(writeup_text):
            report.checklist.append("Resolve remaining placeholder URLs/markers in competition/WRITEUP.md before final push")

    _validate_schema_and_types(data, report.errors)
    _validate_run_and_result(data, report.errors)
    _validate_finetune_and_partners(data, mode=mode, writeup_text=writeup_text, errors=report.errors, checklist=report.checklist)
    if repo is not None:
        report.errors.extend(validate_repository(repo, data))

    if not submission_md_path.is_file():
        report.errors.append(f"Missing submission description file: {submission_md_path}")
    else:
        _validate_submission_md(
            data,
            submission_md_path.read_text(encoding="utf-8"),
            mode=mode,
            errors=report.errors,
            checklist=report.checklist,
        )

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Validate Halo Competition submission artifacts.")
    parser.add_argument("--manifest", type=Path, default=repo_root / "competition" / "submission.yaml")
    parser.add_argument("--submission-md", type=Path, default=repo_root / "competition" / "SUBMISSION.md")
    parser.add_argument("--writeup-md", type=Path, default=repo_root / "competition" / "WRITEUP.md")
    parser.add_argument("--mode", choices=("draft", "final"), default="draft")
    parser.add_argument(
        "--repo", type=Path, default=repo_root, help="git checkout whose history since base_commit is checked"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = validate_submission_bundle(
        args.manifest,
        args.submission_md,
        args.writeup_md,
        mode=args.mode,
        repo=args.repo,
    )
    lines: list[str] = []
    if report.errors:
        lines.append(f"FAIL ({args.mode} mode): {len(report.errors)} error(s)")
        lines.extend(f"  [ERROR] {err}" for err in report.errors)
    else:
        lines.append(f"PASS ({args.mode} mode): 0 errors")
    if report.checklist:
        lines.append(f"Pre-final checklist ({len(report.checklist)} item(s) remaining):")
        lines.extend(f"  [CHECKLIST] {item}" for item in report.checklist)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
