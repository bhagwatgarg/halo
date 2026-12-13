"""Behavioral tests for competition submission manifest, SUBMISSION.md, and WRITEUP.md validation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.scripts import validate_submission
from projects.appworld_ul.scripts.publish_submission_hf import audit_zero_overlap
from projects.appworld_ul.scripts.validate_submission import (
    EXPECTED_BASE_COMMIT,
    EXPECTED_MODEL,
    EXPECTED_TRACK,
    validate_repository,
    validate_submission_bundle,
)


def _valid_manifest(*, final: bool = False) -> dict[str, Any]:
    return {
        "schema": 1,
        "track": EXPECTED_TRACK,
        "partner_tracks": ["nebius", "modal", "baseten", "openrouter", "firecrawl"],
        "title": "Pure-Synthetic Multi-Stage Post-Training of Ministral-3-14B for AppWorld-UL",
        "description": "Multi-stage SFT -> GRPO -> Masked-Think JSD OPSD -> ProRL -> Targeted RFT on 100% synthetic worlds.",
        "base_commit": EXPECTED_BASE_COMMIT,
        "run": {
            "command": (
                "bash projects/appworld_ul/scripts/reproduce_eval.sh "
                "--model livingweights/ministral-3-14b-appworld-ul --seeds 0,1,2 "
                "--output-dir /tmp/appworld_ul_repro --report_to=none"
            ),
            "config": "projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml",
            "gpus": 1,
            "hardware": "H200",
            "minutes": 24,
        },
        "result": {
            "metric": "Interaction-Aware Task Goal Completion (I-TGC, combined 105 tasks)",
            "unit": "percent",
            "baseline": 5.08,
            "value": 40.0,
            "repeats": 3,
            "seed": 0,
            "conditions": "1x H200, vLLM, temp=0.6, top_p=0.95, max_tokens=4096, max_turns=30, seeds 0/1/2",
            "points": [
                {"label": "Combined 105 tasks I-TGC (3-seed mean)", "baseline": 5.08, "value": 40.0},
                {"label": "dev_ul_45 I-TGC (3-seed mean)", "baseline": 6.67, "value": 57.04},
                {"label": "test_ul_60 I-TGC (3-seed mean)", "baseline": 3.89, "value": 27.22},
                {"label": "General canary GSM8K accuracy (seed 42, slowdown)", "baseline": 94.0, "value": 82.0},
            ],
        },
        "optimization": {
            "category": "",
            "dataset": "",
            "subset": "",
            "dataset_reason": "",
            "post": "",
        },
        "finetune": {
            "checkpoint": (
                "https://huggingface.co/livingweights/ministral-3-14b-appworld-ul"
                if final
                else "TBD_PUBLIC_HF_CHECKPOINT (staging: livingweights/appworld-ul-v3-adapters/v3_3/rft_v3_8_tgc)"
            ),
            "recipe": "projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml",
            "command": (
                "python scripts/training/sft/sft.py projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml "
                "--report_to=none --seed=42"
            ),
            "dataset": (
                "https://huggingface.co/datasets/livingweights/appworld-ul-halo-train"
                if final
                else "TBD_PUBLIC_HF_DATASET (staging: livingweights/appworld-ul-halo-train)"
            ),
            "dataset_code": "projects/appworld_ul/scripts/build_dataset_all.sh",
            "generated_with": [
                "nebius: deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "openrouter: liquid/d1.3-ultra",
            ],
            "eval_command": (
                "bash projects/appworld_ul/scripts/reproduce_eval.sh "
                "--model livingweights/ministral-3-14b-appworld-ul --seeds 0,1,2 "
                "--output-dir /tmp/appworld_ul_eval --report_to=none"
            ),
            "eval_data": (
                "https://huggingface.co/datasets/livingweights/appworld-ul-halo-evals"
                if final
                else "TBD_PUBLIC_HF_EVALS (staging: livingweights/appworld-ul-halo-evals)"
            ),
            "post": "https://x.com/bhagwatgarg/status/1234567890123456789" if final else "",
        },
        "partner": {
            "used": "Nebius Token Factory, Modal, Baseten, OpenRouter, Firecrawl",
            "url": "https://huggingface.co/spaces/livingweights/appworld-ul-writeup" if final else "",
            "video": "",
        },
        "final_review": final,
        "trajectories": [],
        "builds_on": ["https://github.com/StonyBrookNLP/appworld"],
        "writeup": "https://huggingface.co/spaces/livingweights/appworld-ul-writeup" if final else "",
        "artifacts": [],
        "agents": [{"name": "Claude Code", "model": "claude-opus-4-6"}],
        "notes": "Multi-turn offline GRPO and masked-think OPSD use this fork's halo/ additions.",
        "limitations": "GSM8K accuracy dropped from 94.0% to 82.0%.",
        "extra": {
            "model": EXPECTED_MODEL,
            "champion_stage": "rft_v3_8_tgc",
        },
    }


def _valid_submission_md(*, baseline: str = "5.08", value: str = "40.00") -> str:
    return f"""# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Best-use tracks: `nebius`, `modal`, `baseten`, `openrouter`, `firecrawl`
- Team lead: `@bhagwatgarg`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained Ministral-3-14B with Halo on 100% pure-synthetic multi-app worlds.

## Result

Combined 105-task I-TGC (3 seeds: 0, 1, 2 on 1x H200) rose from {baseline}% to {value}% (+34.92pp, 7.88x).

- `dev_ul_45` I-TGC: 6.67% -> 57.04%
- `test_ul_60` I-TGC: 3.89% -> 27.22%
- General GSM8K (slowdown): 94.0% -> 82.0%

## How to reproduce

```bash
bash projects/appworld_ul/scripts/reproduce_eval.sh --model livingweights/ministral-3-14b-appworld-ul --seeds 0,1,2 --output-dir /tmp/appworld_ul_repro --report_to=none
```

1x H200, about 24 minutes.

## What it builds on

- AppWorld benchmark (StonyBrookNLP/appworld)

## Limits

GSM8K accuracy dropped from 94.0% to 82.0%.

## Acknowledgment

- Rules read and accepted by: bhagwatgarg, 2026-12-07; @lockedin25, 2026-12-06
"""


def _valid_writeup_md(*, missing_partner: str | None = None) -> str:
    partners = ["Nebius", "Modal", "Baseten", "OpenRouter", "Firecrawl"]
    if missing_partner:
        partners = [p for p in partners if p.lower() != missing_partner.lower()]
    partner_lines = "\n".join(f"- **{p}**: used in the pipeline." for p in partners)
    return f"""# AppWorld-UL Post-Training Writeup

Team lead: @bhagwatgarg

## Overview

Pure-synthetic post-training of Ministral-3-14B with Halo.

## Method

Five stages from base to rft_v3_8_tgc.

## Results

Combined 105-task I-TGC: 5.08% -> 40.00%.

## How to reproduce

Run `reproduce_eval.sh`.

## Third-party materials

Ministral-3-14B, AppWorld, UltraChat, Hermes.

## Platforms used

{partner_lines}
"""


def _write_bundle(
    tmp_path: Path,
    manifest: dict[str, Any] | str,
    submission_md: str | None = None,
    writeup_md: str | None = None,
) -> tuple[Path, Path, Path]:
    manifest_path = tmp_path / "submission.yaml"
    if isinstance(manifest, str):
        manifest_path.write_text(manifest, encoding="utf-8")
    else:
        manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    sub_path = tmp_path / "SUBMISSION.md"
    sub_path.write_text(submission_md if submission_md is not None else _valid_submission_md(), encoding="utf-8")
    writeup_path = tmp_path / "WRITEUP.md"
    writeup_path.write_text(writeup_md if writeup_md is not None else _valid_writeup_md(), encoding="utf-8")
    return manifest_path, sub_path, writeup_path


def test_valid_draft_and_final_bundles_pass(tmp_path: Path) -> None:
    m_path, s_path, w_path = _write_bundle(tmp_path, _valid_manifest(final=False))
    draft_report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert draft_report.ok, draft_report.errors
    assert draft_report.checklist  # draft mode reports remaining final items

    m_path, s_path, w_path = _write_bundle(tmp_path, _valid_manifest(final=True))
    final_report = validate_submission_bundle(m_path, s_path, w_path, mode="final")
    assert final_report.ok, final_report.errors


def test_rejects_unknown_key_outside_extra(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["unexpected_field"] = "disqualified"
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("unexpected_field" in err for err in report.errors)


def test_rejects_unknown_nested_key(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["finetune"]["extra_secret_key"] = "nope"
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("extra_secret_key" in err for err in report.errors)


def test_rejects_quoted_numbers_and_non_string_extra_values(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["result"]["value"] = "40.0"
    manifest["extra"]["numeric_val"] = 123
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("result.value" in err for err in report.errors)
    assert any("extra.numeric_val" in err for err in report.errors)


def test_rejects_wrong_base_commit_and_hardware(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["base_commit"] = "deadbeef"
    manifest["run"]["hardware"] = "A100"
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("base_commit" in err for err in report.errors)
    assert any("run.hardware" in err for err in report.errors)


def test_rejects_repeats_below_three(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["result"]["repeats"] = 2
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("repeats" in err for err in report.errors)


def test_rejects_missing_partner_in_writeup(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest, writeup_md=_valid_writeup_md(missing_partner="Firecrawl"))
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("firecrawl" in err.lower() for err in report.errors)


def test_rejects_secret_or_local_path_leak(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    fake_token = "hf_" + "abcdefghijklmnopqrstuvwxyz1234"
    home = "/".join(("", "home", "someone"))
    manifest["run"]["command"] = f"bash {home}/run.sh --token {fake_token} --report_to=none"
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("secret" in err.lower() or "private local path" in err.lower() for err in report.errors)


def test_rejects_direct_script_invocation_without_interpreter(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    manifest["finetune"]["eval_command"] = "./projects/appworld_ul/scripts/reproduce_eval.sh --report_to=none"
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("interpreter" in err.lower() for err in report.errors)


def test_rejects_unaligned_submission_md_and_missing_acknowledgment(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    bad_sub = _valid_submission_md(baseline="5.08", value="99.99").replace(
        "bhagwatgarg, 2026-12-07; @lockedin25, 2026-12-06", "someone_else"
    )
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest, submission_md=bad_sub)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok
    assert any("acknowledgment" in err.lower() for err in report.errors)
    assert any("40.0" in err or "headline" in err.lower() for err in report.errors)


def test_final_mode_rejects_draft_placeholders_and_false_final_review(tmp_path: Path) -> None:
    manifest = _valid_manifest(final=False)
    m_path, s_path, w_path = _write_bundle(tmp_path, manifest)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="final")
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "final_review" in joined
    assert "writeup" in joined
    assert "finetune.post" in joined
    assert "TBD" in joined or "https://" in joined


@pytest.mark.parametrize("bad_yaml", ["schema: [1, 2\n", "- just-a-list\n"])
def test_rejects_malformed_or_non_mapping_yaml(tmp_path: Path, bad_yaml: str) -> None:
    m_path, s_path, w_path = _write_bundle(tmp_path, bad_yaml)
    report = validate_submission_bundle(m_path, s_path, w_path, mode="draft")
    assert not report.ok


def test_zero_overlap_audit_passes_disjoint_and_catches_leaks(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(
        '{"task_id": "eval_1", "base_task_id": "base_99", "original_instruction": "Cancel the duplicate grocery delivery order placed yesterday morning."}\n',
        encoding="utf-8",
    )

    clean_train = tmp_path / "train_clean.jsonl"
    clean_train.write_text(
        '{"task_id": "synth_1", "messages": [{"role": "user", "content": "Archive expired warehouse invoices in the ledger app."}]}\n',
        encoding="utf-8",
    )
    clean_res = audit_zero_overlap([clean_train], [eval_file])
    assert clean_res.ok

    leak_train = tmp_path / "train_leak.jsonl"
    leak_train.write_text(
        '{"task_id": "base_99", "messages": [{"role": "user", "content": "Please cancel the duplicate grocery delivery order placed yesterday morning right now."}]}\n',
        encoding="utf-8",
    )
    leak_res = audit_zero_overlap([leak_train], [eval_file])
    assert not leak_res.ok
    assert leak_res.id_overlaps
    assert leak_res.ngram_overlaps


def test_repo_competition_bundle_passes_draft_mode() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    report = validate_submission_bundle(
        repo_root / "competition" / "submission.yaml",
        repo_root / "competition" / "SUBMISSION.md",
        repo_root / "competition" / "WRITEUP.md",
        mode="draft",
    )
    assert report.ok, report.errors


def test_reproduce_eval_sh_uses_fixed_keyless_user_sim_and_disables_decision_gate() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_text = (repo_root / "projects" / "appworld_ul" / "scripts" / "reproduce_eval.sh").read_text(encoding="utf-8")
    assert "--no-decision-gate-turns" in script_text
    assert 'USER_SIM_MODEL="${USER_SIM_MODEL:-Qwen/Qwen3.8-27B-FP8}"' in script_text
    assert 'USER_SIM_PORT="${USER_SIM_PORT:-8001}"' in script_text
    assert 'terminate_pid "${USER_SIM_VLLM_PID}"' in script_text
    assert 'terminate_pid "${POLICY_VLLM_PID}"' in script_text
    # Ensure we never reuse the policy's SERVED_MODEL as the user simulator (which would bias Base vs Candidate).
    assert 'USER_SIM_MODEL="${USER_SIM_MODEL:-${SERVED_MODEL}}"' not in script_text
    assert 'USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-${VLLM_URL}}"' not in script_text


def _git(repo: Path, *args: str, email: str = "a@example.com") -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": email,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout


def _commit(repo: Path, files: dict[str, bytes], *, email: str = "a@example.com") -> str:
    for rel, body in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(body)
    _git(repo, "add", "-A", email=email)
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c", email=email)
    return _git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture
def fork(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    repo = tmp_path / "fork"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    base = _commit(repo, {"README.md": b"halo\n"})
    _commit(repo, {"run.sh": b"echo ok\n"})
    return repo, {"base_commit": base, "run": {"command": "bash run.sh --report_to=none"}}


def test_repository_rules_pass_on_a_clean_fork(fork: tuple[Path, dict[str, Any]]) -> None:
    repo, data = fork
    assert validate_repository(repo, data) == []


def test_repository_rejects_a_base_commit_that_is_not_an_ancestor(fork: tuple[Path, dict[str, Any]]) -> None:
    repo, data = fork
    _git(repo, "checkout", "-q", "--orphan", "other")
    _commit(repo, {"x": b"x"})
    assert "not an ancestor" in validate_repository(repo, data)[0]


def test_repository_rejects_a_large_file_even_after_it_is_deleted(
    fork: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, data = fork
    monkeypatch.setattr(validate_submission, "MAX_FILE_BYTES", 1000)
    monkeypatch.setattr(validate_submission, "MAX_CHANGED_BYTES", 3000)
    _commit(repo, {"big.bin": os.urandom(1001)})
    assert any("over the 10 MB file limit" in e for e in validate_repository(repo, data))
    _commit(repo, {"big.bin": os.urandom(1000)})
    assert validate_repository(repo, data) == []
    _commit(repo, {"big.bin": os.urandom(1000)})
    (repo / "big.bin").unlink()
    _commit(repo, {})
    assert validate_repository(repo, data) == [
        "history since base_commit adds 3,009 bytes of files, over the 100 MB limit"
    ]


def test_repository_rejects_symlinks_and_secret_files_and_tokens_in_history(fork: tuple[Path, dict[str, Any]]) -> None:
    repo, data = fork
    (repo / "link").symlink_to("run.sh")
    _commit(repo, {"cfg/.env": b"X=1\n", "notes.txt": b"token " + b"hf_" + b"abcdefghijklmnopqrstuvwxyz1234\n"})
    (repo / "cfg" / ".env").unlink()
    _commit(repo, {"notes.txt": b"clean\n"})
    errors = validate_repository(repo, data)
    assert "link: adds a symlink" in errors
    assert "cfg/.env: a secret file is in the history" in errors
    assert "history since base_commit holds a secret or credential token" in errors


def test_repository_counts_everyone_who_committed_since_base(fork: tuple[Path, dict[str, Any]]) -> None:
    repo, data = fork
    for i in range(3):
        _commit(repo, {f"f{i}": b"x"}, email=f"p{i}@example.com")
    assert validate_repository(repo, data) == []
    _commit(repo, {"f4": b"x"}, email="p4@example.com")
    assert any("5 people committed" in e for e in validate_repository(repo, data))


def test_repository_rejects_a_command_whose_script_is_not_committed(fork: tuple[Path, dict[str, Any]]) -> None:
    repo, data = fork
    data["finetune"] = {"command": "bash train.sh --report_to=none", "eval_command": "python eval.py --report_to=none"}
    _commit(repo, {"eval.py": b""})
    assert validate_repository(repo, data) == ["finetune.command: train.sh is not in HEAD"]
