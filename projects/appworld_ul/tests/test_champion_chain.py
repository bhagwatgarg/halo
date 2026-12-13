"""The champion chain: train_chain.sh runs every configs/champion stage in order, each from the previous fold."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

from projects.appworld_ul.hub_repos import TRAIN_REPO, TRAIN_REVISION

PROJECT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT / "configs" / "champion"
CHAIN = PROJECT / "scripts" / "champion_recipe" / "train_chain.sh"


def _chain_stages() -> list[tuple[str, str]]:
    return re.findall(r'^  "(\S+) (scripts/training/\S+\.py)"$', CHAIN.read_text(encoding="utf-8"), re.MULTILINE)


def test_chain_runs_every_champion_config_once_in_stage_order() -> None:
    names = [name for name, _ in _chain_stages()]
    assert names == sorted(p.stem for p in CONFIGS.glob("*.yaml"))
    assert names[-1] == "5_rft_v3_8_tgc"


def test_each_stage_starts_from_the_previous_fold_and_saves_where_the_chain_merges() -> None:
    previous = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
    repo = PROJECT.parents[1]
    for name, script in _chain_stages():
        cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
        assert cfg["model_name_or_path"] == previous, name
        assert cfg["output_dir"] == f"runs/{name}", name
        assert [d.startswith("data/") for d in cfg["dataset"]] == [True], name
        assert (repo / script).is_file(), script
        previous = f"models/{name}"


def test_chain_merges_each_stage_from_its_last_checkpoint_into_the_next_base(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    hf_log = tmp_path / "hf.log"
    (bin_dir / "hf").write_text(
        f'#!/bin/bash\necho "$*" >> {hf_log}\n[[ " $* " == *" --quiet "* ]] && echo /hub/base\nexit 0\n'
    )
    # A training stub saves only checkpoint dirs, as Halo does; 10 after 2 checks a numeric, not lexical, pick.
    (bin_dir / "python").write_text(
        "#!/bin/bash\n"
        f'echo "$(basename "$1") ${{*:2}}" >> {log}\n'
        'if [[ "$1" == *merge_utils.py ]]; then exit 0; fi\n'
        'name="$(basename "$2" .yaml)"\n'
        'for step in 2 10; do mkdir -p "runs/${name}/checkpoint-${step}"; '
        'touch "runs/${name}/checkpoint-${step}/adapter_model.safetensors"; done\n'
    )
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    work = tmp_path / "work"
    subprocess.run(["bash", str(CHAIN), str(work), "--max_steps=2"], check=True, env=env, capture_output=True)

    data_download = hf_log.read_text().splitlines()[0].split()
    data_files = sorted(
        {
            cfg_line.split("data/", 1)[1]
            for p in CONFIGS.glob("*.yaml")
            for cfg_line in p.read_text(encoding="utf-8").splitlines()
            if cfg_line.startswith("  - data/")
        }
    )
    assert data_download == [
        "download",
        TRAIN_REPO,
        "--repo-type",
        "dataset",
        "--revision",
        TRAIN_REVISION,
        "--local-dir",
        "data",
        *data_files,
    ]

    merges = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("merge_utils.py")]
    base = "/hub/base"
    for (name, _), merge in zip(_chain_stages(), merges, strict=True):
        assert merge == ["--base", base, "--adapter", f"runs/{name}/checkpoint-10", "--out", f"models/{name}"]
        base = f"{work}/models/{name}"
