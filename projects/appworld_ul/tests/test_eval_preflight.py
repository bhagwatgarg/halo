"""Host checks and weight sizing for ``scripts/eval_preflight.py`` (pure CPU, network faked)."""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.scripts import eval_preflight as pf


class _Resp:
    def __init__(self, payload: Any) -> None:
        self._body = json.dumps(payload).encode()

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", None, io.BytesIO(b""))  # type: ignore[arg-type]


def test_disk_check_names_the_path_and_the_shortfall(tmp_path: Path) -> None:
    assert pf.check_disk("out", tmp_path / "not" / "yet" / "created", 0.001) is None
    message = pf.check_disk("model cache", tmp_path, 10**9)
    assert message is not None and "model cache" in message and str(tmp_path) in message


def test_busy_port_is_reported_and_free_port_is_not() -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        assert pf.check_port_free("vLLM", port) is not None
    assert pf.check_port_free("vLLM", port) is None


def test_weight_size_comes_from_hub_safetensors_metadata() -> None:
    info = {"safetensors": {"parameters": {"BF16": 13_000_000_000, "F32": 1_000_000}}}
    size = pf.weight_gib("org/model", urlopen=lambda req, timeout: _Resp(info))
    assert size == pytest.approx((13_000_000_000 * 2 + 4_000_000) / 1024**3)


def test_weight_size_of_a_local_directory_ignores_the_duplicate_consolidated_file(tmp_path: Path) -> None:
    (tmp_path / "model-00001.safetensors").write_bytes(b"x" * 1024)
    (tmp_path / "consolidated.safetensors").write_bytes(b"x" * 4096)
    assert pf.weight_gib(str(tmp_path)) == pytest.approx(1024 / 1024**3)


def test_unreadable_weight_size_is_none_so_the_caller_can_warn() -> None:
    def boom(req: object, timeout: float) -> None:
        raise urllib.error.URLError("offline")

    assert pf.weight_gib("org/model", urlopen=boom) is None


@pytest.mark.parametrize(("code", "needs_token"), [(401, True), (403, True), (404, False)])
def test_model_check_explains_http_failures(code: int, needs_token: bool) -> None:
    def deny(req: object, timeout: float) -> None:
        raise _http_error(code)

    message = pf.check_model("org/model", urlopen=deny)
    assert message is not None and str(code) in message and ("HF_TOKEN" in message) is needs_token


def test_model_check_reports_unreachable_hub_with_the_timeout() -> None:
    def offline(req: object, timeout: float) -> None:
        raise urllib.error.URLError("no route")

    message = pf.check_model("org/model", urlopen=offline)
    assert message is not None and "cannot reach Hugging Face" in message and "15s" in message


def test_model_that_is_neither_a_repo_nor_a_directory_is_rejected() -> None:
    assert "neither a local directory" in (pf.check_model("just-a-name") or "")


def test_every_network_call_is_bounded_by_the_preflight_timeout() -> None:
    seen: list[float] = []

    def spy(req: object, timeout: float) -> _Resp:
        seen.append(timeout)
        return _Resp({})

    pf.check_model("org/model", urlopen=spy)
    pf.check_hf_file("org/evals", "abc123", "v3_2_v3_3/dev_ul_45.jsonl", urlopen=spy)
    assert seen == [pf.NETWORK_TIMEOUT_S, pf.NETWORK_TIMEOUT_S]


def test_run_checks_collects_every_failure_and_skips_the_network_on_request(tmp_path: Path) -> None:
    def offline(req: object, timeout: float) -> None:
        raise urllib.error.URLError("down")

    kwargs: dict[str, Any] = {
        "output_dir": tmp_path,
        "env_root": None,
        "cache_dir": None,
        "ports": [],
        "model": "org/model",
        "evals_repo": "o/e",
        "evals_revision": "abc123",
        "splits": ["a", "b"],
    }
    assert pf.run_checks(network=False, urlopen=offline, **kwargs) == []
    assert len(pf.run_checks(network=True, urlopen=offline, **kwargs)) == 3  # model + two eval files


def test_eval_file_check_requests_the_pinned_revision_and_never_main() -> None:
    urls: list[str] = []

    def spy(req: Any, timeout: float) -> _Resp:
        urls.append(req.full_url)
        return _Resp({})

    assert pf.check_hf_file("org/evals", "abc123", "v3_2_v3_3/dev_ul_45.jsonl", urlopen=spy) is None
    assert urls == ["https://huggingface.co/datasets/org/evals/resolve/abc123/v3_2_v3_3/dev_ul_45.jsonl"]
