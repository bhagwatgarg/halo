"""Typed CloudRift REST client with teardown verification and single-attempt circuit breaker."""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from projects.appworld_ul.scripts.cloud_runner.paths import load_runner_defaults

_DEFAULTS = load_runner_defaults()
DEFAULT_API_BASE = _DEFAULTS["cloudrift_api_base"]
DEFAULT_API_VERSION = _DEFAULTS["cloudrift_api_version"]
DEFAULT_KEY_PATH = Path.home() / ".config" / "secrets" / "halo" / "cloudrift.key"
DEFAULT_UBUNTU_CUDA_IMAGE = _DEFAULTS["ubuntu_cuda_image"]
DEFAULT_UBUNTU_CLOUDINIT_URL = _DEFAULTS["ubuntu_cloudinit_url"]
HALO_BLACKWELL_IMAGE = _DEFAULTS["halo_blackwell_image"]
HALO_HOPPER_IMAGE = _DEFAULTS["halo_hopper_image"]
HALO_VLLM_IMAGE = _DEFAULTS["halo_vllm_image"]

ACTIVE_STATUSES: tuple[str, ...] = ("Initializing", "Active", "Deactivating")
ALL_STATUSES: tuple[str, ...] = ("Initializing", "Active", "Deactivating", "Inactive", "Failed")
TERMINAL_STATUSES: frozenset[str] = frozenset({"Inactive", "Failed"})
INSTANCE_LIST_MASK: dict[str, bool] = {
    "with_connection_info": True,
    "with_hardware_info": True,
    "with_usage_info": True,
}

# 2-GPU 14B BF16 topology (GPU 1 vLLM + GPU 0 trainer) requires >= 80 GB VRAM per GPU.
MIN_VRAM_14B_BF16_GB = 80

TransportFn = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]
TcpProbeFn = Callable[[str, int, float], bool]


@dataclass(frozen=True)
class GpuOffer:
    """One CloudRift GPU instance variant with per-GPU VRAM and USD/hr pricing."""

    brand_short: str
    manufacturer: str
    variant_name: str
    gpu_count: int
    vram_per_gpu_gb: float
    cpu_count: int
    dram_gb: float
    disk_gb: float
    cost_per_hour_usd: float
    available_nodes: int
    available_nodes_per_dc: dict[str, int]
    volume_types_per_dc: dict[str, list[str]]
    ip_availability_per_dc: dict[str, dict[str, bool]] = field(default_factory=dict)

    def preferred_datacenter(self) -> str | None:
        """Return the datacenter with the most available nodes, if any."""
        live = [(dc, cnt) for dc, cnt in self.available_nodes_per_dc.items() if cnt > 0]
        if not live:
            return None
        live.sort(key=lambda item: (-item[1], item[0]))
        return live[0][0]

    def has_public_ip(self, dc: str | None) -> bool:
        """Return whether ``dc`` allocates dedicated public IPs (defaults True when unreported)."""
        if not dc:
            return True
        info = self.ip_availability_per_dc.get(dc)
        if not isinstance(info, Mapping):
            return True
        return bool(info.get("public_ips", True))

    @property
    def public_ips_by_dc(self) -> dict[str, bool]:
        """Return per-DC public IP availability map for live (or reported) datacenters."""
        live_dcs = [dc for dc, cnt in self.available_nodes_per_dc.items() if cnt > 0]
        dcs = live_dcs or list(self.available_nodes_per_dc) or list(self.ip_availability_per_dc)
        return {dc: self.has_public_ip(dc) for dc in dcs}


def resolve_docker_image_for_gpu(brand_short: str, variant_name: str = "") -> str:
    """Select Hopper image for H100/H200 and Blackwell image for L40S/A100/RTX PRO 6000/B200/B300."""
    token = f"{brand_short} {variant_name}".lower()
    if "h200" in token or "h100" in token:
        return HALO_HOPPER_IMAGE
    return HALO_BLACKWELL_IMAGE


def pick_priority_2x_offer(offers: Sequence[GpuOffer]) -> GpuOffer | None:
    """Rank live 2x >=80GB NVIDIA offers: RTX PRO 6000 -> A100-80GB -> H200 -> cheapest remaining."""
    eligible = [o for o in offers if o.gpu_count == 2 and o.vram_per_gpu_gb >= MIN_VRAM_14B_BF16_GB - 0.5 and o.available_nodes > 0]
    if not eligible:
        return None

    def _rank(offer: GpuOffer) -> tuple[int, float, str]:
        tok = f"{offer.brand_short} {offer.variant_name}".lower()
        if "rtx pro 6000" in tok or "rtxpro6000" in tok:
            tier = 0
        elif "a100" in tok:
            tier = 1
        elif "h200" in tok:
            tier = 2
        else:
            tier = 3
        return (tier, offer.cost_per_hour_usd, offer.variant_name)

    return min(eligible, key=_rank)


_SSH_CMD_HOST_RE = re.compile(r"ssh\b[^\n]*?(?:-p\s+(\d+)[^\n]*?)?\b[A-Za-z0-9._-]+@([A-Za-z0-9._-]+)")
_SSH_PORT_FLAG_RE = re.compile(r"-p\s+(\d+)")


def extract_ssh_endpoint(instance: Mapping[str, Any], *, default_port: int = 22) -> tuple[str | None, int]:
    """Resolve ``(host, port)`` for direct or port-forwarded CloudRift VMs."""
    host_raw = instance.get("host_address")
    host = str(host_raw).strip() if host_raw else None
    port = int(default_port)

    for pair in instance.get("port_mappings") or ():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        p0, p1 = int(pair[0]), int(pair[1])
        if p0 == 22 and p1 != 22:
            port = p1
            break
        if p1 == 22 and p0 != 22:
            port = p0
            break

    instructions = instance.get("instructions")
    if isinstance(instructions, Mapping):
        placeholders = {
            str(item[0]).strip().lower(): str(item[1]).strip()
            for item in (instructions.get("placeholder_values") or ())
            if isinstance(item, (list, tuple)) and len(item) == 2
        }
        if not host:
            for key in ("ssh_host", "host_address", "host", "ip", "public_ip"):
                if placeholders.get(key):
                    host = placeholders[key]
                    break
        if port == default_port:
            for key in ("ssh_port", "port"):
                val = placeholders.get(key)
                if val and val.isdigit():
                    port = int(val)
                    break
        raw_tmpl = instructions.get("instructions_template")
        if raw_tmpl and (not host or port == default_port):
            try:
                text = bytes(raw_tmpl).decode("utf-8", errors="ignore") if isinstance(raw_tmpl, list) else str(raw_tmpl)
            except Exception:
                text = ""
            for k, v in placeholders.items():
                text = text.replace(f"{{{k}}}", v)
            match = _SSH_CMD_HOST_RE.search(text)
            if match:
                if match.group(1) and port == default_port:
                    port = int(match.group(1))
                if not host:
                    host = match.group(2)
            elif port == default_port:
                pmatch = _SSH_PORT_FLAG_RE.search(text)
                if pmatch:
                    port = int(pmatch.group(1))

    return host, port


@dataclass(frozen=True)
class SshTarget:
    """Resolved SSH connection target for an active CloudRift VM."""

    instance_id: str
    host: str
    port: int
    username: str
    status: str


def _default_transport(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"CloudRift API HTTP {exc.code} on {url}: {detail}") from exc


def _default_tcp_probe(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _has_ssh_port_mapping(instance: Mapping[str, Any], ssh_port: int = 22) -> bool:
    for pair in instance.get("port_mappings") or ():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        p0, p1 = int(pair[0]), int(pair[1])
        if (p0 == ssh_port and p1 != ssh_port) or (p1 == ssh_port and p0 != ssh_port):
            return True
    return False


def _first_vm_ready(instance: Mapping[str, Any]) -> bool:
    vms = instance.get("virtual_machines") or []
    return bool(vms) and isinstance(vms[0], Mapping) and bool(vms[0].get("ready"))


def _extract_vm_username(instance: Mapping[str, Any], default: str = "ubuntu") -> str:
    vms = instance.get("virtual_machines") or []
    for vm in vms:
        login = vm.get("login_info") if isinstance(vm, Mapping) else None
        if not isinstance(login, Mapping):
            continue
        for variant in ("Username", "UsernameAndPassword", "HiddenPassword"):
            inner = login.get(variant)
            if isinstance(inner, Mapping) and inner.get("username"):
                return str(inner["username"])
    return default


class CloudRiftClient:
    """Minimal, schema-verified CloudRift v1 REST client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        key_path: Path = DEFAULT_KEY_PATH,
        api_base: str = DEFAULT_API_BASE,
        api_version: str = DEFAULT_API_VERSION,
        max_attempts: int = 1,
        transport: TransportFn | None = None,
    ) -> None:
        if max_attempts != 1:
            raise ValueError(f"CloudRiftClient requires strict max_attempts=1 circuit breaker; got {max_attempts}")
        resolved_key = api_key if api_key is not None else Path(key_path).read_text(encoding="utf-8").strip()
        if not resolved_key:
            raise ValueError(f"Empty CloudRift API key (path={key_path})")
        self._api_key = resolved_key
        self.api_base = api_base.rstrip("/")
        self.api_version = api_version
        self.max_attempts = max_attempts
        self._rent_attempts = 0
        self._transport = transport or _default_transport

    def __repr__(self) -> str:
        return f"CloudRiftClient(api_base={self.api_base!r}, max_attempts={self.max_attempts})"

    def _post(self, endpoint: str, data: Mapping[str, Any]) -> dict[str, Any]:
        url = f"{self.api_base}/{endpoint.lstrip('/')}"
        headers = {
            "X-API-Key": self._api_key,
            "Content-Type": "application/json",
        }
        envelope = {"version": self.api_version, "data": dict(data)}
        resp = self._transport(url, headers, envelope)
        return dict(resp.get("data", {}))

    def list_instance_types(
        self,
        *,
        services: Sequence[str] | None = None,
        datacenters: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query ``POST /api/v1/instance-types/list`` (read-only, $0)."""
        data: dict[str, Any] = {}
        if services is not None or datacenters is not None:
            selector: dict[str, Any] = {}
            if services is not None:
                selector["services"] = list(services)
            if datacenters is not None:
                selector["datacenters"] = list(datacenters)
            data["selector"] = {"ByServiceAndLocation": selector}
        return list(self._post("instance-types/list", data).get("instance_types", []))

    def find_available_gpus(
        self,
        *,
        min_vram_gb: float = MIN_VRAM_14B_BF16_GB,
        gpu_count: int | None = 2,
        brands: Sequence[str] | None = None,
        manufacturer: str = "NVIDIA",
        only_available: bool = True,
    ) -> list[GpuOffer]:
        """Return matching GPU offers sorted by USD/hr ascending.

        Note: CloudRift reports ``vram`` as per-GPU bytes and ``cost_per_hour`` in cents.
        """
        offers: list[GpuOffer] = []
        brand_filters = tuple(b.lower() for b in brands) if brands else ()
        mfr_upper = manufacturer.upper()
        gb = 1024**3

        for item in self.list_instance_types():
            item_mfr = str(item.get("manufacturer") or "")
            if mfr_upper and item_mfr.upper() != mfr_upper:
                continue
            brand = str(item.get("brand_short") or item.get("name") or "")
            if brand_filters and not any(tok in brand.lower() for tok in brand_filters):
                continue
            for var in item.get("variants") or []:
                v_gpus = int(var.get("gpu_count") or 0)
                if gpu_count is not None and v_gpus != gpu_count:
                    continue
                vram_gb = float(var.get("vram") or 0) / gb
                if vram_gb < min_vram_gb - 0.5:
                    continue
                avail = int(var.get("available_nodes") or 0)
                if only_available and avail <= 0:
                    continue
                offers.append(
                    GpuOffer(
                        brand_short=brand,
                        manufacturer=item_mfr,
                        variant_name=str(var["name"]),
                        gpu_count=v_gpus,
                        vram_per_gpu_gb=round(vram_gb, 1),
                        cpu_count=int(var.get("cpu_count") or 0),
                        dram_gb=round(float(var.get("dram") or 0) / gb, 1),
                        disk_gb=round(float(var.get("disk") or 0) / gb, 1),
                        cost_per_hour_usd=round(float(var.get("cost_per_hour") or 0.0) / 100.0, 4),
                        available_nodes=avail,
                        available_nodes_per_dc=dict(var.get("available_nodes_per_dc") or {}),
                        volume_types_per_dc=dict(var.get("volume_types_per_dc") or {}),
                        ip_availability_per_dc=dict(var.get("ip_availability_per_dc") or {}),
                    )
                )
        offers.sort(key=lambda o: (o.cost_per_hour_usd, -o.vram_per_gpu_gb, o.variant_name))
        return offers

    def list_active_instances(self, *, include_all: bool = False) -> list[dict[str, Any]]:
        """Query ``POST /api/v1/instances/list`` using OpenAPI ``StatusSelector``."""
        statuses = list(ALL_STATUSES if include_all else ACTIVE_STATUSES)
        data = {
            "selector": {"ByStatus": {"statuses": statuses}},
            "mask": dict(INSTANCE_LIST_MASK),
        }
        return list(self._post("instances/list", data).get("instances", []))

    def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        """Fetch one instance by ID, or ``None`` if absent."""
        instances = self._post(
            "instances/list",
            {"selector": {"ById": [instance_id]}, "mask": dict(INSTANCE_LIST_MASK)},
        ).get("instances", [])
        return instances[0] if instances else None

    def list_ssh_keys(self) -> list[dict[str, Any]]:
        """Query ``POST /api/v1/ssh-keys/list`` (read-only, $0)."""
        return list(self._post("ssh-keys/list", {}).get("keys", []))

    def list_recipes(self) -> list[dict[str, Any]]:
        """Query ``POST /api/v1/recipes/list`` (read-only, $0)."""
        return list(self._post("recipes/list", {}).get("groups", []))

    def list_volumes(self) -> list[dict[str, Any]]:
        """Query ``POST /api/v1/volumes/list`` with ``selector='All'`` (read-only, $0)."""
        return list(self._post("volumes/list", {"selector": "All"}).get("volumes", []))

    def find_available_boot_volume(
        self,
        volume_id: str | None = None,
        *,
        instance_type_name: str = "l40s-24c-kn",
        variant_name: str = "4",
    ) -> str | None:
        """Return ``volume_id`` (or latest matching Available Qemu volume) if ``status == 'Available'``."""
        volumes = self.list_volumes()
        if volume_id is not None:
            for vol in volumes:
                if str(vol.get("id") or "") == volume_id and vol.get("status") == "Available":
                    return volume_id
            return None
        matches: list[dict[str, Any]] = []
        for vol in volumes:
            if vol.get("status") != "Available":
                continue
            backend = vol.get("backend")
            qemu = backend.get("Qemu") if isinstance(backend, Mapping) else None
            if not isinstance(qemu, Mapping):
                continue
            if qemu.get("instance_type_name") == instance_type_name and str(qemu.get("variant_name")) == str(variant_name):
                matches.append(vol)
        if not matches:
            return None
        matches.sort(key=lambda v: str(v.get("updated_at") or v.get("created_at") or ""), reverse=True)
        return str(matches[0]["id"])

    @staticmethod
    def build_rent_payload(
        *,
        instance_type: str,
        datacenter: str | None = None,
        ssh_key_id: str | None = None,
        ssh_key_name: str | None = None,
        image_url: str = DEFAULT_UBUNTU_CUDA_IMAGE,
        cloudinit_url: str = DEFAULT_UBUNTU_CLOUDINIT_URL,
        cloudinit_user_data: str | None = None,
        docker_image: str | None = None,
        recipe: str | None = None,
        name: str | None = None,
        with_public_ip: bool = True,
        ports: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        boot_volume_id: str | None = None,
        api_version: str = DEFAULT_API_VERSION,
    ) -> dict[str, Any]:
        """Build an OpenAPI-verified ``POST /api/v1/instances/rent`` request envelope."""
        location: dict[str, Any] = {"instance_type": instance_type}
        if datacenter:
            location["datacenters"] = [datacenter]

        if docker_image is not None:
            docker_cfg: dict[str, Any] = {"image": docker_image}
            if ports:
                docker_cfg["ports"] = list(ports)
            config: dict[str, Any] = {"Docker": docker_cfg}
        else:
            vm_cfg: dict[str, Any] = {
                "cloudinit_url": cloudinit_url,
            }
            if not boot_volume_id:
                vm_cfg["image_url"] = image_url
            if ssh_key_id:
                vm_cfg["ssh_key"] = {"ById": [ssh_key_id]}
            elif ssh_key_name:
                vm_cfg["ssh_key"] = {"ByName": [ssh_key_name]}
            if cloudinit_user_data:
                if len(cloudinit_user_data.encode("utf-8")) > 60 * 1024:
                    raise ValueError(
                        f"cloudinit_user_data exceeds 60 KiB safety cap ({len(cloudinit_user_data.encode('utf-8'))} bytes)"
                    )
                vm_cfg["cloudinit_user_data"] = cloudinit_user_data
            effective_ports = list(ports) if ports else (["22"] if not with_public_ip else None)
            if effective_ports:
                vm_cfg["ports"] = effective_ports
            config = {"VirtualMachine": vm_cfg}

        data: dict[str, Any] = {
            "selector": {"ByInstanceTypeAndLocation": location},
            "with_public_ip": with_public_ip,
            "config": config,
        }
        if boot_volume_id:
            data["boot_volume_id"] = boot_volume_id
        if recipe:
            data["recipe"] = recipe
        if name:
            data["name"] = name
        if tags:
            data["tags"] = list(tags)
        return {"version": api_version, "data": data}

    def rent_instance(
        self,
        *,
        instance_type: str,
        datacenter: str | None = None,
        ssh_key_id: str | None = None,
        ssh_key_name: str | None = None,
        image_url: str = DEFAULT_UBUNTU_CUDA_IMAGE,
        cloudinit_url: str = DEFAULT_UBUNTU_CLOUDINIT_URL,
        cloudinit_user_data: str | None = None,
        docker_image: str | None = None,
        recipe: str | None = None,
        name: str | None = None,
        with_public_ip: bool = True,
        ports: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        boot_volume_id: str | None = None,
    ) -> str:
        """Rent one CloudRift instance, guarded by the strict ``max_attempts=1`` circuit breaker."""
        if self._rent_attempts >= self.max_attempts:
            raise RuntimeError(
                f"CloudRift rent circuit breaker tripped: already attempted {self._rent_attempts} "
                f"rental (max_attempts={self.max_attempts}). Refusing repeated cold boot."
            )
        self._rent_attempts += 1
        envelope = self.build_rent_payload(
            instance_type=instance_type,
            datacenter=datacenter,
            ssh_key_id=ssh_key_id,
            ssh_key_name=ssh_key_name,
            image_url=image_url,
            cloudinit_url=cloudinit_url,
            cloudinit_user_data=cloudinit_user_data,
            docker_image=docker_image,
            recipe=recipe,
            name=name,
            with_public_ip=with_public_ip,
            ports=ports,
            tags=tags,
            boot_volume_id=boot_volume_id,
            api_version=self.api_version,
        )
        resp_data = self._post("instances/rent", envelope["data"])
        instance_ids = resp_data.get("instance_ids") or []
        if not instance_ids:
            raise RuntimeError(f"CloudRift /instances/rent returned no instance_ids: {resp_data}")
        return str(instance_ids[0])

    def wait_for_ssh(
        self,
        instance_id: str,
        *,
        timeout_s: float = 600.0,
        poll_interval_s: float = 5.0,
        ssh_port: int = 22,
        with_public_ip: bool = True,
        tcp_probe: TcpProbeFn = _default_tcp_probe,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> SshTarget:
        """Poll instance status until ``Active`` and SSH TCP endpoint accepts connections."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            inst = self.get_instance(instance_id)
            if inst is not None:
                status = str(inst.get("status") or "")
                if status in TERMINAL_STATUSES:
                    raise RuntimeError(f"Instance {instance_id} entered terminal status {status!r}: {inst.get('failure')}")
                host, resolved_port = extract_ssh_endpoint(inst, default_port=ssh_port)
                if not with_public_ip:
                    # Port-forwarded VMs populate host_address before port_mappings/ready; never probe port 22 early.
                    if (
                        status == "Active"
                        and host
                        and _has_ssh_port_mapping(inst, ssh_port)
                        and _first_vm_ready(inst)
                        and tcp_probe(host, resolved_port, 5.0)
                    ):
                        return SshTarget(
                            instance_id=instance_id,
                            host=host,
                            port=resolved_port,
                            username=_extract_vm_username(inst),
                            status=status,
                        )
                else:
                    if status == "Active" and not host:
                        vms = inst.get("virtual_machines") or []
                        if any(isinstance(vm, Mapping) and vm.get("ready") and vm.get("state") == "Running" for vm in vms):
                            raise RuntimeError(
                                f"Instance {instance_id} is Active/Running with no inbound SSH endpoint "
                                "(host_address, port_mappings, and instructions are all absent; VM has no public IP)"
                            )
                    if status == "Active" and host and tcp_probe(host, resolved_port, 5.0):
                        return SshTarget(
                            instance_id=instance_id,
                            host=host,
                            port=resolved_port,
                            username=_extract_vm_username(inst),
                            status=status,
                        )
            sleep_fn(poll_interval_s)
        raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for SSH on instance {instance_id}")

    def wait_for_active(
        self,
        instance_id: str,
        *,
        timeout_s: float = 600.0,
        poll_interval_s: float = 5.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Poll instance status until ``Active`` (used by outbound cloudinit mode with no SSH)."""
        deadline = clock_fn() + timeout_s
        while clock_fn() < deadline:
            inst = self.get_instance(instance_id)
            if inst is not None:
                status = str(inst.get("status") or "")
                if status in TERMINAL_STATUSES:
                    raise RuntimeError(f"Instance {instance_id} entered terminal status {status!r}: {inst.get('failure')}")
                if status == "Active":
                    return inst
            sleep_fn(poll_interval_s)
        raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for instance {instance_id} to reach Active")

    def terminate_instance(
        self,
        instance_id: str,
        *,
        retries: int = 3,
        verify_timeout_s: float = 60.0,
        poll_interval_s: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Terminate ``instance_id`` with retries and verify disappearance from active instances."""
        last_exc: Exception | None = None
        for attempt in range(1, max(1, retries) + 1):
            try:
                self._post("instances/terminate", {"selector": {"ById": [instance_id]}})
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    sleep_fn(poll_interval_s)
        if last_exc is not None:
            raise RuntimeError(f"Failed to terminate CloudRift instance {instance_id} after {retries} attempts") from last_exc

        deadline = time.monotonic() + verify_timeout_s
        while time.monotonic() < deadline:
            inst = self.get_instance(instance_id)
            by_id_gone = inst is None or str(inst.get("status") or "") in TERMINAL_STATUSES
            if by_id_gone:
                active_ids = {str(x.get("id")) for x in self.list_active_instances()}
                if instance_id not in active_ids:
                    return
            sleep_fn(poll_interval_s)
        raise RuntimeError(f"CloudRift instance {instance_id} still active after {verify_timeout_s:.0f}s teardown verify")

    def terminate_and_verify(
        self,
        instance_id: str,
        *,
        retries: int = 3,
        verify_timeout_s: float = 60.0,
        poll_interval_s: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[dict[str, Any]]:
        """Terminate ``instance_id`` and return verified remaining active instances (must exclude ``instance_id``)."""
        self.terminate_instance(
            instance_id,
            retries=retries,
            verify_timeout_s=verify_timeout_s,
            poll_interval_s=poll_interval_s,
            sleep_fn=sleep_fn,
        )
        active = self.list_active_instances()
        if any(str(inst.get("id")) == instance_id for inst in active):
            raise RuntimeError(f"CloudRift instance {instance_id} still present in list_active_instances() after teardown")
        return active


def _format_availability_report(
    offers: Sequence[GpuOffer],
    *,
    active_instances: Sequence[Mapping[str, Any]],
    ssh_keys: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        f"CloudRift live inventory ({len(offers)} matching offers, {len(active_instances)} active instances, {len(ssh_keys)} SSH keys):",
    ]
    if not offers:
        lines.append("  (no live offers matched filters)")
    else:
        for o in offers:
            lines.append(
                f"  {o.brand_short:24s} | {o.variant_name:30s} | {o.gpu_count}x {o.vram_per_gpu_gb:5.1f}GB "
                f"| ${o.cost_per_hour_usd:6.2f}/hr | avail={o.available_nodes} "
                f"| pub_ip={o.public_ips_by_dc} | dcs={o.available_nodes_per_dc}"
            )
    if ssh_keys:
        lines.append("SSH keys:")
        for k in ssh_keys:
            lines.append(f"  {k.get('name', '?')} ({k.get('id', '?')})")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Read-only CLI helper for inspecting live CloudRift GPU stock at $0 cost."""
    parser = argparse.ArgumentParser(description="Inspect CloudRift live GPU availability ($0 read-only).")
    parser.add_argument("--check-availability", action="store_true", help="List live available GPUs, SSH keys, and active VMs.")
    parser.add_argument("--min-vram-gb", type=float, default=48.0, help="Minimum per-GPU VRAM in GB (default: 48).")
    parser.add_argument("--gpu-count", type=int, default=None, help="Optional exact GPU count filter (e.g. 2).")
    parser.add_argument("--include-sold-out", action="store_true", help="Also list catalog variants with 0 available nodes.")
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH, help="Path to CloudRift API key file.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.check_availability:
        parser.print_help()
        return 0

    client = CloudRiftClient(key_path=args.key_path)
    offers = client.find_available_gpus(
        min_vram_gb=args.min_vram_gb,
        gpu_count=args.gpu_count,
        only_available=not args.include_sold_out,
    )
    active = client.list_active_instances()
    keys = client.list_ssh_keys()
    sys.stdout.write(_format_availability_report(offers, active_instances=active, ssh_keys=keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
