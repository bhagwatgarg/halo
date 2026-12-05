"""Read-only live-DB inspector for held-out AppWorld tasks (never mutates DB or exports raw instructions)."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from projects.appworld_ul.appworld_ul.runtime import (
    ensure_held_out_only,
    extract_scenario_id,
)

KNOWN_APP_NAMES: tuple[str, ...] = (
    "spotify",
    "venmo",
    "amazon",
    "gmail",
    "phone",
    "simple_note",
    "splitwise",
    "todoist",
    "file_system",
)

APP_DISPLAY_ALIASES: dict[str, tuple[str, ...]] = {
    "spotify": ("spotify", "playlist", "song", "album", "artist"),
    "venmo": ("venmo", "payment request", "social feed", "venmo balance"),
    "amazon": ("amazon", "order", "shopping", "cart", "wishlist"),
    "gmail": ("gmail", "email", "inbox", "draft"),
    "phone": ("phone", "text message", "phone number", "alarm", "contact", "sms"),
    "simple_note": ("simple note", "simple_note", "note"),
    "splitwise": ("splitwise", "split expense", "expense"),
    "todoist": ("todoist", "todo", "task"),
    "file_system": ("file system", "file_system", "~/"),
}

APP_MUTATION_CLAUSE_PATTERNS: dict[str, tuple[str, ...]] = {
    "spotify": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:like|unlike|follow|unfollow|download|queue|add|create|make|delete|remove|play|pause|save)\b[^.?!]*(?:\bspotify\b|\bsongs?\b|\balbums?\b|\bplaylists?\b|\bartists?\b|\bqueue\b)",
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)keep\s+going\s+to\s+the\s+(?:previous|next)\s+song\b",
    ),
    "venmo": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:send|transfer|pay)\b[^.?!]*?(?:\bmoney\b|\bfunds?\b|\$\d+|\bon\s+venmo\b)",
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:request|remind|like|unlike|approve|reject|create|delete)\b[^.?!]*?(?:\bpayment\s+requests?\b|\bvenmo\b|\btransactions?\b)",
    ),
    "amazon": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:place|order|buy|purchase|cancel|return|add|remove|create|delete|update)\b[^.?!]*\b(?:amazon|order|cart|wishlist|item|product)\b",
    ),
    "gmail": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:send|reply|forward|delete|archive|create|mark|star)\b[^.?!]*\b(?:emails?|gmail|drafts?|threads?)\b",
    ),
    "phone": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:send|reply|text|set|toggle|create|update|delete|add)\b[^.?!]*\b(?:phone\s+message|text\s+message|sms|alarm|contact)\b",
    ),
    "simple_note": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:create|write|edit|update|delete|append|pin|unpin)\b[^.?!]*\b(?:simple\s+note|note)\b",
    ),
    "splitwise": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:create|add|update|delete|settle|pay|split)\b[^.?!]*\b(?:splitwise|expense|split)\b",
    ),
    "todoist": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:create|add|update|delete|complete|reopen|close)\b[^.?!]*\b(?:todoist|task|todo|project)\b",
    ),
    "file_system": (
        r"(?:^|[.!?;,]\s*|(?:and|then)\s+)(?:export|create|write|move|copy|rename|delete|mkdir|save|prefix|add\s+the\s+prefix)\b[^.?!]*(?:\bfile\s+system\b|\bfile\s+names?\b|\bdirectory\b|\bfolder\b|~/|\btrash\b|\brecycle_bin\b|\barchive\b)",
    ),
}

_INTERROGATIVE_CLAUSE_RE = re.compile(
    r"^(?:how\s+(?:many|much|often|long|old|far)|what|who|whom|whose|which|when|where|why)\b",
    re.IGNORECASE,
)

# Realistic extra capabilities verified absent from AppWorld's actual API docs per app.
_CANDIDATE_UNSUPPORTED_CAPABILITIES: dict[str, tuple[tuple[str, str], ...]] = {
    "amazon": (
        ("gift_message_card", "printed gift message card with custom ribbon wrap"),
        ("price_drop_alert", "automatic price-drop SMS alert on the order"),
    ),
    "gmail": (
        ("schedule_send", "scheduled send for tomorrow morning at 8 AM"),
        ("read_receipt", "mandatory read-receipt tracking on the email"),
    ),
    "phone": (
        ("schedule_text", "scheduled SMS delivery for tomorrow at 9 AM"),
        ("call_recording_transcript", "automatic voice-call recording transcript export"),
    ),
    "venmo": (
        ("recurring_transfer", "automatic weekly recurring Venmo transfer rule"),
        ("tax_receipt_pdf", "downloadable tax-deductible PDF receipt attachment"),
    ),
    "spotify": (
        ("crossfade_mix", "custom 8-second lossless DJ crossfade transition"),
        ("lyrics_pdf_export", "synced lyrics PDF booklet export"),
    ),
    "simple_note": (
        ("pdf_export", "password-protected PDF export with watermark"),
        ("scheduled_reminder", "recurring push-notification reminder on the note"),
    ),
    "splitwise": (
        ("receipt_ocr_split", "automatic receipt OCR line-item scanner"),
        ("bank_auto_debit", "automatic bank-account auto-debit settlement"),
    ),
    "todoist": (
        ("gantt_chart_export", "interactive Gantt chart PDF export"),
        ("time_tracker_sync", "built-in Pomodoro time-tracking sync"),
    ),
    "file_system": (
        ("cloud_share_link", "public expiring cloud share link with password"),
        ("gpg_encrypt", "PGP public-key encryption on the exported files"),
    ),
}


@dataclass(frozen=True)
class LiveMetricFact:
    """One verified, user-scoped numeric metric from the live AppWorld SQLite DB."""

    app: str
    metric_name: str
    label: str
    value: float
    is_currency: bool = False
    is_integer: bool = True
    api_hint: str = ""
    entity_keywords: tuple[str, ...] = ()

    @property
    def evidence_token(self) -> str:
        if self.is_currency:
            return f"{self.value:.2f}"
        if self.is_integer:
            return str(int(round(self.value)))
        return f"{self.value:.2f}"


@dataclass(frozen=True)
class InspectedAppWorldTask:
    """Transient in-memory inspection of a held-out AppWorld task and its live user-scoped DB."""

    base_task_id: str
    split: str
    scenario_id: str
    frozen_now: str
    supervisor_profile: dict[str, Any]
    # Strictly transient in-memory authoring input — NEVER serialized into published overlay JSONL!
    original_instruction: str
    is_read_only: bool
    mutated_apps: tuple[str, ...]
    primary_app: str
    active_apps: tuple[str, ...]
    api_capabilities: dict[str, tuple[str, ...]]
    mutating_endpoints_by_app: dict[str, tuple[str, ...]]
    unsupported_capabilities: tuple[dict[str, str], ...]
    live_db_facts: dict[str, Any] = field(default_factory=dict)
    numeric_metrics: tuple[LiveMetricFact, ...] = ()
    difficulty: int = 0


def strip_quoted_literals(instruction: str) -> str:
    return re.sub(r'"[^"]*"', '""', instruction)


def analyze_instruction_apps(instruction: str) -> tuple[bool, tuple[str, ...], str, tuple[str, ...]]:
    """Infer ``(is_read_only, mutated_apps, primary_app, mentioned_apps)`` without loading ground truth."""
    unquoted = strip_quoted_literals(instruction)
    clauses = [c.strip() for c in re.split(r"[.?!]+", unquoted) if c.strip()]
    non_question_text = ". ".join(c for c in clauses if not _INTERROGATIVE_CLAUSE_RE.match(c))

    mutated: list[str] = []
    if non_question_text:
        for app_name, patterns in APP_MUTATION_CLAUSE_PATTERNS.items():
            if any(re.search(pat, non_question_text, re.IGNORECASE) for pat in patterns):
                mutated.append(app_name)

    lower = unquoted.lower()
    mention_scores: list[tuple[int, str]] = []
    for app_name, aliases in APP_DISPLAY_ALIASES.items():
        hits = sum(lower.count(alias) for alias in aliases)
        if hits > 0:
            mention_scores.append((hits, app_name))
    mention_scores.sort(reverse=True)
    mentioned = tuple(dict.fromkeys([*mutated, *(a for _, a in mention_scores)]))
    primary_ctx = mutated[0] if mutated else (mention_scores[0][1] if mention_scores else "phone")
    is_read_only = len(mutated) == 0
    return is_read_only, tuple(sorted(mutated)), primary_ctx, mentioned


def _find_app_user(mc: Any, app_name: str, prof: dict[str, Any]) -> Any:
    if app_name not in mc or "User" not in mc[app_name]:
        return None
    u_cls = mc[app_name]["User"]
    try:
        if app_name == "phone":
            return u_cls.find_one(phone_number=str(prof.get("phone_number") or ""))
        return u_cls.find_one(email=str(prof.get("email") or ""))
    except Exception:
        return None


def _safe_find_all(model_cls: Any, **kwargs: Any) -> list[Any]:
    try:
        return list(model_cls.find_all(**kwargs))
    except Exception:
        return []


def _parse_dt(val: Any) -> datetime | None:
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    if isinstance(val, str) and val.strip():
        try:
            return datetime.fromisoformat(val.strip().replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def _extract_live_db_facts(
    world: Any,
    prof: dict[str, Any],
    frozen_dt: datetime | None,
    relevant_apps: Sequence[str] | tuple[str, ...],
) -> tuple[dict[str, Any], tuple[LiveMetricFact, ...]]:
    """Read-only user-scoped SQLite/SQLModel inspection across all 9 AppWorld apps."""
    mc = world.task.model_collection
    facts: dict[str, Any] = {
        "contacts": [],
        "first_name_collisions": [],
        "emails": {},
        "amazon": {},
        "venmo": {},
        "spotify": {},
        "simple_note": {},
        "splitwise": {},
        "todoist": {},
        "file_system": {},
        "phone": {},
        "competing_candidates": {},
    }
    metrics: list[LiveMetricFact] = []
    rel_set = set(relevant_apps)

    # 1. Phone: contacts, alarms, first-name collisions
    phone_user = _find_app_user(mc, "phone", prof)
    if phone_user is not None:
        contacts = _safe_find_all(mc["phone"]["Contact"], user_id=phone_user.id)
        contact_rows = []
        first_counts: Counter[str] = Counter()
        for c in contacts:
            fn = str(getattr(c, "first_name", "") or "").strip()
            ln = str(getattr(c, "last_name", "") or "").strip()
            em = str(getattr(c, "email", "") or "").strip()
            ph = str(getattr(c, "phone_number", "") or "").strip()
            rel = str(getattr(c, "relationship", "") or "").strip()
            if fn:
                first_counts[fn.lower()] += 1
            contact_rows.append(
                {"first_name": fn, "last_name": ln, "full_name": f"{fn} {ln}".strip(), "email": em, "phone": ph, "relationship": rel}
            )
        collisions = [
            {
                "first_name": fn,
                "candidates": [r for r in contact_rows if r["first_name"].lower() == fn][:4],
            }
            for fn, cnt in first_counts.items()
            if cnt >= 2
        ]
        alarms = _safe_find_all(mc["phone"]["Alarm"], user_id=phone_user.id)
        facts["contacts"] = contact_rows[:30]
        facts["first_name_collisions"] = collisions[:6]
        facts["phone"] = {
            "contact_count": len(contact_rows),
            "alarm_count": len(alarms),
            "alarm_labels": [str(getattr(a, "label", "") or "") for a in alarms[:8]],
        }
        if collisions:
            facts["competing_candidates"]["phone_contacts"] = len(collisions[0]["candidates"])
        if len(contact_rows) >= 3:
            metrics.append(
                LiveMetricFact(
                    app="phone",
                    metric_name="contact_count",
                    label="phone contacts count",
                    value=float(len(contact_rows)),
                    is_integer=True,
                    api_hint="apis.phone.search_contacts",
                    entity_keywords=("contact", "contacts", "phone"),
                )
            )
        if len(alarms) >= 2:
            metrics.append(
                LiveMetricFact(
                    app="phone",
                    metric_name="alarm_count",
                    label="phone alarms count",
                    value=float(len(alarms)),
                    is_integer=True,
                    api_hint="apis.phone.show_alarms",
                    entity_keywords=("alarm", "alarms"),
                )
            )

    # 2. Venmo: balance, transactions, payment requests
    venmo_user = _find_app_user(mc, "venmo", prof)
    if venmo_user is not None:
        bal = float(getattr(venmo_user, "venmo_balance", 0.0) or 0.0)
        sent_tx = _safe_find_all(mc["venmo"]["Transaction"], sender_id=venmo_user.id)
        recv_tx = _safe_find_all(mc["venmo"]["Transaction"], receiver_id=venmo_user.id)
        facts["venmo"] = {
            "balance": round(bal, 2),
            "sent_count": len(sent_tx),
            "received_count": len(recv_tx),
        }
        if bal > 0:
            metrics.append(
                LiveMetricFact(
                    app="venmo",
                    metric_name="venmo_balance",
                    label="Venmo balance",
                    value=round(bal, 2),
                    is_currency=True,
                    is_integer=False,
                    api_hint="apis.venmo.show_profile",
                    entity_keywords=("venmo", "send", "pay", "money", "request", "balance", "transaction"),
                )
            )

    # 3. Amazon: cart total, order count
    amazon_user = _find_app_user(mc, "amazon", prof)
    if amazon_user is not None:
        cart_entries = _safe_find_all(mc["amazon"]["CartEntry"], user_id=amazon_user.id)
        orders = _safe_find_all(mc["amazon"]["Order"], user_id=amazon_user.id)
        wishlist = _safe_find_all(mc["amazon"]["WishListEntry"], user_id=amazon_user.id)
        cart_total = 0.0
        for ce in cart_entries:
            qty = int(getattr(ce, "quantity", 1) or 1)
            prod = mc["amazon"]["Product"].find_one(id=getattr(ce, "product_id", None))
            price = float(getattr(prod, "price", 0.0) or 0.0) if prod is not None else 0.0
            cart_total += price * qty
        facts["amazon"] = {
            "cart_count": len(cart_entries),
            "cart_total": round(cart_total, 2),
            "order_count": len(orders),
            "wishlist_count": len(wishlist),
        }
        if cart_total > 0:
            metrics.append(
                LiveMetricFact(
                    app="amazon",
                    metric_name="cart_total",
                    label="Amazon cart total",
                    value=round(cart_total, 2),
                    is_currency=True,
                    is_integer=False,
                    api_hint="apis.amazon.show_cart",
                    entity_keywords=("cart", "amazon", "buy", "checkout", "purchase"),
                )
            )
        if len(orders) >= 2:
            metrics.append(
                LiveMetricFact(
                    app="amazon",
                    metric_name="order_count",
                    label="Amazon orders count",
                    value=float(len(orders)),
                    is_integer=True,
                    api_hint="apis.amazon.show_orders",
                    entity_keywords=("order", "orders", "amazon", "return", "package", "delivery"),
                )
            )

    # 4. Spotify: playlists, library songs, followed artists
    spotify_user = _find_app_user(mc, "spotify", prof)
    if spotify_user is not None:
        playlists = _safe_find_all(mc["spotify"]["Playlist"], user_id=spotify_user.id)
        lib_songs = _safe_find_all(mc["spotify"]["UserLibrarySong"], user_id=spotify_user.id)
        followed = _safe_find_all(mc["spotify"]["UserArtistFollowing"], user_id=spotify_user.id)
        pl_titles = [str(getattr(p, "title", "") or "").strip() for p in playlists if getattr(p, "title", None)]
        facts["spotify"] = {
            "playlist_count": len(playlists),
            "playlist_titles": pl_titles[:12],
            "library_song_count": len(lib_songs),
            "followed_artist_count": len(followed),
        }
        if len(playlists) >= 2:
            facts["competing_candidates"]["spotify_playlists"] = len(playlists)
            metrics.append(
                LiveMetricFact(
                    app="spotify",
                    metric_name="playlist_count",
                    label="Spotify playlists count",
                    value=float(len(playlists)),
                    is_integer=True,
                    api_hint="apis.spotify.show_playlist_library",
                    entity_keywords=("playlist", "playlists", "spotify"),
                )
            )
        if len(lib_songs) >= 3:
            metrics.append(
                LiveMetricFact(
                    app="spotify",
                    metric_name="library_song_count",
                    label="Spotify library song count",
                    value=float(len(lib_songs)),
                    is_integer=True,
                    api_hint="apis.spotify.show_song_library",
                    entity_keywords=("song", "songs", "track", "music", "album", "artist", "spotify", "library"),
                )
            )

    # 5. Simple Note: notes
    sn_user = _find_app_user(mc, "simple_note", prof)
    if sn_user is not None:
        notes = _safe_find_all(mc["simple_note"]["Note"], user_id=sn_user.id)
        titles = [str(getattr(n, "title", "") or "").strip() for n in notes if getattr(n, "title", None)]
        facts["simple_note"] = {"note_count": len(notes), "note_titles": titles[:12]}
        if len(notes) >= 2:
            facts["competing_candidates"]["simple_note_notes"] = len(notes)
            metrics.append(
                LiveMetricFact(
                    app="simple_note",
                    metric_name="note_count",
                    label="Simple Note notes count",
                    value=float(len(notes)),
                    is_integer=True,
                    api_hint="apis.simple_note.show_notes",
                    entity_keywords=("note", "notes", "simple note"),
                )
            )

    # 6. Splitwise: groups, expenses
    sw_user = _find_app_user(mc, "splitwise", prof)
    if sw_user is not None:
        memberships = _safe_find_all(mc["splitwise"]["GroupMember"], user_id=sw_user.id)
        group_ids = {getattr(m, "group_id", None) for m in memberships}
        groups = [g for g in mc["splitwise"]["Group"].all() if getattr(g, "id", None) in group_ids]
        shares = _safe_find_all(mc["splitwise"]["ExpenseShare"], user_id=sw_user.id)
        facts["splitwise"] = {
            "group_count": len(groups),
            "group_names": [str(getattr(g, "name", "") or "") for g in groups[:8]],
            "expense_share_count": len(shares),
        }
        if len(groups) >= 2:
            metrics.append(
                LiveMetricFact(
                    app="splitwise",
                    metric_name="group_count",
                    label="Splitwise groups count",
                    value=float(len(groups)),
                    is_integer=True,
                    api_hint="apis.splitwise.show_groups",
                    entity_keywords=("group", "groups", "splitwise", "expense", "split"),
                )
            )

    # 7. Todoist: projects, tasks
    td_user = _find_app_user(mc, "todoist", prof)
    if td_user is not None:
        projects = _safe_find_all(mc["todoist"]["Project"], user_id=td_user.id)
        tasks = _safe_find_all(mc["todoist"]["Task"], user_id=td_user.id)
        facts["todoist"] = {
            "project_count": len(projects),
            "project_names": [str(getattr(p, "name", "") or "") for p in projects[:8]],
            "task_count": len(tasks),
        }
        if len(tasks) >= 2:
            metrics.append(
                LiveMetricFact(
                    app="todoist",
                    metric_name="task_count",
                    label="Todoist tasks count",
                    value=float(len(tasks)),
                    is_integer=True,
                    api_hint="apis.todoist.show_tasks",
                    entity_keywords=("task", "tasks", "todo", "todoist", "project"),
                )
            )

    # 8. File System: directories, files
    fs_user = _find_app_user(mc, "file_system", prof)
    if fs_user is not None:
        dirs = _safe_find_all(mc["file_system"]["Directory"], user_id=fs_user.id)
        files = _safe_find_all(mc["file_system"]["File"], user_id=fs_user.id)
        dir_paths = [str(getattr(d, "path", "") or "").strip() for d in dirs if getattr(d, "path", None)]
        facts["file_system"] = {
            "directory_count": len(dirs),
            "directory_paths": dir_paths[:12],
            "file_count": len(files),
        }
        if len(files) >= 2:
            metrics.append(
                LiveMetricFact(
                    app="file_system",
                    metric_name="file_count",
                    label="file system files count",
                    value=float(len(files)),
                    is_integer=True,
                    api_hint="apis.file_system.show_directory",
                    entity_keywords=("file", "files", "folder", "directory", "~/"),
                )
            )

    # 9. Gmail: emails (scoped to sender/receiver via UserEmailThread)
    gm_user = _find_app_user(mc, "gmail", prof)
    if gm_user is not None:
        threads = _safe_find_all(mc["gmail"]["UserEmailThread"], user_id=gm_user.id)
        this_week = 0
        last_week = 0
        if frozen_dt is not None:
            week_ago = frozen_dt - timedelta(days=7)
            two_weeks_ago = frozen_dt - timedelta(days=14)
            for th in threads:
                dt = _parse_dt(getattr(th, "updated_at", None) or getattr(th, "created_at", None))
                if dt is None:
                    continue
                if dt >= week_ago:
                    this_week += 1
                elif dt >= two_weeks_ago:
                    last_week += 1
        facts["emails"] = {
            "thread_count": len(threads),
            "this_week_threads": this_week,
            "last_week_threads": last_week,
        }
        if len(threads) >= 3:
            metrics.append(
                LiveMetricFact(
                    app="gmail",
                    metric_name="email_thread_count",
                    label="Gmail email threads count",
                    value=float(len(threads)),
                    is_integer=True,
                    api_hint="apis.gmail.search_email_threads",
                    entity_keywords=("email", "emails", "gmail", "inbox", "thread", "message", "draft"),
                )
            )

    # Prioritize 1-call exact metrics (currency / small non-paginated counts) in apps mentioned in the task.
    exact_1call = {"venmo_balance", "cart_total", "playlist_count", "alarm_count", "group_count"}
    metrics.sort(
        key=lambda m: (
            0 if m.app in rel_set else 1,
            0 if m.metric_name in exact_1call else 1,
            0 if m.is_currency else 1,
            m.app,
            m.metric_name,
        )
    )
    return facts, tuple(metrics)


_INSPECT_CACHE: dict[tuple[str, str, str], InspectedAppWorldTask] = {}


def inspect_appworld_task(
    base_task_id: str,
    *,
    split: str = "dev",
    data_root: Path | str | None = None,
) -> InspectedAppWorldTask:
    """Open a real held-out AppWorld task read-only in a temp experiment dir, inspect live DB, and close cleanly."""
    root = ensure_held_out_only(split, base_task_id, data_root)
    cache_key = (str(root), split, base_task_id)
    if cache_key in _INSPECT_CACHE:
        return _INSPECT_CACHE[cache_key]

    from appworld import AppWorld, update_root  # noqa: PLC0415
    from appworld.common.path_store import path_store  # noqa: PLC0415

    update_root(str(root))
    exp_name = f"inspect_{base_task_id}_{uuid.uuid4().hex[:8]}"
    exp_dir = Path(path_store.experiment_outputs) / exp_name

    world = AppWorld(task_id=base_task_id, experiment_name=exp_name)
    try:
        original_instruction = str(world.task.instruction)
        frozen_dt_raw = getattr(world.task, "datetime", None)
        frozen_dt = _parse_dt(frozen_dt_raw)
        frozen_now = frozen_dt.isoformat() if frozen_dt is not None else str(frozen_dt_raw or "")
        prof = dict(world.apis.supervisor.show_profile())

        is_read_only, mutated_apps, primary_app, mentioned_apps = analyze_instruction_apps(original_instruction)

        api_capabilities: dict[str, tuple[str, ...]] = {}
        mutating_by_app: dict[str, tuple[str, ...]] = {}
        for entry in world.apis.api_docs.show_app_descriptions():
            app_name = str(entry["name"])
            if app_name in ("api_docs", "supervisor"):
                continue
            descs = world.apis.api_docs.show_api_descriptions(app_name=app_name)
            ep_names: list[str] = []
            mut_names: list[str] = []
            for ep in descs:
                ename = str(ep["name"])
                ep_names.append(ename)
                if ename in ("login", "logout"):
                    continue
                doc = world.apis.api_docs.show_api_doc(app_name=app_name, api_name=ename)
                if str(doc.get("method", "GET")).upper() in ("POST", "PUT", "PATCH", "DELETE"):
                    mut_names.append(ename)
            api_capabilities[app_name] = tuple(ep_names)
            mutating_by_app[app_name] = tuple(mut_names)

        # Verify unsupported extra capabilities are truly absent from api_docs.
        unsupported: list[dict[str, str]] = []
        candidate_apps = list(dict.fromkeys([*mutated_apps, primary_app, *mentioned_apps]))
        for app_name in candidate_apps:
            existing = " ".join(api_capabilities.get(app_name, ())).lower()
            for cap_id, cap_desc in _CANDIDATE_UNSUPPORTED_CAPABILITIES.get(app_name, ()):
                toks = [t for t in cap_id.split("_") if len(t) >= 4]
                if not all(t in existing for t in toks):
                    unsupported.append({"app": app_name, "capability_id": cap_id, "description": cap_desc})

        live_db_facts, numeric_metrics = _extract_live_db_facts(world, prof, frozen_dt, mentioned_apps)
        active_apps = tuple(dict.fromkeys([*mutated_apps, primary_app, *mentioned_apps]))
        difficulty = 0
        meta_path = root / "data" / "tasks" / base_task_id / "ground_truth" / "metadata.json"
        if meta_path.is_file():
            try:
                difficulty = int(json.loads(meta_path.read_text(encoding="utf-8")).get("difficulty", 0) or 0)
            except Exception:
                difficulty = 0
        result = InspectedAppWorldTask(
            base_task_id=base_task_id,
            split=split,
            scenario_id=extract_scenario_id(base_task_id),
            frozen_now=frozen_now,
            supervisor_profile=prof,
            original_instruction=original_instruction,
            is_read_only=is_read_only,
            mutated_apps=mutated_apps,
            primary_app=primary_app,
            active_apps=active_apps,
            api_capabilities=api_capabilities,
            mutating_endpoints_by_app=mutating_by_app,
            unsupported_capabilities=tuple(unsupported),
            live_db_facts=live_db_facts,
            numeric_metrics=numeric_metrics,
            difficulty=difficulty,
        )
        _INSPECT_CACHE[cache_key] = result
        return result
    finally:
        world.close()
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)
