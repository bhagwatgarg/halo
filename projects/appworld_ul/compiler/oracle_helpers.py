"""Helper code prepended to every oracle program: logins, auth arguments, page scanning and response unwrapping."""

from __future__ import annotations

from projects.appworld_ul.compiler.schema import WorldIR


def oracle_helper_lines(world_ir: WorldIR, apps_to_login: list[str]) -> list[str]:
    """Return lines defining ``prof``, ``tokens``, ``_ak(app)``, ``_unwrap_list``, ``_unwrap_obj`` and ``_scan_all(app, endpoint, **filters)``.

    ``_scan_all`` pages through list and search endpoints and calls any other endpoint once, as a list of rows.
    """
    camel = world_ir.naming_style == "camelCase"
    tk, pidx, plim = ("accessToken", "pageIndex", "pageLimit") if camel else ("access_token", "page_index", "page_limit")
    lines = ["prof = apis.supervisor.show_profile()", "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}", "tokens = {}"]
    for a in world_ir.apps:
        if a.name in apps_to_login and a.requires_login:
            lep = next((e.name for e in a.endpoints if e.kind == "login"), "login")
            user_expr = (
                "prof['phone_number']"
                if a.login_identifier == "phone_number"
                else (repr(world_ir.owner_profile.handle) if a.login_identifier == "username" else "prof['email']")
            )
            lines.extend([
                f"_res = apis.{a.name}.{lep}(username={user_expr}, password=creds[{a.name!r}]['password'])",
                f"tokens[{a.name!r}] = (_res.get('data', _res) if isinstance(_res, dict) and 'status' in _res else _res)[{tk!r}]",
            ])
    # Only paged endpoints take page params; any other list-like endpoint is read in one call.
    paged = sorted(
        (a.name, e.name)
        for a in world_ir.apps
        for e in a.endpoints
        if e.kind in ("list_paginated", "search")
        or (e.kind == "collection_membership" and e.membership_spec and e.membership_spec.action == "list")
        or (e.kind == "blob_store" and e.blob_spec and e.blob_spec.action == "list_path")
    )
    ps_map = ", ".join(f"{a.name!r}: {a.page_size or world_ir.page_size}" for a in world_ir.apps)
    lines.extend([
        f"def _ak(an): return {{{tk!r}: tokens[an]}} if an in tokens else {{}}",
        "def _unwrap_list(res):",
        "    if isinstance(res, list): return res, len(res) > 0",
        "    if isinstance(res, dict) and not ('status_code' in res and 'error' in res):",
        "        if 'items' in res: return res['items'], bool(res.get('has_more'))",
        "        if 'records' in res: return res['records'], res.get('next_page') is not None",
        "        if 'data' in res:",
        "            d = res['data']",
        "            return (d if isinstance(d, list) else [d]), bool(res.get('has_more'))",
        "    return [], False",
        "def _unwrap_obj(res): return res['data'] if isinstance(res, dict) and 'data' in res and 'status' in res else res",
        f"_app_ps = {{{ps_map}}}",
        f"_paged = {paged!r}",
        "def _scan_all(an, en, **kw):",
        "    if (an, en) not in _paged:",
        "        res = getattr(getattr(apis, an), en)(**{**_ak(an), **kw})",
        "        rows = _unwrap_list(res)[0]",
        "        ok = isinstance(res, dict) and res and not ('status_code' in res and 'error' in res)",
        "        return rows or ([_unwrap_obj(res)] if ok else [])",
        f"    out, pg, ps = [], 0, _app_ps.get(an, {world_ir.page_size})",
        "    while True:",
        f"        rows, more = _unwrap_list(getattr(getattr(apis, an), en)(**{{**_ak(an), **kw, {pidx!r}: pg, {plim!r}: ps}}))",
        "        if not rows: break",
        "        out.extend(rows)",
        "        if not more: break",
        "        pg += 1",
        "    return out",
    ])
    return lines


def with_oracle_helpers(world_ir: WorldIR, oracle_body: str) -> str:
    """Prepend the helper lines, every app logged in, to an authored oracle body."""
    return "\n".join([*oracle_helper_lines(world_ir, [a.name for a in world_ir.apps]), oracle_body])
