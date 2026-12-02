"""Clean-room, IP-safe synthetic SQLite applications and multi-step task generator."""

import hashlib
import json
import random
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

APPWORLD_RESERVED_APPS = frozenset(
    {
        "amazon",
        "gmail",
        "phone",
        "venmo",
        "spotify",
        "todoist",
        "splitwise",
        "simple_note",
        "file_system",
    }
)

APP_DESCRIPTIONS: dict[str, str] = {
    "notice_board": "Internal operations bulletin board for policy memos, advisories, and acknowledgements.",
    "clinic_desk": "Outpatient clinic scheduling, patient charts, prescriptions, and copay billing system.",
    "fleet_ops": "Commercial vehicle fleet dispatch, repair work orders, drivers, and fuel card controls.",
    "library_hub": "Public lending library catalog, patron holds, loans, and late-fee ledger.",
    "grant_portal": "Research grant administration, budget line allocations, milestones, and reimbursements.",
    "lab_inventory": "Wet-lab chemical reagent inventory, cold-storage freezers, permits, and restock orders.",
    "campus_housing": "University residence halls, room swap requests, keycards, meal plans, and tickets.",
    "freight_dock": "Marine and intermodal freight terminal shipments, manifests, dock bays, and customs holds.",
    "energy_grid": "Regional electrical substation load balancing, smart meters, and outage alert management.",
    "civic_permits": "Municipal building permit applications, safety inspections, and fee assessments.",
    "agro_greenhouse": "Controlled-environment greenhouse bays, soil moisture sensors, and crop harvest logs.",
    "transit_rail": "Regional commuter rail schedules, station platforms, dispatch holds, and corridor incidents.",
}


@dataclass(frozen=True)
class EndpointDoc:
    """AppWorld-compatible endpoint schema metadata for ``apis.api_docs``."""

    app_name: str
    api_name: str
    method: str
    path: str
    description: str
    parameters: tuple[dict[str, Any], ...]
    response_schemas: dict[str, Any]
    is_mutating: bool

    def to_doc_dict(self) -> dict[str, Any]:
        return {
            "app_name": self.app_name,
            "api_name": self.api_name,
            "path": self.path,
            "method": self.method,
            "description": self.description,
            "parameters": [dict(p) for p in self.parameters],
            "response_schemas": dict(self.response_schemas),
        }


def _param(
    name: str,
    ptype: str = "string",
    *,
    required: bool = True,
    description: str = "",
    default: Any = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "type": ptype,
        "required": required,
        "description": description,
        "default": default,
        "constraints": [],
    }


def _token_param(app_name: str) -> dict[str, Any]:
    return _param("access_token", "string", required=True, description=f"Session token from {app_name}.login().")


def _page_params() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _param("page_index", "integer", required=False, description="0-based page index.", default=0),
        _param("page_limit", "integer", required=False, description="Items per page (1..20).", default=5),
    )


class SyntheticApp:
    """Base SQLite-backed synthetic application exposing authenticated, paginated endpoints."""

    app_name: str = ""
    tables: tuple[str, ...] = ()

    def __init__(self, conn: sqlite3.Connection, rng: random.Random, supervisor_profile: dict[str, Any]) -> None:
        self._conn = conn
        self._rng = rng
        self._profile = supervisor_profile
        self._tokens: dict[str, str] = {}
        self._credentials: dict[str, str] = {}
        self._endpoints: dict[str, tuple[EndpointDoc, Callable[..., Any]]] = {}
        self._init_schema_and_seed()
        self._register_endpoints()

    def _init_schema_and_seed(self) -> None:
        raise NotImplementedError

    def _register_endpoints(self) -> None:
        raise NotImplementedError

    def register(self, doc: EndpointDoc, fn: Callable[..., Any]) -> None:
        self._endpoints[doc.api_name] = (doc, fn)

    @property
    def credentials(self) -> dict[str, str]:
        return dict(self._credentials)

    def endpoint_names(self) -> list[str]:
        return list(self._endpoints.keys())

    def describe_endpoints(self) -> list[dict[str, str]]:
        return [{"name": doc.api_name, "description": doc.description} for doc, _ in self._endpoints.values()]

    def get_doc(self, api_name: str) -> dict[str, Any]:
        if api_name not in self._endpoints:
            raise ValueError(f"Unknown endpoint {self.app_name}.{api_name}")
        return self._endpoints[api_name][0].to_doc_dict()

    def is_mutating(self, api_name: str) -> bool:
        if api_name not in self._endpoints:
            return False
        return self._endpoints[api_name][0].is_mutating

    def call(self, api_name: str, **kwargs: Any) -> Any:
        if api_name not in self._endpoints:
            raise AttributeError(f"App {self.app_name!r} has no endpoint {api_name!r}")
        _, fn = self._endpoints[api_name]
        return fn(**kwargs)

    def _require_auth(self, access_token: str) -> str:
        email = self._tokens.get(access_token)
        if not email:
            raise PermissionError(f"Invalid or expired access_token for {self.app_name}")
        return email

    def _register_auth_endpoints(self, prefix: str) -> None:
        email = str(self._profile["email"])
        password = f"{prefix[:3]}{self._rng.randint(1000, 9999)}!"
        self._credentials = {"account_name": self.app_name, "email": email, "password": password}

        def login(username: str, password: str) -> dict[str, str]:
            if username != self._credentials["email"] or password != self._credentials["password"]:
                raise PermissionError(f"Invalid credentials for {self.app_name}")
            digest = hashlib.sha256(f"{self.app_name}:{username}:{len(self._tokens)}".encode()).hexdigest()[:20]
            token = f"tok_{self.app_name}_{digest}"
            self._tokens[token] = username
            return {"access_token": token, "token_type": "bearer"}

        def logout(access_token: str) -> dict[str, bool]:
            self._tokens.pop(access_token, None)
            return {"logged_out": True}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="login",
                method="POST",
                path=f"/{self.app_name}/auth/login",
                description=f"Authenticate to {self.app_name} and obtain an access_token.",
                parameters=(
                    _param("username", "string", description="Your account email."),
                    _param("password", "string", description="Account password."),
                ),
                response_schemas={"success": {"access_token": "string", "token_type": "string"}},
                is_mutating=False,
            ),
            login,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="logout",
                method="POST",
                path=f"/{self.app_name}/auth/logout",
                description=f"Invalidate a {self.app_name} session token.",
                parameters=(_token_param(self.app_name),),
                response_schemas={"success": {"logged_out": True}},
                is_mutating=False,
            ),
            logout,
        )

    @staticmethod
    def _paginate(rows: list[dict[str, Any]], page_index: int, page_limit: int) -> list[dict[str, Any]]:
        if page_index < 0 or page_limit < 1 or page_limit > 20:
            raise ValueError(f"Invalid pagination parameters: page_index={page_index}, page_limit={page_limit}")
        start = page_index * page_limit
        return rows[start : start + page_limit]

    @staticmethod
    def _rows_to_dicts(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
        cols = [col[0] for col in cursor.description]
        return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]


class NoticeBoardApp(SyntheticApp):
    """Internal operations bulletin board storing memos and policy advisories."""

    app_name = "notice_board"
    tables = ("nb_notices", "nb_acks")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS nb_notices (
                notice_id TEXT PRIMARY KEY,
                tag TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                priority TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS nb_acks (
                ack_id INTEGER PRIMARY KEY AUTOINCREMENT,
                notice_id TEXT NOT NULL,
                acknowledged_by TEXT NOT NULL
            );
            """
        )
        seed_notices = [
            ("NB-101", "ops", "Weekly Shift Handoff", "Standard shift logs are archived Fridays.", "low", 0),
            ("NB-102", "it", "VPN Maintenance Window", "Scheduled restart Sunday 02:00 UTC.", "low", 0),
        ]
        self._conn.executemany(
            "INSERT INTO nb_notices (notice_id, tag, title, body, priority, archived) VALUES (?, ?, ?, ?, ?, ?)",
            seed_notices,
        )
        self._conn.commit()

    def add_notice(self, notice_id: str, tag: str, title: str, body: str, priority: str = "high") -> None:
        self._conn.execute(
            "INSERT INTO nb_notices (notice_id, tag, title, body, priority, archived) VALUES (?, ?, ?, ?, ?, 0)",
            (notice_id, tag, title, body, priority),
        )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("nb")

        def list_notices(
            access_token: str,
            tag: str | None = None,
            include_archived: bool = False,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT notice_id, tag, title, body, priority, archived FROM nb_notices WHERE 1=1"
            args: list[Any] = []
            if not include_archived:
                sql += " AND archived = 0"
            if tag:
                sql += " AND tag = ?"
                args.append(tag)
            sql += " ORDER BY notice_id"
            cur = self._conn.execute(sql, args)
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def post_notice(access_token: str, notice_id: str, tag: str, title: str, body: str) -> dict[str, Any]:
            self._require_auth(access_token)
            self._conn.execute(
                "INSERT INTO nb_notices (notice_id, tag, title, body, priority, archived) VALUES (?, ?, ?, ?, 'normal', 0)",
                (notice_id, tag, title, body),
            )
            self._conn.commit()
            return {"notice_id": notice_id, "posted": True}

        def acknowledge_notice(access_token: str, notice_id: str) -> dict[str, Any]:
            email = self._require_auth(access_token)
            row = self._conn.execute("SELECT notice_id FROM nb_notices WHERE notice_id = ?", (notice_id,)).fetchone()
            if row is None:
                raise ValueError(f"Notice {notice_id!r} not found")
            self._conn.execute(
                "INSERT INTO nb_acks (notice_id, acknowledged_by) VALUES (?, ?)",
                (notice_id, email),
            )
            self._conn.commit()
            return {"notice_id": notice_id, "acknowledged": True}

        def archive_notice(access_token: str, notice_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE nb_notices SET archived = 1 WHERE notice_id = ?", (notice_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Notice {notice_id!r} not found")
            self._conn.commit()
            return {"notice_id": notice_id, "archived": True}

        def get_notice(access_token: str, notice_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT notice_id, tag, title, body, priority, archived FROM nb_notices WHERE notice_id = ?",
                (notice_id,),
            )
            rows = self._rows_to_dicts(cur)
            if not rows:
                raise ValueError(f"Notice {notice_id!r} not found")
            return rows[0]

        def search_notices(
            access_token: str,
            query: str,
            include_archived: bool = False,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT notice_id, tag, title, body, priority, archived FROM nb_notices WHERE (title LIKE ? OR body LIKE ?)"
            like_q = f"%{query}%"
            args: list[Any] = [like_q, like_q]
            if not include_archived:
                sql += " AND archived = 0"
            sql += " ORDER BY notice_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_acks(
            access_token: str,
            notice_id: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT ack_id, notice_id, acknowledged_by FROM nb_acks WHERE 1=1"
            args: list[Any] = []
            if notice_id:
                sql += " AND notice_id = ?"
                args.append(notice_id)
            sql += " ORDER BY ack_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_notices",
                method="GET",
                path="/notice_board/notices",
                description="List bulletin notices with optional tag filter and pagination.",
                parameters=(
                    _token_param(self.app_name),
                    _param("tag", "string", required=False, description="Optional tag filter.", default=None),
                    _param(
                        "include_archived", "boolean", required=False, description="Include archived.", default=False
                    ),
                    *_page_params(),
                ),
                response_schemas={
                    "success": [{"notice_id": "string", "tag": "string", "title": "string", "body": "string"}]
                },
                is_mutating=False,
            ),
            list_notices,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="post_notice",
                method="POST",
                path="/notice_board/notices",
                description="Post a new operational bulletin notice.",
                parameters=(
                    _token_param(self.app_name),
                    _param("notice_id", "string"),
                    _param("tag", "string"),
                    _param("title", "string"),
                    _param("body", "string"),
                ),
                response_schemas={"success": {"notice_id": "string", "posted": True}},
                is_mutating=True,
            ),
            post_notice,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="acknowledge_notice",
                method="POST",
                path="/notice_board/notices/ack",
                description="Record supervisor acknowledgement for a notice.",
                parameters=(_token_param(self.app_name), _param("notice_id", "string")),
                response_schemas={"success": {"notice_id": "string", "acknowledged": True}},
                is_mutating=True,
            ),
            acknowledge_notice,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="archive_notice",
                method="PATCH",
                path="/notice_board/notices/archive",
                description="Archive an existing notice.",
                parameters=(_token_param(self.app_name), _param("notice_id", "string")),
                response_schemas={"success": {"notice_id": "string", "archived": True}},
                is_mutating=True,
            ),
            archive_notice,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_notice",
                method="GET",
                path="/notice_board/notices/detail",
                description="Fetch a single operational notice by notice_id.",
                parameters=(_token_param(self.app_name), _param("notice_id", "string")),
                response_schemas={
                    "success": {"notice_id": "string", "tag": "string", "title": "string", "body": "string"}
                },
                is_mutating=False,
            ),
            get_notice,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="search_notices",
                method="GET",
                path="/notice_board/notices/search",
                description="Search bulletin notices by keyword in title or body.",
                parameters=(
                    _token_param(self.app_name),
                    _param("query", "string"),
                    _param("include_archived", "boolean", required=False, default=False),
                    *_page_params(),
                ),
                response_schemas={"success": [{"notice_id": "string", "title": "string"}]},
                is_mutating=False,
            ),
            search_notices,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_acks",
                method="GET",
                path="/notice_board/acks",
                description="List recorded bulletin acknowledgements.",
                parameters=(
                    _token_param(self.app_name),
                    _param("notice_id", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"ack_id": 1, "notice_id": "string", "acknowledged_by": "string"}]},
                is_mutating=False,
            ),
            list_acks,
        )


class ClinicDeskApp(SyntheticApp):
    """Outpatient clinic appointments, prescriptions, and copay invoice operations."""

    app_name = "clinic_desk"
    tables = ("cd_appointments", "cd_invoices", "cd_prescriptions")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cd_appointments (
                appt_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                doctor_name TEXT NOT NULL,
                department TEXT NOT NULL,
                slot_date TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cd_invoices (
                invoice_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cd_prescriptions (
                rx_id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                medication TEXT NOT NULL,
                dosage_mg INTEGER NOT NULL
            );
            """
        )
        depts = ["cardiology", "dermatology", "orthopedics", "neurology"]
        doctors = ["Dr. Patel", "Dr. Okafor", "Dr. Lindqvist", "Dr. Morales"]
        patients = [
            "Mira Vance",
            "Owen Delgado",
            "Tessa Lind",
            "Nolan Kapoor",
            "Sora Takahashi",
            "Caleb Cho",
            "Iris Novak",
            "Hector Cruz",
            "Gideon Park",
            "Elena Moss",
        ]
        appts = []
        invs = []
        for idx in range(10):
            aid = f"APT-{100 + idx}"
            pat = patients[idx]
            doc = doctors[idx % len(doctors)]
            dept = depts[idx % len(depts)]
            status = "scheduled" if idx < 8 else "completed"
            appts.append((aid, pat, doc, dept, f"2026-12-{10 + idx:02d}", status))
            invs.append((f"INV-{200 + idx}", pat, float(25 + (idx % 4) * 15), "unpaid" if idx % 2 == 0 else "paid"))
        self._conn.executemany(
            "INSERT INTO cd_appointments VALUES (?, ?, ?, ?, ?, ?)",
            appts,
        )
        self._conn.executemany("INSERT INTO cd_invoices VALUES (?, ?, ?, ?)", invs)
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("clinic")

        def list_appointments(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT appt_id, patient_name, doctor_name, department, slot_date, status FROM cd_appointments WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY appt_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_invoices(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT invoice_id, patient_name, amount_usd, status FROM cd_invoices WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY invoice_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def book_appointment(
            access_token: str,
            appt_id: str,
            patient_name: str,
            doctor_name: str,
            department: str,
            slot_date: str,
        ) -> dict[str, Any]:
            self._require_auth(access_token)
            self._conn.execute(
                "INSERT INTO cd_appointments VALUES (?, ?, ?, ?, ?, 'scheduled')",
                (appt_id, patient_name, doctor_name, department, slot_date),
            )
            self._conn.commit()
            return {"appt_id": appt_id, "status": "scheduled"}

        def cancel_appointment(access_token: str, appt_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE cd_appointments SET status = 'cancelled' WHERE appt_id = ?", (appt_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Appointment {appt_id!r} not found")
            self._conn.commit()
            return {"appt_id": appt_id, "status": "cancelled"}

        def issue_prescription(
            access_token: str, patient_name: str, medication: str, dosage_mg: int
        ) -> dict[str, Any]:
            self._require_auth(access_token)
            if dosage_mg <= 0:
                raise ValueError("dosage_mg must be positive")
            cur = self._conn.execute(
                "INSERT INTO cd_prescriptions (patient_name, medication, dosage_mg) VALUES (?, ?, ?)",
                (patient_name, medication, dosage_mg),
            )
            self._conn.commit()
            return {"rx_id": cur.lastrowid, "patient_name": patient_name, "medication": medication}

        def charge_copay(access_token: str, invoice_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT status, amount_usd FROM cd_invoices WHERE invoice_id = ?", (invoice_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Invoice {invoice_id!r} not found")
            if row[0] == "paid":
                raise ValueError(f"Invoice {invoice_id!r} is already paid")
            self._conn.execute("UPDATE cd_invoices SET status = 'paid' WHERE invoice_id = ?", (invoice_id,))
            self._conn.commit()
            return {"invoice_id": invoice_id, "amount_usd": row[1], "status": "paid"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_appointments",
                method="GET",
                path="/clinic_desk/appointments",
                description="List clinic appointments with optional status filter and pagination.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"appt_id": "string", "patient_name": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_appointments,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_invoices",
                method="GET",
                path="/clinic_desk/invoices",
                description="List patient copay invoices with pagination.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"invoice_id": "string", "amount_usd": 25.0, "status": "string"}]},
                is_mutating=False,
            ),
            list_invoices,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="book_appointment",
                method="POST",
                path="/clinic_desk/appointments",
                description="Book a new outpatient clinic appointment.",
                parameters=(
                    _token_param(self.app_name),
                    _param("appt_id", "string"),
                    _param("patient_name", "string"),
                    _param("doctor_name", "string"),
                    _param("department", "string"),
                    _param("slot_date", "string"),
                ),
                response_schemas={"success": {"appt_id": "string", "status": "scheduled"}},
                is_mutating=True,
            ),
            book_appointment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="cancel_appointment",
                method="PATCH",
                path="/clinic_desk/appointments/cancel",
                description="Cancel a scheduled appointment by ID.",
                parameters=(_token_param(self.app_name), _param("appt_id", "string")),
                response_schemas={"success": {"appt_id": "string", "status": "cancelled"}},
                is_mutating=True,
            ),
            cancel_appointment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="issue_prescription",
                method="POST",
                path="/clinic_desk/prescriptions",
                description="Issue a medication prescription for a patient.",
                parameters=(
                    _token_param(self.app_name),
                    _param("patient_name", "string"),
                    _param("medication", "string"),
                    _param("dosage_mg", "integer"),
                ),
                response_schemas={"success": {"rx_id": 1, "patient_name": "string"}},
                is_mutating=True,
            ),
            issue_prescription,
        )

        def get_appointment(access_token: str, appt_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT appt_id, patient_name, doctor_name, department, slot_date, status FROM cd_appointments WHERE appt_id = ?",
                (appt_id,),
            )
            rows = self._rows_to_dicts(cur)
            if not rows:
                raise ValueError(f"Appointment {appt_id!r} not found")
            return rows[0]

        def reschedule_appointment(access_token: str, appt_id: str, slot_date: str) -> dict[str, Any]:
            self._require_auth(access_token)
            if not slot_date.strip():
                raise ValueError("slot_date must be non-empty")
            cur = self._conn.execute(
                "UPDATE cd_appointments SET slot_date = ?, status = 'scheduled' WHERE appt_id = ?",
                (slot_date, appt_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Appointment {appt_id!r} not found")
            self._conn.commit()
            return {"appt_id": appt_id, "slot_date": slot_date, "status": "scheduled"}

        def list_prescriptions(
            access_token: str,
            patient_name: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT rx_id, patient_name, medication, dosage_mg FROM cd_prescriptions WHERE 1=1"
            args: list[Any] = []
            if patient_name:
                sql += " AND patient_name = ?"
                args.append(patient_name)
            sql += " ORDER BY rx_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="charge_copay",
                method="POST",
                path="/clinic_desk/invoices/charge",
                description="Charge an unpaid copay invoice.",
                parameters=(_token_param(self.app_name), _param("invoice_id", "string")),
                response_schemas={"success": {"invoice_id": "string", "status": "paid"}},
                is_mutating=True,
            ),
            charge_copay,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_appointment",
                method="GET",
                path="/clinic_desk/appointments/detail",
                description="Fetch a single appointment by appt_id.",
                parameters=(_token_param(self.app_name), _param("appt_id", "string")),
                response_schemas={"success": {"appt_id": "string", "patient_name": "string", "status": "string"}},
                is_mutating=False,
            ),
            get_appointment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reschedule_appointment",
                method="PATCH",
                path="/clinic_desk/appointments/reschedule",
                description="Move an appointment to a new slot_date.",
                parameters=(_token_param(self.app_name), _param("appt_id", "string"), _param("slot_date", "string")),
                response_schemas={"success": {"appt_id": "string", "slot_date": "string", "status": "scheduled"}},
                is_mutating=True,
            ),
            reschedule_appointment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_prescriptions",
                method="GET",
                path="/clinic_desk/prescriptions",
                description="List issued prescriptions with optional patient filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("patient_name", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"rx_id": 1, "patient_name": "string", "medication": "string"}]},
                is_mutating=False,
            ),
            list_prescriptions,
        )


class FleetOpsApp(SyntheticApp):
    """Commercial vehicle dispatch, repair work orders, and fuel card management."""

    app_name = "fleet_ops"
    tables = ("fo_vehicles", "fo_work_orders", "fo_fuel_cards")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fo_vehicles (
                vehicle_id TEXT PRIMARY KEY,
                driver_name TEXT NOT NULL,
                mileage_since_service INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fo_work_orders (
                order_id TEXT PRIMARY KEY,
                vehicle_id TEXT NOT NULL,
                estimated_cost REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fo_fuel_cards (
                card_id TEXT PRIMARY KEY,
                vehicle_id TEXT NOT NULL,
                monthly_limit REAL NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        drivers = ["R. Alvarez", "K. Mensah", "B. Kowalski", "D. Nguyen", "M. Osei", "P. Lind", "S. Gupta"]
        for i in range(7):
            vid = f"VAN-{10 + i}"
            mileage = 6200 + i * 1100
            self._conn.execute("INSERT INTO fo_vehicles VALUES (?, ?, ?, 'active')", (vid, drivers[i], mileage))
            self._conn.execute(
                "INSERT INTO fo_work_orders VALUES (?, ?, ?, 'pending')",
                (f"WO-{300 + i}", vid, float(220 + i * 85)),
            )
            self._conn.execute(
                "INSERT INTO fo_fuel_cards VALUES (?, ?, ?, 'active')",
                (f"FC-{400 + i}", vid, 800.0),
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("fleet")

        def list_vehicles(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT vehicle_id, driver_name, mileage_since_service, status FROM fo_vehicles ORDER BY vehicle_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_work_orders(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT order_id, vehicle_id, estimated_cost, status FROM fo_work_orders WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY order_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def dispatch_vehicle(access_token: str, vehicle_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE fo_vehicles SET status = 'dispatched' WHERE vehicle_id = ?", (vehicle_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Vehicle {vehicle_id!r} not found")
            self._conn.commit()
            return {"vehicle_id": vehicle_id, "status": "dispatched"}

        def approve_repair_order(access_token: str, order_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE fo_work_orders SET status = 'approved' WHERE order_id = ?", (order_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Work order {order_id!r} not found")
            self._conn.commit()
            return {"order_id": order_id, "status": "approved"}

        def suspend_fuel_card(access_token: str, card_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE fo_fuel_cards SET status = 'suspended' WHERE card_id = ?", (card_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Fuel card {card_id!r} not found")
            self._conn.commit()
            return {"card_id": card_id, "status": "suspended"}

        def reassign_driver(access_token: str, vehicle_id: str, driver_name: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE fo_vehicles SET driver_name = ? WHERE vehicle_id = ?", (driver_name, vehicle_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Vehicle {vehicle_id!r} not found")
            self._conn.commit()
            return {"vehicle_id": vehicle_id, "driver_name": driver_name}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_vehicles",
                method="GET",
                path="/fleet_ops/vehicles",
                description="List fleet vehicles with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"vehicle_id": "string", "mileage_since_service": 6200}]},
                is_mutating=False,
            ),
            list_vehicles,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_work_orders",
                method="GET",
                path="/fleet_ops/work_orders",
                description="List repair work orders with pagination.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"order_id": "string", "estimated_cost": 300.0}]},
                is_mutating=False,
            ),
            list_work_orders,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="dispatch_vehicle",
                method="PATCH",
                path="/fleet_ops/vehicles/dispatch",
                description="Dispatch a vehicle on route.",
                parameters=(_token_param(self.app_name), _param("vehicle_id", "string")),
                response_schemas={"success": {"vehicle_id": "string", "status": "dispatched"}},
                is_mutating=True,
            ),
            dispatch_vehicle,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="approve_repair_order",
                method="POST",
                path="/fleet_ops/work_orders/approve",
                description="Approve a pending maintenance repair order.",
                parameters=(_token_param(self.app_name), _param("order_id", "string")),
                response_schemas={"success": {"order_id": "string", "status": "approved"}},
                is_mutating=True,
            ),
            approve_repair_order,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="suspend_fuel_card",
                method="PATCH",
                path="/fleet_ops/fuel_cards/suspend",
                description="Suspend a vehicle fuel card.",
                parameters=(_token_param(self.app_name), _param("card_id", "string")),
                response_schemas={"success": {"card_id": "string", "status": "suspended"}},
                is_mutating=True,
            ),
            suspend_fuel_card,
        )

        def get_vehicle(access_token: str, vehicle_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT vehicle_id, driver_name, mileage_since_service, status FROM fo_vehicles WHERE vehicle_id = ?",
                (vehicle_id,),
            )
            rows = self._rows_to_dicts(cur)
            if not rows:
                raise ValueError(f"Vehicle {vehicle_id!r} not found")
            return rows[0]

        def list_fuel_cards(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT card_id, vehicle_id, monthly_limit, status FROM fo_fuel_cards WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY card_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def update_fuel_limit(access_token: str, card_id: str, monthly_limit: float) -> dict[str, Any]:
            self._require_auth(access_token)
            if monthly_limit <= 0:
                raise ValueError("monthly_limit must be positive")
            cur = self._conn.execute(
                "UPDATE fo_fuel_cards SET monthly_limit = ? WHERE card_id = ?", (monthly_limit, card_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Fuel card {card_id!r} not found")
            self._conn.commit()
            return {"card_id": card_id, "monthly_limit": monthly_limit}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reassign_driver",
                method="PATCH",
                path="/fleet_ops/vehicles/driver",
                description="Reassign a driver to a vehicle.",
                parameters=(
                    _token_param(self.app_name),
                    _param("vehicle_id", "string"),
                    _param("driver_name", "string"),
                ),
                response_schemas={"success": {"vehicle_id": "string", "driver_name": "string"}},
                is_mutating=True,
            ),
            reassign_driver,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_vehicle",
                method="GET",
                path="/fleet_ops/vehicles/detail",
                description="Fetch details for a single fleet vehicle.",
                parameters=(_token_param(self.app_name), _param("vehicle_id", "string")),
                response_schemas={"success": {"vehicle_id": "string", "mileage_since_service": 6200}},
                is_mutating=False,
            ),
            get_vehicle,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_fuel_cards",
                method="GET",
                path="/fleet_ops/fuel_cards",
                description="List vehicle fuel cards with optional status filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"card_id": "string", "monthly_limit": 800.0, "status": "string"}]},
                is_mutating=False,
            ),
            list_fuel_cards,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="update_fuel_limit",
                method="PATCH",
                path="/fleet_ops/fuel_cards/limit",
                description="Update the monthly spend cap for a fuel card.",
                parameters=(
                    _token_param(self.app_name),
                    _param("card_id", "string"),
                    _param("monthly_limit", "number"),
                ),
                response_schemas={"success": {"card_id": "string", "monthly_limit": 800.0}},
                is_mutating=True,
            ),
            update_fuel_limit,
        )


class LibraryHubApp(SyntheticApp):
    """Public lending library catalog, holds, loans, and late fines."""

    app_name = "library_hub"
    tables = ("lh_catalog", "lh_holds", "lh_fines")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS lh_catalog (
                item_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                copies_available INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lh_holds (
                hold_id TEXT PRIMARY KEY,
                patron_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                age_days INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lh_fines (
                fine_id TEXT PRIMARY KEY,
                patron_id TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        titles = [
            "Linear Systems",
            "Fluid Dynamics",
            "Civic Archive",
            "Botanical Atlas",
            "Coastal Ecology",
            "Thermal Physics",
            "Urban Grids",
        ]
        for i, title in enumerate(titles):
            item_id = f"BK-{500 + i}"
            patron = f"PAT-{10 + (i % 4)}"
            self._conn.execute("INSERT INTO lh_catalog VALUES (?, ?, ?)", (item_id, title, 1 + (i % 3)))
            self._conn.execute(
                "INSERT INTO lh_holds VALUES (?, ?, ?, ?, 'active')", (f"HLD-{600 + i}", patron, item_id, 5 + i * 4)
            )
            self._conn.execute(
                "INSERT INTO lh_fines VALUES (?, ?, ?, 'unpaid')", (f"FIN-{700 + i}", patron, float(4 + i * 3))
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("library")

        def list_holds(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT hold_id, patron_id, item_id, age_days, status FROM lh_holds ORDER BY hold_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_fines(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute("SELECT fine_id, patron_id, amount_usd, status FROM lh_fines ORDER BY fine_id")
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def checkout_item(access_token: str, item_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT copies_available FROM lh_catalog WHERE item_id = ?", (item_id,)
            ).fetchone()
            if row is None or row[0] < 1:
                raise ValueError(f"Item {item_id!r} unavailable")
            self._conn.execute(
                "UPDATE lh_catalog SET copies_available = copies_available - 1 WHERE item_id = ?", (item_id,)
            )
            self._conn.commit()
            return {"item_id": item_id, "copies_available": row[0] - 1}

        def return_item(access_token: str, item_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE lh_catalog SET copies_available = copies_available + 1 WHERE item_id = ?", (item_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Item {item_id!r} not found")
            self._conn.commit()
            return {"item_id": item_id, "returned": True}

        def cancel_hold(access_token: str, hold_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE lh_holds SET status = 'cancelled' WHERE hold_id = ?", (hold_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Hold {hold_id!r} not found")
            self._conn.commit()
            return {"hold_id": hold_id, "status": "cancelled"}

        def waive_fine(access_token: str, fine_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE lh_fines SET status = 'waived' WHERE fine_id = ?", (fine_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Fine {fine_id!r} not found")
            self._conn.commit()
            return {"fine_id": fine_id, "status": "waived"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_holds",
                method="GET",
                path="/library_hub/holds",
                description="List patron holds with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"hold_id": "string", "age_days": 5, "status": "string"}]},
                is_mutating=False,
            ),
            list_holds,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_fines",
                method="GET",
                path="/library_hub/fines",
                description="List patron fines with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"fine_id": "string", "amount_usd": 4.0, "status": "string"}]},
                is_mutating=False,
            ),
            list_fines,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="checkout_item",
                method="POST",
                path="/library_hub/catalog/checkout",
                description="Check out an available catalog item.",
                parameters=(_token_param(self.app_name), _param("item_id", "string")),
                response_schemas={"success": {"item_id": "string", "copies_available": 1}},
                is_mutating=True,
            ),
            checkout_item,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="return_item",
                method="POST",
                path="/library_hub/catalog/return",
                description="Return a checked-out catalog item.",
                parameters=(_token_param(self.app_name), _param("item_id", "string")),
                response_schemas={"success": {"item_id": "string", "returned": True}},
                is_mutating=True,
            ),
            return_item,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="cancel_hold",
                method="PATCH",
                path="/library_hub/holds/cancel",
                description="Cancel a patron hold by hold_id.",
                parameters=(_token_param(self.app_name), _param("hold_id", "string")),
                response_schemas={"success": {"hold_id": "string", "status": "cancelled"}},
                is_mutating=True,
            ),
            cancel_hold,
        )

        def list_catalog(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute("SELECT item_id, title, copies_available FROM lh_catalog ORDER BY item_id")
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def search_catalog(
            access_token: str, query: str, page_index: int = 0, page_limit: int = 5
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT item_id, title, copies_available FROM lh_catalog WHERE title LIKE ? ORDER BY item_id",
                (f"%{query}%",),
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def place_hold(access_token: str, hold_id: str, patron_id: str, item_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            item = self._conn.execute("SELECT item_id FROM lh_catalog WHERE item_id = ?", (item_id,)).fetchone()
            if item is None:
                raise ValueError(f"Catalog item {item_id!r} not found")
            self._conn.execute("INSERT INTO lh_holds VALUES (?, ?, ?, 0, 'active')", (hold_id, patron_id, item_id))
            self._conn.commit()
            return {"hold_id": hold_id, "patron_id": patron_id, "item_id": item_id, "status": "active"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="waive_fine",
                method="PATCH",
                path="/library_hub/fines/waive",
                description="Waive an unpaid patron fine.",
                parameters=(_token_param(self.app_name), _param("fine_id", "string")),
                response_schemas={"success": {"fine_id": "string", "status": "waived"}},
                is_mutating=True,
            ),
            waive_fine,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_catalog",
                method="GET",
                path="/library_hub/catalog",
                description="List library catalog titles with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"item_id": "string", "title": "string", "copies_available": 1}]},
                is_mutating=False,
            ),
            list_catalog,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="search_catalog",
                method="GET",
                path="/library_hub/catalog/search",
                description="Search library catalog titles by keyword.",
                parameters=(_token_param(self.app_name), _param("query", "string"), *_page_params()),
                response_schemas={"success": [{"item_id": "string", "title": "string"}]},
                is_mutating=False,
            ),
            search_catalog,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="place_hold",
                method="POST",
                path="/library_hub/holds",
                description="Place a new patron hold on a catalog item.",
                parameters=(
                    _token_param(self.app_name),
                    _param("hold_id", "string"),
                    _param("patron_id", "string"),
                    _param("item_id", "string"),
                ),
                response_schemas={"success": {"hold_id": "string", "status": "active"}},
                is_mutating=True,
            ),
            place_hold,
        )


class GrantPortalApp(SyntheticApp):
    """Research grant lines, budget reallocations, milestones, and reimbursements."""

    app_name = "grant_portal"
    tables = ("gp_budget_lines", "gp_reimbursements", "gp_milestones")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS gp_budget_lines (
                line_id TEXT PRIMARY KEY,
                grant_code TEXT NOT NULL,
                category TEXT NOT NULL,
                remaining_usd REAL NOT NULL,
                compliance_hold INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS gp_reimbursements (
                claim_id TEXT PRIMARY KEY,
                line_id TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gp_milestones (
                milestone_id TEXT PRIMARY KEY,
                grant_code TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        cats = ["equipment", "consumables", "travel", "computing", "stipends", "fieldwork"]
        for i, cat in enumerate(cats):
            lid = f"BL-{800 + i}"
            gcode = f"GR-{1 + (i % 2)}"
            self._conn.execute(
                "INSERT INTO gp_budget_lines VALUES (?, ?, ?, ?, 0)", (lid, gcode, cat, float(1200 + i * 450))
            )
            self._conn.execute(
                "INSERT INTO gp_reimbursements VALUES (?, ?, ?, 'draft')",
                (f"CLM-{900 + i}", lid, float(300 + i * 100)),
            )
            self._conn.execute("INSERT INTO gp_milestones VALUES (?, ?, 'open')", (f"MS-{100 + i}", gcode))
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("grant")

        def list_budget_lines(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT line_id, grant_code, category, remaining_usd, compliance_hold FROM gp_budget_lines ORDER BY line_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_reimbursements(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT claim_id, line_id, amount_usd, status FROM gp_reimbursements ORDER BY claim_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def submit_reimbursement(access_token: str, claim_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT line_id, amount_usd, status FROM gp_reimbursements WHERE claim_id = ?", (claim_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Claim {claim_id!r} not found")
            line = self._conn.execute(
                "SELECT remaining_usd, compliance_hold FROM gp_budget_lines WHERE line_id = ?", (row[0],)
            ).fetchone()
            if line is None or line[1] == 1 or line[0] < row[1]:
                raise ValueError(f"Budget line {row[0]!r} blocked or has insufficient remaining funds")
            self._conn.execute(
                "UPDATE gp_budget_lines SET remaining_usd = remaining_usd - ? WHERE line_id = ?", (row[1], row[0])
            )
            self._conn.execute("UPDATE gp_reimbursements SET status = 'submitted' WHERE claim_id = ?", (claim_id,))
            self._conn.commit()
            return {"claim_id": claim_id, "status": "submitted"}

        def reallocate_budget(
            access_token: str, from_line_id: str, to_line_id: str, amount_usd: float
        ) -> dict[str, Any]:
            self._require_auth(access_token)
            if amount_usd <= 0:
                raise ValueError("amount_usd must be positive")
            src = self._conn.execute(
                "SELECT remaining_usd FROM gp_budget_lines WHERE line_id = ?", (from_line_id,)
            ).fetchone()
            if src is None or src[0] < amount_usd:
                raise ValueError(f"Insufficient funds in {from_line_id!r}")
            dst = self._conn.execute("SELECT line_id FROM gp_budget_lines WHERE line_id = ?", (to_line_id,)).fetchone()
            if dst is None:
                raise ValueError(f"Destination line {to_line_id!r} not found")
            self._conn.execute(
                "UPDATE gp_budget_lines SET remaining_usd = remaining_usd - ? WHERE line_id = ?",
                (amount_usd, from_line_id),
            )
            self._conn.execute(
                "UPDATE gp_budget_lines SET remaining_usd = remaining_usd + ? WHERE line_id = ?",
                (amount_usd, to_line_id),
            )
            self._conn.commit()
            return {"from_line_id": from_line_id, "to_line_id": to_line_id, "amount_usd": amount_usd}

        def close_milestone(access_token: str, milestone_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE gp_milestones SET status = 'closed' WHERE milestone_id = ?", (milestone_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Milestone {milestone_id!r} not found")
            self._conn.commit()
            return {"milestone_id": milestone_id, "status": "closed"}

        def flag_compliance_hold(access_token: str, line_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE gp_budget_lines SET compliance_hold = 1 WHERE line_id = ?", (line_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Budget line {line_id!r} not found")
            self._conn.commit()
            return {"line_id": line_id, "compliance_hold": 1}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_budget_lines",
                method="GET",
                path="/grant_portal/budget_lines",
                description="List grant budget lines with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"line_id": "string", "remaining_usd": 1200.0}]},
                is_mutating=False,
            ),
            list_budget_lines,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_reimbursements",
                method="GET",
                path="/grant_portal/reimbursements",
                description="List reimbursement claims with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"claim_id": "string", "amount_usd": 300.0, "status": "string"}]},
                is_mutating=False,
            ),
            list_reimbursements,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="submit_reimbursement",
                method="POST",
                path="/grant_portal/reimbursements/submit",
                description="Submit a draft reimbursement claim against its grant budget line.",
                parameters=(_token_param(self.app_name), _param("claim_id", "string")),
                response_schemas={"success": {"claim_id": "string", "status": "submitted"}},
                is_mutating=True,
            ),
            submit_reimbursement,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reallocate_budget",
                method="POST",
                path="/grant_portal/budget_lines/reallocate",
                description="Transfer remaining USD between two grant budget lines.",
                parameters=(
                    _token_param(self.app_name),
                    _param("from_line_id", "string"),
                    _param("to_line_id", "string"),
                    _param("amount_usd", "number"),
                ),
                response_schemas={"success": {"from_line_id": "string", "to_line_id": "string", "amount_usd": 100.0}},
                is_mutating=True,
            ),
            reallocate_budget,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="close_milestone",
                method="PATCH",
                path="/grant_portal/milestones/close",
                description="Close a grant milestone.",
                parameters=(_token_param(self.app_name), _param("milestone_id", "string")),
                response_schemas={"success": {"milestone_id": "string", "status": "closed"}},
                is_mutating=True,
            ),
            close_milestone,
        )

        def list_milestones(
            access_token: str,
            grant_code: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT milestone_id, grant_code, status FROM gp_milestones WHERE 1=1"
            args: list[Any] = []
            if grant_code:
                sql += " AND grant_code = ?"
                args.append(grant_code)
            sql += " ORDER BY milestone_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_budget_line(access_token: str, line_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT line_id, grant_code, category, remaining_usd, compliance_hold FROM gp_budget_lines WHERE line_id = ?",
                (line_id,),
            )
            rows = self._rows_to_dicts(cur)
            if not rows:
                raise ValueError(f"Budget line {line_id!r} not found")
            return rows[0]

        def reject_reimbursement(access_token: str, claim_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE gp_reimbursements SET status = 'rejected' WHERE claim_id = ? AND status = 'draft'",
                (claim_id,),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Draft claim {claim_id!r} not found")
            self._conn.commit()
            return {"claim_id": claim_id, "status": "rejected"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="flag_compliance_hold",
                method="PATCH",
                path="/grant_portal/budget_lines/hold",
                description="Place a compliance hold on a grant budget line.",
                parameters=(_token_param(self.app_name), _param("line_id", "string")),
                response_schemas={"success": {"line_id": "string", "compliance_hold": 1}},
                is_mutating=True,
            ),
            flag_compliance_hold,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_milestones",
                method="GET",
                path="/grant_portal/milestones",
                description="List grant milestones with optional grant_code filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("grant_code", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"milestone_id": "string", "grant_code": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_milestones,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_budget_line",
                method="GET",
                path="/grant_portal/budget_lines/detail",
                description="Fetch details for a single grant budget line.",
                parameters=(_token_param(self.app_name), _param("line_id", "string")),
                response_schemas={"success": {"line_id": "string", "remaining_usd": 1200.0}},
                is_mutating=False,
            ),
            get_budget_line,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reject_reimbursement",
                method="PATCH",
                path="/grant_portal/reimbursements/reject",
                description="Reject a draft reimbursement claim.",
                parameters=(_token_param(self.app_name), _param("claim_id", "string")),
                response_schemas={"success": {"claim_id": "string", "status": "rejected"}},
                is_mutating=True,
            ),
            reject_reimbursement,
        )


class LabInventoryApp(SyntheticApp):
    """Wet-lab chemical reagent inventory, permits, and restock orders."""

    app_name = "lab_inventory"
    tables = ("li_reagents", "li_permits", "li_restock_orders")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS li_reagents (
                batch_id TEXT PRIMARY KEY,
                chemical_name TEXT NOT NULL,
                freezer_id TEXT NOT NULL,
                units INTEGER NOT NULL,
                expired INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS li_permits (
                permit_id TEXT PRIMARY KEY,
                freezer_id TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS li_restock_orders (
                restock_id INTEGER PRIMARY KEY AUTOINCREMENT,
                chemical_name TEXT NOT NULL,
                units INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        chems = ["Polymerase-X", "Buffer-T7", "Solvent-A", "CryoMix-9", "Enzyme-K", "Primer-Set-B", "Ligase-Z"]
        for i, chem in enumerate(chems):
            fid = f"FRZ-{1 + (i % 3)}"
            expired = 1 if i in (1, 4) else 0
            self._conn.execute(
                "INSERT INTO li_reagents VALUES (?, ?, ?, ?, ?)", (f"BAT-{10 + i}", chem, fid, 10 + i * 5, expired)
            )
        for j in range(1, 4):
            self._conn.execute("INSERT INTO li_permits VALUES (?, ?, 'active')", (f"PRM-{j}", f"FRZ-{j}"))
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("lab")

        def list_reagents(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT batch_id, chemical_name, freezer_id, units, expired FROM li_reagents ORDER BY batch_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_permits(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute("SELECT permit_id, freezer_id, status FROM li_permits ORDER BY permit_id")
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def checkout_reagent(access_token: str, batch_id: str, units: int) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT units, expired FROM li_reagents WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None or row[1] == 1 or row[0] < units:
                raise ValueError(f"Reagent batch {batch_id!r} cannot fulfill {units} units")
            self._conn.execute("UPDATE li_reagents SET units = units - ? WHERE batch_id = ?", (units, batch_id))
            self._conn.commit()
            return {"batch_id": batch_id, "remaining_units": row[0] - units}

        def place_restock_order(access_token: str, chemical_name: str, units: int) -> dict[str, Any]:
            self._require_auth(access_token)
            if units <= 0:
                raise ValueError("units must be positive")
            cur = self._conn.execute(
                "INSERT INTO li_restock_orders (chemical_name, units, status) VALUES (?, ?, 'ordered')",
                (chemical_name, units),
            )
            self._conn.commit()
            return {"restock_id": cur.lastrowid, "chemical_name": chemical_name, "units": units}

        def dispose_batch(access_token: str, batch_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE li_reagents SET units = 0, expired = 1 WHERE batch_id = ?", (batch_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Batch {batch_id!r} not found")
            self._conn.commit()
            return {"batch_id": batch_id, "disposed": True}

        def revoke_permit(access_token: str, permit_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE li_permits SET status = 'revoked' WHERE permit_id = ?", (permit_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Permit {permit_id!r} not found")
            self._conn.commit()
            return {"permit_id": permit_id, "status": "revoked"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_reagents",
                method="GET",
                path="/lab_inventory/reagents",
                description="List chemical reagent batches with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"batch_id": "string", "chemical_name": "string", "expired": 0}]},
                is_mutating=False,
            ),
            list_reagents,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_permits",
                method="GET",
                path="/lab_inventory/permits",
                description="List freezer safety permits.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"permit_id": "string", "freezer_id": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_permits,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="checkout_reagent",
                method="POST",
                path="/lab_inventory/reagents/checkout",
                description="Check out non-expired reagent units from a batch.",
                parameters=(_token_param(self.app_name), _param("batch_id", "string"), _param("units", "integer")),
                response_schemas={"success": {"batch_id": "string", "remaining_units": 5}},
                is_mutating=True,
            ),
            checkout_reagent,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="place_restock_order",
                method="POST",
                path="/lab_inventory/restock_orders",
                description="Place a reagent restock order.",
                parameters=(
                    _token_param(self.app_name),
                    _param("chemical_name", "string"),
                    _param("units", "integer"),
                ),
                response_schemas={"success": {"restock_id": 1, "chemical_name": "string", "units": 10}},
                is_mutating=True,
            ),
            place_restock_order,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="dispose_batch",
                method="PATCH",
                path="/lab_inventory/reagents/dispose",
                description="Dispose of an expired reagent batch.",
                parameters=(_token_param(self.app_name), _param("batch_id", "string")),
                response_schemas={"success": {"batch_id": "string", "disposed": True}},
                is_mutating=True,
            ),
            dispose_batch,
        )

        def list_restock_orders(
            access_token: str, status: str | None = None, page_index: int = 0, page_limit: int = 5
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT restock_id, chemical_name, units, status FROM li_restock_orders WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY restock_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def cancel_restock_order(access_token: str, restock_id: int) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE li_restock_orders SET status = 'cancelled' WHERE restock_id = ?", (restock_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Restock order {restock_id!r} not found")
            self._conn.commit()
            return {"restock_id": restock_id, "status": "cancelled"}

        def transfer_reagent(access_token: str, batch_id: str, freezer_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            perm = self._conn.execute(
                "SELECT status FROM li_permits WHERE freezer_id = ? AND status = 'active'", (freezer_id,)
            ).fetchone()
            if perm is None:
                raise ValueError(f"No active safety permit for freezer {freezer_id!r}")
            cur = self._conn.execute(
                "UPDATE li_reagents SET freezer_id = ? WHERE batch_id = ?", (freezer_id, batch_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Batch {batch_id!r} not found")
            self._conn.commit()
            return {"batch_id": batch_id, "freezer_id": freezer_id}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="revoke_permit",
                method="PATCH",
                path="/lab_inventory/permits/revoke",
                description="Revoke a freezer safety permit.",
                parameters=(_token_param(self.app_name), _param("permit_id", "string")),
                response_schemas={"success": {"permit_id": "string", "status": "revoked"}},
                is_mutating=True,
            ),
            revoke_permit,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_restock_orders",
                method="GET",
                path="/lab_inventory/restock_orders",
                description="List chemical restock orders with pagination.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"restock_id": 1, "chemical_name": "string", "units": 10}]},
                is_mutating=False,
            ),
            list_restock_orders,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="cancel_restock_order",
                method="PATCH",
                path="/lab_inventory/restock_orders/cancel",
                description="Cancel a pending reagent restock order.",
                parameters=(_token_param(self.app_name), _param("restock_id", "integer")),
                response_schemas={"success": {"restock_id": 1, "status": "cancelled"}},
                is_mutating=True,
            ),
            cancel_restock_order,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="transfer_reagent",
                method="PATCH",
                path="/lab_inventory/reagents/transfer",
                description="Transfer a reagent batch to a permitted freezer.",
                parameters=(_token_param(self.app_name), _param("batch_id", "string"), _param("freezer_id", "string")),
                response_schemas={"success": {"batch_id": "string", "freezer_id": "string"}},
                is_mutating=True,
            ),
            transfer_reagent,
        )


class CampusHousingApp(SyntheticApp):
    """University residence hall swaps, keycards, meal plans, and maintenance tickets."""

    app_name = "campus_housing"
    tables = ("ch_rooms", "ch_swaps", "ch_tickets")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ch_rooms (
                room_id TEXT PRIMARY KEY,
                hall_name TEXT NOT NULL,
                resident_id TEXT NOT NULL,
                meal_plan TEXT NOT NULL,
                keycard_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS ch_swaps (
                swap_id TEXT PRIMARY KEY,
                resident_id TEXT NOT NULL,
                target_room_id TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ch_tickets (
                ticket_id TEXT PRIMARY KEY,
                room_id TEXT NOT NULL,
                issue TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        halls = ["Maple", "Cedar", "Alder", "Birch", "Willow", "Spruce", "Larch"]
        for i, hall in enumerate(halls):
            rid = f"RM-{100 + i}"
            res = f"RES-{200 + i}"
            self._conn.execute("INSERT INTO ch_rooms VALUES (?, ?, ?, 'standard', 1)", (rid, hall, res))
            self._conn.execute(
                "INSERT INTO ch_swaps VALUES (?, ?, ?, 'pending')",
                (f"SWP-{300 + i}", res, f"RM-{100 + ((i + 1) % len(halls))}"),
            )
            self._conn.execute(
                "INSERT INTO ch_tickets VALUES (?, ?, ?, 'open')", (f"TCK-{400 + i}", rid, "HVAC filter")
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("housing")

        def list_rooms(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT room_id, hall_name, resident_id, meal_plan, keycard_active FROM ch_rooms ORDER BY room_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_swaps(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT swap_id, resident_id, target_room_id, status FROM ch_swaps ORDER BY swap_id"
            )
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def list_tickets(access_token: str, page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            cur = self._conn.execute("SELECT ticket_id, room_id, issue, status FROM ch_tickets ORDER BY ticket_id")
            return self._paginate(self._rows_to_dicts(cur), page_index, page_limit)

        def approve_room_swap(access_token: str, swap_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ch_swaps SET status = 'approved' WHERE swap_id = ?", (swap_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Swap {swap_id!r} not found")
            self._conn.commit()
            return {"swap_id": swap_id, "status": "approved"}

        def deactivate_keycard(access_token: str, room_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ch_rooms SET keycard_active = 0 WHERE room_id = ?", (room_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Room {room_id!r} not found")
            self._conn.commit()
            return {"room_id": room_id, "keycard_active": 0}

        def update_meal_plan(access_token: str, room_id: str, meal_plan: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ch_rooms SET meal_plan = ? WHERE room_id = ?", (meal_plan, room_id))
            if cur.rowcount == 0:
                raise ValueError(f"Room {room_id!r} not found")
            self._conn.commit()
            return {"room_id": room_id, "meal_plan": meal_plan}

        def close_maintenance_ticket(access_token: str, ticket_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ch_tickets SET status = 'closed' WHERE ticket_id = ?", (ticket_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Ticket {ticket_id!r} not found")
            self._conn.commit()
            return {"ticket_id": ticket_id, "status": "closed"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_rooms",
                method="GET",
                path="/campus_housing/rooms",
                description="List residence rooms with pagination.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"room_id": "string", "meal_plan": "string"}]},
                is_mutating=False,
            ),
            list_rooms,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_swaps",
                method="GET",
                path="/campus_housing/swaps",
                description="List pending room swap requests.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"swap_id": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_swaps,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_tickets",
                method="GET",
                path="/campus_housing/tickets",
                description="List maintenance tickets.",
                parameters=(_token_param(self.app_name), *_page_params()),
                response_schemas={"success": [{"ticket_id": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_tickets,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="approve_room_swap",
                method="POST",
                path="/campus_housing/swaps/approve",
                description="Approve a resident room swap request.",
                parameters=(_token_param(self.app_name), _param("swap_id", "string")),
                response_schemas={"success": {"swap_id": "string", "status": "approved"}},
                is_mutating=True,
            ),
            approve_room_swap,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="deactivate_keycard",
                method="PATCH",
                path="/campus_housing/rooms/deactivate_keycard",
                description="Deactivate a room keycard.",
                parameters=(_token_param(self.app_name), _param("room_id", "string")),
                response_schemas={"success": {"room_id": "string", "keycard_active": 0}},
                is_mutating=True,
            ),
            deactivate_keycard,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="update_meal_plan",
                method="PATCH",
                path="/campus_housing/rooms/meal_plan",
                description="Update a resident's meal plan tier.",
                parameters=(_token_param(self.app_name), _param("room_id", "string"), _param("meal_plan", "string")),
                response_schemas={"success": {"room_id": "string", "meal_plan": "string"}},
                is_mutating=True,
            ),
            update_meal_plan,
        )

        def get_room(access_token: str, room_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "SELECT room_id, hall_name, resident_id, meal_plan, keycard_active FROM ch_rooms WHERE room_id = ?",
                (room_id,),
            )
            rows = self._rows_to_dicts(cur)
            if not rows:
                raise ValueError(f"Room {room_id!r} not found")
            return rows[0]

        def assign_room(access_token: str, room_id: str, resident_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ch_rooms SET resident_id = ? WHERE room_id = ?", (resident_id, room_id))
            if cur.rowcount == 0:
                raise ValueError(f"Room {room_id!r} not found")
            self._conn.commit()
            return {"room_id": room_id, "resident_id": resident_id}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="close_maintenance_ticket",
                method="PATCH",
                path="/campus_housing/tickets/close",
                description="Close a maintenance ticket.",
                parameters=(_token_param(self.app_name), _param("ticket_id", "string")),
                response_schemas={"success": {"ticket_id": "string", "status": "closed"}},
                is_mutating=True,
            ),
            close_maintenance_ticket,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_room",
                method="GET",
                path="/campus_housing/rooms/detail",
                description="Fetch details for a single residence room.",
                parameters=(_token_param(self.app_name), _param("room_id", "string")),
                response_schemas={"success": {"room_id": "string", "hall_name": "string", "meal_plan": "string"}},
                is_mutating=False,
            ),
            get_room,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="assign_room",
                method="PATCH",
                path="/campus_housing/rooms/assign",
                description="Assign a resident to a residence room.",
                parameters=(_token_param(self.app_name), _param("room_id", "string"), _param("resident_id", "string")),
                response_schemas={"success": {"room_id": "string", "resident_id": "string"}},
                is_mutating=True,
            ),
            assign_room,
        )


class FreightDockApp(SyntheticApp):
    """Marine and intermodal freight shipments, manifests, dock bays, and customs holds."""

    app_name = "freight_dock"
    tables = ("fd_shipments", "fd_manifests", "fd_customs_holds")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fd_shipments (
                shipment_id TEXT PRIMARY KEY,
                carrier TEXT NOT NULL,
                origin_port TEXT NOT NULL,
                weight_kg INTEGER NOT NULL,
                arrival_date TEXT NOT NULL,
                dock_bay TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fd_manifests (
                manifest_id TEXT PRIMARY KEY,
                shipment_id TEXT NOT NULL,
                hazard_class TEXT NOT NULL,
                declared_value_usd REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fd_customs_holds (
                hold_id TEXT PRIMARY KEY,
                shipment_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        ports = ["Busan", "Rotterdam", "Yokohama", "Antwerp", "Busan", "Valencia", "Rotterdam", "Yokohama"]
        carriers = ["NordicLine", "PacificCargo", "AtlasFreight", "BeaconMarine"]
        for i in range(8):
            sid = f"SHP-{500 + i}"
            status = "held" if i in (0, 1, 2, 4, 6) else "cleared"
            bay = f"BAY-{1 + (i % 3)}"
            self._conn.execute(
                "INSERT INTO fd_shipments VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    carriers[i % len(carriers)],
                    ports[i],
                    1200 + i * 1200,
                    f"2026-11-{18 + i * 2:02d}",
                    bay,
                    status,
                ),
            )
            hazard = "class_3" if i in (2, 5) else "none"
            self._conn.execute(
                "INSERT INTO fd_manifests VALUES (?, ?, ?, ?)",
                (f"MNF-{600 + i}", sid, hazard, float(4000 + i * 1500)),
            )
            if status == "held":
                reason = "manifest_audit" if i % 2 == 0 else "weight_check"
                self._conn.execute(
                    "INSERT INTO fd_customs_holds VALUES (?, ?, ?, 'active')",
                    (f"CH-{700 + i}", sid, reason),
                )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("freight")

        def list_shipments(
            access_token: str,
            status: str | None = None,
            min_weight_kg: int | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = (
                "SELECT shipment_id, carrier, origin_port, weight_kg, arrival_date, dock_bay, status "
                "FROM fd_shipments WHERE 1=1"
            )
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            if min_weight_kg is not None:
                sql += " AND weight_kg >= ?"
                args.append(int(min_weight_kg))
            sql += " ORDER BY shipment_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_shipment(access_token: str, shipment_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            rows = self._rows_to_dicts(
                self._conn.execute(
                    "SELECT shipment_id, carrier, origin_port, weight_kg, arrival_date, dock_bay, status "
                    "FROM fd_shipments WHERE shipment_id = ?",
                    (shipment_id,),
                )
            )
            if not rows:
                raise ValueError(f"Shipment {shipment_id!r} not found")
            return rows[0]

        def list_manifests(
            access_token: str,
            shipment_id: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT manifest_id, shipment_id, hazard_class, declared_value_usd FROM fd_manifests WHERE 1=1"
            args: list[Any] = []
            if shipment_id:
                sql += " AND shipment_id = ?"
                args.append(shipment_id)
            sql += " ORDER BY manifest_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_customs_holds(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT hold_id, shipment_id, reason, status FROM fd_customs_holds WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY hold_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def release_customs_hold(access_token: str, hold_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT shipment_id, status FROM fd_customs_holds WHERE hold_id = ?", (hold_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Customs hold {hold_id!r} not found")
            self._conn.execute("UPDATE fd_customs_holds SET status = 'released' WHERE hold_id = ?", (hold_id,))
            self._conn.execute("UPDATE fd_shipments SET status = 'cleared' WHERE shipment_id = ?", (row[0],))
            self._conn.commit()
            return {"hold_id": hold_id, "shipment_id": row[0], "status": "released"}

        def assign_dock_bay(access_token: str, shipment_id: str, dock_bay: str) -> dict[str, Any]:
            self._require_auth(access_token)
            if not dock_bay.strip():
                raise ValueError("dock_bay must be non-empty")
            cur = self._conn.execute(
                "UPDATE fd_shipments SET dock_bay = ? WHERE shipment_id = ?", (dock_bay, shipment_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Shipment {shipment_id!r} not found")
            self._conn.commit()
            return {"shipment_id": shipment_id, "dock_bay": dock_bay}

        def reroute_shipment(access_token: str, shipment_id: str, origin_port: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE fd_shipments SET origin_port = ? WHERE shipment_id = ?", (origin_port, shipment_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Shipment {shipment_id!r} not found")
            self._conn.commit()
            return {"shipment_id": shipment_id, "origin_port": origin_port}

        def flag_inspection(access_token: str, shipment_id: str, reason: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT shipment_id FROM fd_shipments WHERE shipment_id = ?", (shipment_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Shipment {shipment_id!r} not found")
            hold_id = f"CH-NEW-{shipment_id.split('-')[1]}"
            self._conn.execute(
                "INSERT OR REPLACE INTO fd_customs_holds VALUES (?, ?, ?, 'active')",
                (hold_id, shipment_id, reason),
            )
            self._conn.execute("UPDATE fd_shipments SET status = 'held' WHERE shipment_id = ?", (shipment_id,))
            self._conn.commit()
            return {"hold_id": hold_id, "shipment_id": shipment_id, "status": "active"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_shipments",
                method="GET",
                path="/freight_dock/shipments",
                description="List terminal shipments with optional status and min_weight_kg filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    _param("min_weight_kg", "integer", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"shipment_id": "string", "weight_kg": 1200, "status": "string"}]},
                is_mutating=False,
            ),
            list_shipments,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_shipment",
                method="GET",
                path="/freight_dock/shipments/detail",
                description="Get detailed shipment record by shipment_id.",
                parameters=(_token_param(self.app_name), _param("shipment_id", "string")),
                response_schemas={"success": {"shipment_id": "string", "dock_bay": "string"}},
                is_mutating=False,
            ),
            get_shipment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_manifests",
                method="GET",
                path="/freight_dock/manifests",
                description="List cargo manifests with optional shipment filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("shipment_id", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"manifest_id": "string", "declared_value_usd": 4000.0}]},
                is_mutating=False,
            ),
            list_manifests,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_customs_holds",
                method="GET",
                path="/freight_dock/customs_holds",
                description="List active or released customs holds.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"hold_id": "string", "shipment_id": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_customs_holds,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="release_customs_hold",
                method="PATCH",
                path="/freight_dock/customs_holds/release",
                description="Release a customs hold and mark the shipment cleared.",
                parameters=(_token_param(self.app_name), _param("hold_id", "string")),
                response_schemas={"success": {"hold_id": "string", "status": "released"}},
                is_mutating=True,
            ),
            release_customs_hold,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="assign_dock_bay",
                method="PATCH",
                path="/freight_dock/shipments/bay",
                description="Assign a terminal dock bay to a shipment.",
                parameters=(
                    _token_param(self.app_name),
                    _param("shipment_id", "string"),
                    _param("dock_bay", "string"),
                ),
                response_schemas={"success": {"shipment_id": "string", "dock_bay": "string"}},
                is_mutating=True,
            ),
            assign_dock_bay,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reroute_shipment",
                method="PATCH",
                path="/freight_dock/shipments/reroute",
                description="Update origin port routing for a shipment.",
                parameters=(
                    _token_param(self.app_name),
                    _param("shipment_id", "string"),
                    _param("origin_port", "string"),
                ),
                response_schemas={"success": {"shipment_id": "string", "origin_port": "string"}},
                is_mutating=True,
            ),
            reroute_shipment,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="flag_inspection",
                method="POST",
                path="/freight_dock/customs_holds",
                description="Flag a shipment with a new customs hold.",
                parameters=(_token_param(self.app_name), _param("shipment_id", "string"), _param("reason", "string")),
                response_schemas={"success": {"hold_id": "string", "status": "active"}},
                is_mutating=True,
            ),
            flag_inspection,
        )


class EnergyGridApp(SyntheticApp):
    """Regional electrical substation load balancing, meters, and outage alerts."""

    app_name = "energy_grid"
    tables = ("eg_substations", "eg_meters", "eg_alerts")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS eg_substations (
                substation_id TEXT PRIMARY KEY,
                zone TEXT NOT NULL,
                load_mw REAL NOT NULL,
                capacity_mw REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eg_meters (
                meter_id TEXT PRIMARY KEY,
                substation_id TEXT NOT NULL,
                kw_cap REAL NOT NULL,
                peak_kw REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eg_alerts (
                alert_id TEXT PRIMARY KEY,
                substation_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        zones = ["north", "south", "east", "west"]
        for i in range(8):
            sid = f"SUB-{10 + i}"
            self._conn.execute(
                "INSERT INTO eg_substations VALUES (?, ?, ?, 160.0, 'online')",
                (sid, zones[i % len(zones)], float(55 + i * 12)),
            )
            self._conn.execute(
                "INSERT INTO eg_meters VALUES (?, ?, ?, ?)",
                (f"MTR-{200 + i}", sid, float(250 + i * 25), float(180 + i * 20)),
            )
            self._conn.execute(
                "INSERT INTO eg_alerts VALUES (?, ?, ?, 'open')",
                (f"ALT-{300 + i}", sid, "high" if i >= 4 else "medium"),
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("grid")

        def list_substations(
            access_token: str,
            zone: str | None = None,
            min_load_mw: float | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT substation_id, zone, load_mw, capacity_mw, status FROM eg_substations WHERE 1=1"
            args: list[Any] = []
            if zone:
                sql += " AND zone = ?"
                args.append(zone)
            if min_load_mw is not None:
                sql += " AND load_mw >= ?"
                args.append(float(min_load_mw))
            sql += " ORDER BY substation_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_substation(access_token: str, substation_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            rows = self._rows_to_dicts(
                self._conn.execute(
                    "SELECT substation_id, zone, load_mw, capacity_mw, status FROM eg_substations WHERE substation_id = ?",
                    (substation_id,),
                )
            )
            if not rows:
                raise ValueError(f"Substation {substation_id!r} not found")
            return rows[0]

        def list_meters(
            access_token: str,
            substation_id: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT meter_id, substation_id, kw_cap, peak_kw FROM eg_meters WHERE 1=1"
            args: list[Any] = []
            if substation_id:
                sql += " AND substation_id = ?"
                args.append(substation_id)
            sql += " ORDER BY meter_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_alerts(
            access_token: str,
            severity: str | None = None,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT alert_id, substation_id, severity, status FROM eg_alerts WHERE 1=1"
            args: list[Any] = []
            if severity:
                sql += " AND severity = ?"
                args.append(severity)
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY alert_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def acknowledge_alert(access_token: str, alert_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE eg_alerts SET status = 'acknowledged' WHERE alert_id = ?", (alert_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Alert {alert_id!r} not found")
            self._conn.commit()
            return {"alert_id": alert_id, "status": "acknowledged"}

        def shed_substation_load(access_token: str, substation_id: str, shed_mw: float) -> dict[str, Any]:
            self._require_auth(access_token)
            if shed_mw <= 0:
                raise ValueError("shed_mw must be positive")
            row = self._conn.execute(
                "SELECT load_mw FROM eg_substations WHERE substation_id = ?", (substation_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Substation {substation_id!r} not found")
            if row[0] < shed_mw:
                raise ValueError(f"Cannot shed {shed_mw} MW from substation at {row[0]} MW")
            new_load = round(row[0] - shed_mw, 2)
            self._conn.execute(
                "UPDATE eg_substations SET load_mw = ? WHERE substation_id = ?", (new_load, substation_id)
            )
            self._conn.commit()
            return {"substation_id": substation_id, "load_mw": new_load}

        def adjust_meter_cap(access_token: str, meter_id: str, kw_cap: float) -> dict[str, Any]:
            self._require_auth(access_token)
            if kw_cap <= 0:
                raise ValueError("kw_cap must be positive")
            cur = self._conn.execute("UPDATE eg_meters SET kw_cap = ? WHERE meter_id = ?", (kw_cap, meter_id))
            if cur.rowcount == 0:
                raise ValueError(f"Meter {meter_id!r} not found")
            self._conn.commit()
            return {"meter_id": meter_id, "kw_cap": kw_cap}

        def schedule_maintenance(access_token: str, substation_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE eg_substations SET status = 'maintenance' WHERE substation_id = ?", (substation_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Substation {substation_id!r} not found")
            self._conn.commit()
            return {"substation_id": substation_id, "status": "maintenance"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_substations",
                method="GET",
                path="/energy_grid/substations",
                description="List substations with optional zone and min_load_mw filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("zone", "string", required=False, default=None),
                    _param("min_load_mw", "number", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"substation_id": "string", "zone": "string", "load_mw": 55.0}]},
                is_mutating=False,
            ),
            list_substations,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_substation",
                method="GET",
                path="/energy_grid/substations/detail",
                description="Fetch a single substation by substation_id.",
                parameters=(_token_param(self.app_name), _param("substation_id", "string")),
                response_schemas={"success": {"substation_id": "string", "load_mw": 55.0}},
                is_mutating=False,
            ),
            get_substation,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_meters",
                method="GET",
                path="/energy_grid/meters",
                description="List smart meters with optional substation_id filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("substation_id", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"meter_id": "string", "kw_cap": 250.0, "peak_kw": 180.0}]},
                is_mutating=False,
            ),
            list_meters,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_alerts",
                method="GET",
                path="/energy_grid/alerts",
                description="List grid alerts with optional severity and status filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("severity", "string", required=False, default=None),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"alert_id": "string", "severity": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_alerts,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="acknowledge_alert",
                method="PATCH",
                path="/energy_grid/alerts/ack",
                description="Acknowledge an open grid alert.",
                parameters=(_token_param(self.app_name), _param("alert_id", "string")),
                response_schemas={"success": {"alert_id": "string", "status": "acknowledged"}},
                is_mutating=True,
            ),
            acknowledge_alert,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="shed_substation_load",
                method="PATCH",
                path="/energy_grid/substations/shed",
                description="Reduce electrical load on a substation by shed_mw.",
                parameters=(
                    _token_param(self.app_name),
                    _param("substation_id", "string"),
                    _param("shed_mw", "number"),
                ),
                response_schemas={"success": {"substation_id": "string", "load_mw": 45.0}},
                is_mutating=True,
            ),
            shed_substation_load,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="adjust_meter_cap",
                method="PATCH",
                path="/energy_grid/meters/cap",
                description="Update the kilowatt cap on a smart meter.",
                parameters=(_token_param(self.app_name), _param("meter_id", "string"), _param("kw_cap", "number")),
                response_schemas={"success": {"meter_id": "string", "kw_cap": 300.0}},
                is_mutating=True,
            ),
            adjust_meter_cap,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="schedule_maintenance",
                method="PATCH",
                path="/energy_grid/substations/maintenance",
                description="Place a substation into scheduled maintenance mode.",
                parameters=(_token_param(self.app_name), _param("substation_id", "string")),
                response_schemas={"success": {"substation_id": "string", "status": "maintenance"}},
                is_mutating=True,
            ),
            schedule_maintenance,
        )


class CivicPermitsApp(SyntheticApp):
    """Municipal building permit applications, safety inspections, and fee assessments."""

    app_name = "civic_permits"
    tables = ("cp_applications", "cp_inspections", "cp_fees")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cp_applications (
                permit_id TEXT PRIMARY KEY,
                district TEXT NOT NULL,
                applicant_type TEXT NOT NULL,
                submitted_date TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cp_inspections (
                inspection_id TEXT PRIMARY KEY,
                permit_id TEXT NOT NULL,
                inspector_notes TEXT NOT NULL,
                passed INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cp_fees (
                fee_id TEXT PRIMARY KEY,
                permit_id TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        districts = ["harbor", "midtown", "hillside", "river"]
        for i in range(8):
            pid = f"PRM-{400 + i}"
            app_type = "greenhouse" if i % 2 == 0 else "commercial"
            status = "pending" if i < 6 else "approved"
            self._conn.execute(
                "INSERT INTO cp_applications VALUES (?, ?, ?, ?, ?)",
                (pid, districts[i % len(districts)], app_type, f"2026-11-{10 + i * 2:02d}", status),
            )
            passed = 0 if i == 3 else 1
            self._conn.execute(
                "INSERT INTO cp_inspections VALUES (?, ?, ?, ?)",
                (
                    f"INS-{500 + i}",
                    pid,
                    "Site safety checklist verified" if passed else "Pending vent upgrade",
                    passed,
                ),
            )
            self._conn.execute(
                "INSERT INTO cp_fees VALUES (?, ?, ?, ?)",
                (f"FEE-{600 + i}", pid, float(120 + i * 40), "unpaid" if i % 2 == 0 else "paid"),
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("permits")

        def list_applications(
            access_token: str,
            district: str | None = None,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT permit_id, district, applicant_type, submitted_date, status FROM cp_applications WHERE 1=1"
            args: list[Any] = []
            if district:
                sql += " AND district = ?"
                args.append(district)
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY permit_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_application(access_token: str, permit_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            rows = self._rows_to_dicts(
                self._conn.execute(
                    "SELECT permit_id, district, applicant_type, submitted_date, status FROM cp_applications WHERE permit_id = ?",
                    (permit_id,),
                )
            )
            if not rows:
                raise ValueError(f"Permit {permit_id!r} not found")
            return rows[0]

        def list_inspections(
            access_token: str,
            permit_id: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT inspection_id, permit_id, inspector_notes, passed FROM cp_inspections WHERE 1=1"
            args: list[Any] = []
            if permit_id:
                sql += " AND permit_id = ?"
                args.append(permit_id)
            sql += " ORDER BY inspection_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_fees(
            access_token: str,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT fee_id, permit_id, amount_usd, status FROM cp_fees WHERE 1=1"
            args: list[Any] = []
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY fee_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def approve_application(access_token: str, permit_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            insp = self._conn.execute("SELECT passed FROM cp_inspections WHERE permit_id = ?", (permit_id,)).fetchone()
            if insp is None or insp[0] != 1:
                raise ValueError(f"Permit {permit_id!r} has no passing inspection")
            cur = self._conn.execute(
                "UPDATE cp_applications SET status = 'approved' WHERE permit_id = ?", (permit_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Permit {permit_id!r} not found")
            self._conn.commit()
            return {"permit_id": permit_id, "status": "approved"}

        def reject_application(access_token: str, permit_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE cp_applications SET status = 'rejected' WHERE permit_id = ?", (permit_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Permit {permit_id!r} not found")
            self._conn.commit()
            return {"permit_id": permit_id, "status": "rejected"}

        def schedule_inspection(access_token: str, permit_id: str, inspector_notes: str) -> dict[str, Any]:
            self._require_auth(access_token)
            row = self._conn.execute(
                "SELECT permit_id FROM cp_applications WHERE permit_id = ?", (permit_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Permit {permit_id!r} not found")
            insp_id = f"INS-NEW-{permit_id.split('-')[1]}"
            self._conn.execute(
                "INSERT OR REPLACE INTO cp_inspections VALUES (?, ?, ?, 1)",
                (insp_id, permit_id, inspector_notes),
            )
            self._conn.commit()
            return {"inspection_id": insp_id, "permit_id": permit_id, "passed": 1}

        def waive_permit_fee(access_token: str, fee_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE cp_fees SET status = 'waived' WHERE fee_id = ?", (fee_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Fee {fee_id!r} not found")
            self._conn.commit()
            return {"fee_id": fee_id, "status": "waived"}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_applications",
                method="GET",
                path="/civic_permits/applications",
                description="List building permit applications with optional district and status filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("district", "string", required=False, default=None),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"permit_id": "string", "district": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_applications,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_application",
                method="GET",
                path="/civic_permits/applications/detail",
                description="Fetch details for a single permit application.",
                parameters=(_token_param(self.app_name), _param("permit_id", "string")),
                response_schemas={"success": {"permit_id": "string", "status": "string"}},
                is_mutating=False,
            ),
            get_application,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_inspections",
                method="GET",
                path="/civic_permits/inspections",
                description="List safety inspection records with optional permit_id filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("permit_id", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"inspection_id": "string", "passed": 1}]},
                is_mutating=False,
            ),
            list_inspections,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_fees",
                method="GET",
                path="/civic_permits/fees",
                description="List permit fee assessments with optional status filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"fee_id": "string", "amount_usd": 120.0, "status": "string"}]},
                is_mutating=False,
            ),
            list_fees,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="approve_application",
                method="PATCH",
                path="/civic_permits/applications/approve",
                description="Approve a permit application with a passing inspection.",
                parameters=(_token_param(self.app_name), _param("permit_id", "string")),
                response_schemas={"success": {"permit_id": "string", "status": "approved"}},
                is_mutating=True,
            ),
            approve_application,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reject_application",
                method="PATCH",
                path="/civic_permits/applications/reject",
                description="Reject a pending permit application.",
                parameters=(_token_param(self.app_name), _param("permit_id", "string")),
                response_schemas={"success": {"permit_id": "string", "status": "rejected"}},
                is_mutating=True,
            ),
            reject_application,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="schedule_inspection",
                method="POST",
                path="/civic_permits/inspections",
                description="Record a completed safety inspection for a permit.",
                parameters=(
                    _token_param(self.app_name),
                    _param("permit_id", "string"),
                    _param("inspector_notes", "string"),
                ),
                response_schemas={"success": {"inspection_id": "string", "passed": 1}},
                is_mutating=True,
            ),
            schedule_inspection,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="waive_permit_fee",
                method="PATCH",
                path="/civic_permits/fees/waive",
                description="Waive an unpaid permit assessment fee.",
                parameters=(_token_param(self.app_name), _param("fee_id", "string")),
                response_schemas={"success": {"fee_id": "string", "status": "waived"}},
                is_mutating=True,
            ),
            waive_permit_fee,
        )


class AgroGreenhouseApp(SyntheticApp):
    """Controlled-environment greenhouse bays, moisture sensors, and crop harvests."""

    app_name = "agro_greenhouse"
    tables = ("ag_bays", "ag_sensors", "ag_harvests")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ag_bays (
                bay_id TEXT PRIMARY KEY,
                district TEXT NOT NULL,
                crop_type TEXT NOT NULL,
                temp_c REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ag_sensors (
                sensor_id TEXT PRIMARY KEY,
                bay_id TEXT NOT NULL,
                moisture_pct REAL NOT NULL,
                recorded_date TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ag_harvests (
                harvest_id TEXT PRIMARY KEY,
                bay_id TEXT NOT NULL,
                yield_kg REAL NOT NULL,
                harvest_date TEXT NOT NULL
            );
            """
        )
        districts = ["harbor", "midtown", "hillside", "river"]
        crops = ["tomato", "basil", "lettuce", "pepper"]
        for i in range(8):
            bid = f"BAY-{10 + i}"
            self._conn.execute(
                "INSERT INTO ag_bays VALUES (?, ?, ?, ?, 'active')",
                (bid, districts[i % len(districts)], crops[i % len(crops)], float(21 + (i % 3))),
            )
            self._conn.execute(
                "INSERT INTO ag_sensors VALUES (?, ?, ?, ?)",
                (f"SNS-{200 + i}", bid, float(22 + i * 5), f"2026-12-0{1 + (i % 6)}"),
            )
            self._conn.execute(
                "INSERT INTO ag_harvests VALUES (?, ?, ?, ?)",
                (f"HRV-{300 + i}", bid, float(40 + i * 12.5), f"2026-11-{12 + i * 2:02d}"),
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("agro")

        def list_bays(
            access_token: str,
            district: str | None = None,
            crop_type: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT bay_id, district, crop_type, temp_c, status FROM ag_bays WHERE 1=1"
            args: list[Any] = []
            if district:
                sql += " AND district = ?"
                args.append(district)
            if crop_type:
                sql += " AND crop_type = ?"
                args.append(crop_type)
            sql += " ORDER BY bay_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_bay(access_token: str, bay_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            rows = self._rows_to_dicts(
                self._conn.execute(
                    "SELECT bay_id, district, crop_type, temp_c, status FROM ag_bays WHERE bay_id = ?",
                    (bay_id,),
                )
            )
            if not rows:
                raise ValueError(f"Bay {bay_id!r} not found")
            return rows[0]

        def list_sensors(
            access_token: str,
            bay_id: str | None = None,
            max_moisture_pct: float | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT sensor_id, bay_id, moisture_pct, recorded_date FROM ag_sensors WHERE 1=1"
            args: list[Any] = []
            if bay_id:
                sql += " AND bay_id = ?"
                args.append(bay_id)
            if max_moisture_pct is not None:
                sql += " AND moisture_pct <= ?"
                args.append(float(max_moisture_pct))
            sql += " ORDER BY sensor_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_harvests(
            access_token: str,
            bay_id: str | None = None,
            after_date: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT harvest_id, bay_id, yield_kg, harvest_date FROM ag_harvests WHERE 1=1"
            args: list[Any] = []
            if bay_id:
                sql += " AND bay_id = ?"
                args.append(bay_id)
            if after_date:
                sql += " AND harvest_date >= ?"
                args.append(after_date)
            sql += " ORDER BY harvest_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def trigger_irrigation(access_token: str, bay_id: str, moisture_delta: float = 10.0) -> dict[str, Any]:
            self._require_auth(access_token)
            if moisture_delta <= 0:
                raise ValueError("moisture_delta must be positive")
            cur = self._conn.execute(
                "UPDATE ag_sensors SET moisture_pct = moisture_pct + ? WHERE bay_id = ?", (moisture_delta, bay_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"No sensor found for bay {bay_id!r}")
            self._conn.commit()
            return {"bay_id": bay_id, "moisture_delta": moisture_delta, "irrigated": True}

        def adjust_temp_setpoint(access_token: str, bay_id: str, temp_c: float) -> dict[str, Any]:
            self._require_auth(access_token)
            if temp_c < 10.0 or temp_c > 38.0:
                raise ValueError(f"temp_c={temp_c} out of safe range [10, 38]")
            cur = self._conn.execute("UPDATE ag_bays SET temp_c = ? WHERE bay_id = ?", (temp_c, bay_id))
            if cur.rowcount == 0:
                raise ValueError(f"Bay {bay_id!r} not found")
            self._conn.commit()
            return {"bay_id": bay_id, "temp_c": temp_c}

        def quarantine_bay(access_token: str, bay_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE ag_bays SET status = 'quarantined' WHERE bay_id = ?", (bay_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Bay {bay_id!r} not found")
            self._conn.commit()
            return {"bay_id": bay_id, "status": "quarantined"}

        def record_harvest(
            access_token: str, harvest_id: str, bay_id: str, yield_kg: float, harvest_date: str
        ) -> dict[str, Any]:
            self._require_auth(access_token)
            if yield_kg <= 0:
                raise ValueError("yield_kg must be positive")
            bay = self._conn.execute("SELECT bay_id FROM ag_bays WHERE bay_id = ?", (bay_id,)).fetchone()
            if bay is None:
                raise ValueError(f"Bay {bay_id!r} not found")
            self._conn.execute(
                "INSERT INTO ag_harvests VALUES (?, ?, ?, ?)", (harvest_id, bay_id, yield_kg, harvest_date)
            )
            self._conn.commit()
            return {"harvest_id": harvest_id, "bay_id": bay_id, "yield_kg": yield_kg}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_bays",
                method="GET",
                path="/agro_greenhouse/bays",
                description="List greenhouse bays with optional district and crop_type filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("district", "string", required=False, default=None),
                    _param("crop_type", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"bay_id": "string", "crop_type": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_bays,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_bay",
                method="GET",
                path="/agro_greenhouse/bays/detail",
                description="Fetch details for a single greenhouse bay.",
                parameters=(_token_param(self.app_name), _param("bay_id", "string")),
                response_schemas={"success": {"bay_id": "string", "temp_c": 21.0}},
                is_mutating=False,
            ),
            get_bay,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_sensors",
                method="GET",
                path="/agro_greenhouse/sensors",
                description="List moisture sensor readings with optional bay_id and max_moisture_pct filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("bay_id", "string", required=False, default=None),
                    _param("max_moisture_pct", "number", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"sensor_id": "string", "moisture_pct": 22.0}]},
                is_mutating=False,
            ),
            list_sensors,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_harvests",
                method="GET",
                path="/agro_greenhouse/harvests",
                description="List crop harvest logs with optional bay_id and after_date filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("bay_id", "string", required=False, default=None),
                    _param("after_date", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"harvest_id": "string", "yield_kg": 40.0, "harvest_date": "string"}]},
                is_mutating=False,
            ),
            list_harvests,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="trigger_irrigation",
                method="POST",
                path="/agro_greenhouse/bays/irrigate",
                description="Run an irrigation cycle on a greenhouse bay.",
                parameters=(
                    _token_param(self.app_name),
                    _param("bay_id", "string"),
                    _param("moisture_delta", "number", required=False, default=10.0),
                ),
                response_schemas={"success": {"bay_id": "string", "irrigated": True}},
                is_mutating=True,
            ),
            trigger_irrigation,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="adjust_temp_setpoint",
                method="PATCH",
                path="/agro_greenhouse/bays/temp",
                description="Adjust the temperature setpoint (C) for a greenhouse bay.",
                parameters=(_token_param(self.app_name), _param("bay_id", "string"), _param("temp_c", "number")),
                response_schemas={"success": {"bay_id": "string", "temp_c": 22.0}},
                is_mutating=True,
            ),
            adjust_temp_setpoint,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="quarantine_bay",
                method="PATCH",
                path="/agro_greenhouse/bays/quarantine",
                description="Quarantine a greenhouse bay.",
                parameters=(_token_param(self.app_name), _param("bay_id", "string")),
                response_schemas={"success": {"bay_id": "string", "status": "quarantined"}},
                is_mutating=True,
            ),
            quarantine_bay,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="record_harvest",
                method="POST",
                path="/agro_greenhouse/harvests",
                description="Log a new crop harvest yield entry.",
                parameters=(
                    _token_param(self.app_name),
                    _param("harvest_id", "string"),
                    _param("bay_id", "string"),
                    _param("yield_kg", "number"),
                    _param("harvest_date", "string"),
                ),
                response_schemas={"success": {"harvest_id": "string", "yield_kg": 50.0}},
                is_mutating=True,
            ),
            record_harvest,
        )


class TransitRailApp(SyntheticApp):
    """Regional commuter rail trains, station platforms, dispatch holds, and incidents."""

    app_name = "transit_rail"
    tables = ("tr_trains", "tr_stations", "tr_incidents")

    def _init_schema_and_seed(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tr_trains (
                train_id TEXT PRIMARY KEY,
                corridor TEXT NOT NULL,
                delay_min INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tr_stations (
                station_id TEXT PRIMARY KEY,
                corridor TEXT NOT NULL,
                platform TEXT NOT NULL,
                passenger_load INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tr_incidents (
                incident_id TEXT PRIMARY KEY,
                corridor TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        corridors = ["north", "south", "east", "west"]
        for i in range(8):
            corr = corridors[i % len(corridors)]
            self._conn.execute(
                "INSERT INTO tr_trains VALUES (?, ?, ?, 'running')",
                (f"TRN-{100 + i}", corr, 4 + i * 5),
            )
            self._conn.execute(
                "INSERT INTO tr_stations VALUES (?, ?, ?, ?)",
                (f"STN-{200 + i}", corr, f"P{1 + (i % 4)}", 120 + i * 35),
            )
            self._conn.execute(
                "INSERT INTO tr_incidents VALUES (?, ?, ?, 'open')",
                (f"INC-{300 + i}", corr, "major" if i >= 4 else "minor"),
            )
        self._conn.commit()

    def _register_endpoints(self) -> None:
        self._register_auth_endpoints("rail")

        def list_trains(
            access_token: str,
            corridor: str | None = None,
            min_delay_min: int | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT train_id, corridor, delay_min, status FROM tr_trains WHERE 1=1"
            args: list[Any] = []
            if corridor:
                sql += " AND corridor = ?"
                args.append(corridor)
            if min_delay_min is not None:
                sql += " AND delay_min >= ?"
                args.append(int(min_delay_min))
            sql += " ORDER BY train_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def get_train(access_token: str, train_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            rows = self._rows_to_dicts(
                self._conn.execute(
                    "SELECT train_id, corridor, delay_min, status FROM tr_trains WHERE train_id = ?",
                    (train_id,),
                )
            )
            if not rows:
                raise ValueError(f"Train {train_id!r} not found")
            return rows[0]

        def list_stations(
            access_token: str,
            corridor: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT station_id, corridor, platform, passenger_load FROM tr_stations WHERE 1=1"
            args: list[Any] = []
            if corridor:
                sql += " AND corridor = ?"
                args.append(corridor)
            sql += " ORDER BY station_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def list_incidents(
            access_token: str,
            corridor: str | None = None,
            status: str | None = None,
            page_index: int = 0,
            page_limit: int = 5,
        ) -> list[dict[str, Any]]:
            self._require_auth(access_token)
            sql = "SELECT incident_id, corridor, severity, status FROM tr_incidents WHERE 1=1"
            args: list[Any] = []
            if corridor:
                sql += " AND corridor = ?"
                args.append(corridor)
            if status:
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY incident_id"
            return self._paginate(self._rows_to_dicts(self._conn.execute(sql, args)), page_index, page_limit)

        def reroute_train(access_token: str, train_id: str, corridor: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE tr_trains SET corridor = ? WHERE train_id = ?", (corridor, train_id))
            if cur.rowcount == 0:
                raise ValueError(f"Train {train_id!r} not found")
            self._conn.commit()
            return {"train_id": train_id, "corridor": corridor}

        def hold_train(access_token: str, train_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute("UPDATE tr_trains SET status = 'held' WHERE train_id = ?", (train_id,))
            if cur.rowcount == 0:
                raise ValueError(f"Train {train_id!r} not found")
            self._conn.commit()
            return {"train_id": train_id, "status": "held"}

        def resolve_incident(access_token: str, incident_id: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE tr_incidents SET status = 'resolved' WHERE incident_id = ?", (incident_id,)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Incident {incident_id!r} not found")
            self._conn.commit()
            return {"incident_id": incident_id, "status": "resolved"}

        def update_station_platform(access_token: str, station_id: str, platform: str) -> dict[str, Any]:
            self._require_auth(access_token)
            cur = self._conn.execute(
                "UPDATE tr_stations SET platform = ? WHERE station_id = ?", (platform, station_id)
            )
            if cur.rowcount == 0:
                raise ValueError(f"Station {station_id!r} not found")
            self._conn.commit()
            return {"station_id": station_id, "platform": platform}

        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_trains",
                method="GET",
                path="/transit_rail/trains",
                description="List active trains with optional corridor and min_delay_min filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("corridor", "string", required=False, default=None),
                    _param("min_delay_min", "integer", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"train_id": "string", "delay_min": 4, "status": "string"}]},
                is_mutating=False,
            ),
            list_trains,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="get_train",
                method="GET",
                path="/transit_rail/trains/detail",
                description="Fetch details for a single train.",
                parameters=(_token_param(self.app_name), _param("train_id", "string")),
                response_schemas={"success": {"train_id": "string", "corridor": "string", "status": "string"}},
                is_mutating=False,
            ),
            get_train,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_stations",
                method="GET",
                path="/transit_rail/stations",
                description="List rail stations with optional corridor filter.",
                parameters=(
                    _token_param(self.app_name),
                    _param("corridor", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"station_id": "string", "platform": "string", "passenger_load": 120}]},
                is_mutating=False,
            ),
            list_stations,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="list_incidents",
                method="GET",
                path="/transit_rail/incidents",
                description="List corridor rail incidents with optional corridor and status filters.",
                parameters=(
                    _token_param(self.app_name),
                    _param("corridor", "string", required=False, default=None),
                    _param("status", "string", required=False, default=None),
                    *_page_params(),
                ),
                response_schemas={"success": [{"incident_id": "string", "severity": "string", "status": "string"}]},
                is_mutating=False,
            ),
            list_incidents,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="reroute_train",
                method="PATCH",
                path="/transit_rail/trains/reroute",
                description="Assign a train to a different rail corridor.",
                parameters=(_token_param(self.app_name), _param("train_id", "string"), _param("corridor", "string")),
                response_schemas={"success": {"train_id": "string", "corridor": "string"}},
                is_mutating=True,
            ),
            reroute_train,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="hold_train",
                method="PATCH",
                path="/transit_rail/trains/hold",
                description="Place a dispatch hold on a train.",
                parameters=(_token_param(self.app_name), _param("train_id", "string")),
                response_schemas={"success": {"train_id": "string", "status": "held"}},
                is_mutating=True,
            ),
            hold_train,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="resolve_incident",
                method="PATCH",
                path="/transit_rail/incidents/resolve",
                description="Mark an open corridor incident resolved.",
                parameters=(_token_param(self.app_name), _param("incident_id", "string")),
                response_schemas={"success": {"incident_id": "string", "status": "resolved"}},
                is_mutating=True,
            ),
            resolve_incident,
        )
        self.register(
            EndpointDoc(
                app_name=self.app_name,
                api_name="update_station_platform",
                method="PATCH",
                path="/transit_rail/stations/platform",
                description="Reassign active boarding platform for a station.",
                parameters=(_token_param(self.app_name), _param("station_id", "string"), _param("platform", "string")),
                response_schemas={"success": {"station_id": "string", "platform": "string"}},
                is_mutating=True,
            ),
            update_station_platform,
        )


APP_BUILDERS: dict[str, type[SyntheticApp]] = {
    "notice_board": NoticeBoardApp,
    "clinic_desk": ClinicDeskApp,
    "fleet_ops": FleetOpsApp,
    "library_hub": LibraryHubApp,
    "grant_portal": GrantPortalApp,
    "lab_inventory": LabInventoryApp,
    "campus_housing": CampusHousingApp,
    "freight_dock": FreightDockApp,
    "energy_grid": EnergyGridApp,
    "civic_permits": CivicPermitsApp,
    "agro_greenhouse": AgroGreenhouseApp,
    "transit_rail": TransitRailApp,
}

# Programmatic safeguard ensuring zero overlap with AppWorld's 9 applications.
assert APPWORLD_RESERVED_APPS.isdisjoint(APP_BUILDERS.keys())


def snapshot_sqlite_db(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    """Read a deterministic JSON-serializable snapshot of all SQLite user tables."""
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    snap: dict[str, list[dict[str, Any]]] = {}
    for table in tables:
        cur = conn.execute(f"SELECT * FROM {table}")  # noqa: S608
        cols = [col[0] for col in cur.description]
        rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
        rows.sort(key=lambda d: json.dumps(d, sort_keys=True))
        snap[table] = rows
    return snap
