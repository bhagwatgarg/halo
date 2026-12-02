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

        def login(email: str, password: str) -> dict[str, str]:
            if email != self._credentials["email"] or password != self._credentials["password"]:
                raise PermissionError(f"Invalid credentials for {self.app_name}")
            digest = hashlib.sha256(f"{self.app_name}:{email}:{len(self._tokens)}".encode()).hexdigest()[:20]
            token = f"tok_{self.app_name}_{digest}"
            self._tokens[token] = email
            return {"access_token": token, "email": email}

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
                    _param("email", "string", description="Supervisor email address."),
                    _param("password", "string", description="Account password."),
                ),
                response_schemas={"success": {"access_token": "string", "email": "string"}},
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
        ]
        appts = []
        invs = []
        for idx in range(8):
            aid = f"APT-{100 + idx}"
            pat = patients[idx % len(patients)]
            doc = doctors[idx % len(doctors)]
            dept = depts[idx % len(depts)]
            status = "scheduled" if idx < 6 else "completed"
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


APP_BUILDERS: dict[str, type[SyntheticApp]] = {
    "notice_board": NoticeBoardApp,
    "clinic_desk": ClinicDeskApp,
    "fleet_ops": FleetOpsApp,
    "library_hub": LibraryHubApp,
    "grant_portal": GrantPortalApp,
    "lab_inventory": LabInventoryApp,
    "campus_housing": CampusHousingApp,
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
