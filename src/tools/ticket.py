from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import structlog

from src.utils.exceptions import ActionExecutionError
from src.utils.synthetic_tickets import fetch_indexed_tickets

from ..safety.path_validator import WORKSPACE_ROOT, atomic_write_json

log = structlog.get_logger(__name__)

_TICKETS_FILE = WORKSPACE_ROOT / "tickets.json"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SEED_FILE = _REPO_ROOT / "data" / "knowledge" / "tickets" / "synthetic_tickets.json"

_tickets_lock = threading.Lock()

# PostgreSQL Support
_pg_pool: Any = None


def get_pg_pool() -> Any:
    """Returns active psycopg_pool ConnectionPool if PostgreSQL is configured."""
    global _pg_pool
    if _pg_pool is not None:
        return _pg_pool

    pg_url = os.getenv("POSTGRES_URL", os.getenv("DATABASE_URL"))
    if not pg_url:
        return None

    try:
        from src.utils.config import get_settings
        from src.utils.db import create_sync_pool

        settings = get_settings()

        _pg_pool = create_sync_pool(
            settings.postgres_sync_url,
            min_size=1,
            max_size=5,
            timeout=5.0,
            max_idle=settings.postgres_max_idle_time,
            connect_kwargs={
                "keepalives": settings.postgres_keepalives,
                "keepalives_idle": settings.postgres_keepalives_idle,
                "keepalives_interval": settings.postgres_keepalives_interval,
                "keepalives_count": settings.postgres_keepalives_count,
            },
        )
        if _pg_pool is None:
            return None
        _init_pg_tickets_table(_pg_pool)
        log.info("ticket_handler.postgres_connected", url=pg_url.split("@")[-1])
    except Exception as exc:
        log.warning("ticket_handler.postgres_init_failed", error=str(exc))
        _pg_pool = None

    return _pg_pool


def _init_pg_tickets_table(pool: Any) -> None:
    """Creates the tickets table in PostgreSQL and ensures seed tickets exist."""
    try:
        from src.utils.db.tickets import ensure_tickets_table, seed_tickets

        with pool.connection() as conn:
            ensure_tickets_table(conn)
            seed_data = _load_seed_tickets()
            if seed_data:
                seeded = seed_tickets(conn, seed_data, update_on_conflict=False)
                log.info("ticket_handler.pg_seeded", count=seeded)
    except Exception as exc:
        log.error("ticket_handler.pg_ddl_error", error=str(exc))


def _load_seed_tickets() -> list[dict[str, Any]]:
    """Load canonical tickets from local files or the active vector index."""
    for p in (_SEED_FILE, _TICKETS_FILE):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return data
            except Exception:
                continue
    return fetch_indexed_tickets()


# File-Based Fallback
def _load_tickets() -> list[dict[str, Any]]:
    """Load tickets from active workspace or fall back to seed file."""
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)

    if not _TICKETS_FILE.exists():
        seeds = _load_seed_tickets()
        if not seeds:
            raise ActionExecutionError("Ticket database and indexed seed records are unavailable.")
        atomic_write_json(_TICKETS_FILE, seeds)

    try:
        data = json.loads(_TICKETS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as exc:
        log.error("ticket_handler.load_error", error=str(exc))
        raise ActionExecutionError(f"Failed to load ticket database: {exc}") from exc


def _save_tickets(tickets: list[dict[str, Any]]) -> None:
    """Atomic write of updated tickets list to the workspace."""
    try:
        atomic_write_json(_TICKETS_FILE, tickets)
    except Exception as exc:
        log.error("ticket_handler.save_error", error=str(exc))
        raise ActionExecutionError(f"Failed to write ticket database: {exc}") from exc


def _find_ticket(tickets: list[dict[str, Any]], ticket_id: str) -> dict[str, Any] | None:
    """Find ticket by ID using case-insensitive, whitespace-normalized matching."""
    norm_id = ticket_id.strip().upper()
    for ticket in tickets:
        t_id = str(ticket.get("id") or ticket.get("ticket_id") or "").strip().upper()
        if t_id == norm_id:
            return ticket
    return None


def _mutate_ticket(
    ticket_id: str,
    new_status: str,
    ticket_updates: dict[str, Any],
    result_dict: dict[str, Any],
    log_event: str,
    priority_upgrade: bool = False,
) -> dict[str, Any]:
    """
    Helper encapsulating ticket mutation with PostgreSQL SELECT ... FOR UPDATE row locks,
    falling back to local file locking if Postgres is unavailable.
    """
    pool = get_pg_pool()
    if pool is not None:
        try:
            from src.utils.config import get_settings

            generation = get_settings().synthetic_dataset_generation
            norm_id = ticket_id.strip().upper()
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id FROM tickets WHERE UPPER(id) = %s "
                        "AND payload->>'dataset_generation' = %s;",
                        (norm_id, generation),
                    )
                    exists = cur.fetchone()
                if not exists:
                    found_seed = _find_ticket(_load_seed_tickets(), ticket_id)
                    if found_seed:
                        from src.utils.db.tickets import seed_tickets

                        seed_tickets(conn, [found_seed], update_on_conflict=False)

                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, title, status, priority, payload FROM tickets "
                        "WHERE UPPER(id) = %s AND payload->>'dataset_generation' = %s FOR UPDATE;",
                        (norm_id, generation),
                    )
                    row = cur.fetchone()
                    if not row:
                        raise ActionExecutionError(
                            f"Ticket '{ticket_id}' not found in PostgreSQL database."
                        )

                    payload = row[4] or {}
                    payload["status"] = new_status
                    for k, v in ticket_updates.items():
                        payload[k] = v

                    updated_priority = row[3]
                    if priority_upgrade and updated_priority not in ("high", "critical"):
                        updated_priority = "high"
                        payload["priority"] = "high"

                    cur.execute(
                        """
                        UPDATE tickets
                        SET status = %s, priority = %s, payload = %s, updated_at = CURRENT_TIMESTAMP
                        WHERE UPPER(id) = %s;
                        """,
                        (new_status, updated_priority, json.dumps(payload), norm_id),
                    )

            log.info(log_event, ticket_id=ticket_id, backend="postgres")
            res: dict[str, Any] = {
                "ticket_id": ticket_id,
                "status_updated_to": new_status,
                "success": True,
            }
            if priority_upgrade:
                res["priority"] = updated_priority
            res.update(result_dict)
            return res
        except ActionExecutionError:
            raise
        except Exception as exc:
            log.error("ticket_handler.pg_mutate_failed", error=exc.__class__.__name__)
            raise ActionExecutionError("Ticket update failed.") from exc

    # File-based fallback
    with _tickets_lock:
        tickets = _load_tickets()
        ticket = _find_ticket(tickets, ticket_id)
        if not ticket:
            raise ActionExecutionError(f"Ticket '{ticket_id}' not found in active database.")

        ticket["status"] = new_status
        for k, v in ticket_updates.items():
            ticket[k] = v

        if priority_upgrade and ticket.get("priority", "medium") not in ("high", "critical"):
            ticket["priority"] = "high"

        _save_tickets(tickets)
        updated_priority = ticket.get("priority")

    log.info(log_event, ticket_id=ticket_id, backend="file")
    res = {
        "ticket_id": ticket_id,
        "status_updated_to": new_status,
        "success": True,
    }
    if priority_upgrade:
        res["priority"] = updated_priority
    res.update(result_dict)
    return res


def execute_auto_respond(
    ticket_id: str | None, response_text: str, evidence: str
) -> dict[str, Any]:
    """Auto-respond to a ticket or general question, citing specific evidence."""
    if not evidence or not evidence.strip():
        raise ActionExecutionError("evidence (cited fact from knowledge base) must be provided.")
    if not response_text or not response_text.strip():
        raise ActionExecutionError("response_text cannot be empty.")

    result_meta: dict[str, Any] = {
        "response": response_text,
        "evidence_cited": evidence,
        "action": "auto_respond",
    }

    if ticket_id:
        res = _mutate_ticket(
            ticket_id=ticket_id,
            new_status="resolved",
            ticket_updates={"resolution_response": response_text, "evidence_cited": evidence},
            result_dict={},
            log_event="ticket_handler.auto_respond_success",
        )
        result_meta.update(res)
        result_meta["ticket_id"] = ticket_id
        result_meta["status_updated_to"] = "resolved"
    else:
        log.info("ticket_handler.general_auto_respond_success")

    return result_meta


def execute_get_ticket_status(ticket_id: str) -> dict[str, Any]:
    """Return a read-only ticket status summary from the active or seed ticket data."""
    if not ticket_id or not ticket_id.strip():
        raise ActionExecutionError("ticket_id is required.")

    ticket = _find_ticket(_load_seed_tickets(), ticket_id)
    if not ticket:
        raise ActionExecutionError(f"Ticket '{ticket_id}' not found in active database.")

    resolved_id = str(ticket.get("ticket_id") or ticket.get("id") or ticket_id).strip()
    return {
        "success": True,
        "action": "get_ticket_status",
        "ticket_id": resolved_id,
        "status": ticket.get("status", "UNKNOWN"),
        "priority": ticket.get("priority", "UNKNOWN"),
        "owner_team": ticket.get("owner_team", "Unassigned"),
        "subject": ticket.get("subject") or ticket.get("title", ""),
        "category": ticket.get("category", ""),
        "user_id": ticket.get("user_id") or ticket.get("user", ""),
        "description": ticket.get("description", ""),
        "created_at": ticket.get("created_at", ""),
        "updated_at": ticket.get("updated_at", ""),
        "resolved_at": ticket.get("resolved_at"),
    }


def execute_escalate(ticket_id: str, reason: str, evidence: str) -> dict[str, Any]:
    """Escalate a ticket to senior security staff, citing evidence."""
    if not ticket_id or not ticket_id.strip():
        raise ActionExecutionError("ticket_id is required.")
    if not reason or not reason.strip():
        raise ActionExecutionError("escalation reason is required.")
    if not evidence or not evidence.strip():
        raise ActionExecutionError("evidence justifying escalation must be provided.")

    return _mutate_ticket(
        ticket_id=ticket_id,
        new_status="escalated",
        ticket_updates={"escalation_reason": reason, "evidence_cited": evidence},
        result_dict={"reason": reason, "evidence_cited": evidence},
        log_event="ticket_handler.escalate_success",
        priority_upgrade=True,
    )


def execute_request_info(ticket_id: str, info_requested: str, evidence: str) -> dict[str, Any]:
    """Request more information from client, citing evidence of missing details."""
    if not ticket_id or not ticket_id.strip():
        raise ActionExecutionError("ticket_id is required.")
    if not info_requested or not info_requested.strip():
        raise ActionExecutionError("info_requested details are required.")
    if not evidence or not evidence.strip():
        raise ActionExecutionError("evidence justifying request must be provided.")

    return _mutate_ticket(
        ticket_id=ticket_id,
        new_status="pending",
        ticket_updates={"info_requested": info_requested, "evidence_cited": evidence},
        result_dict={"info_requested": info_requested, "evidence_cited": evidence},
        log_event="ticket_handler.request_info_success",
    )


def execute_close(ticket_id: str, reason: str, evidence: str) -> dict[str, Any]:
    """Close a ticket permanently, citing resolution verification evidence."""
    if not ticket_id or not ticket_id.strip():
        raise ActionExecutionError("ticket_id is required.")
    if not reason or not reason.strip():
        raise ActionExecutionError("closure reason is required.")
    if not evidence or not evidence.strip():
        raise ActionExecutionError("evidence justifying closure must be provided.")

    return _mutate_ticket(
        ticket_id=ticket_id,
        new_status="closed",
        ticket_updates={"closure_reason": reason, "evidence_cited": evidence},
        result_dict={"closure_reason": reason, "evidence_cited": evidence},
        log_event="ticket_handler.close_success",
    )


def _build_ticket_payload(
    new_id: str, cat_str: str, desc_str: str, user_str: str, valid_prio: str
) -> dict[str, Any]:
    """Build standardized ticket payload dict."""
    from src.utils.config import get_settings

    return {
        "id": new_id,
        "title": f"{cat_str}: {desc_str[:40]}...",
        "user": user_str,
        "category": cat_str,
        "priority": valid_prio,
        "description": desc_str,
        "status": "open",
        "dataset_generation": get_settings().synthetic_dataset_generation,
        "synthetic": True,
    }


def execute_create_ticket(
    user_name: str,
    category: str,
    priority: str,
    description: str,
    evidence: str = "",
) -> dict[str, Any]:
    """Create a new ticket with auto-generated ID (TK-XXX)."""
    user_str = (user_name or "Anonymous User").strip()
    desc_str = (description or "New IT Ticket Request").strip()
    cat_str = (category or "IT Support").strip()
    valid_prio = (priority or "medium").strip().lower()
    if valid_prio not in ("low", "medium", "high", "critical"):
        valid_prio = "medium"

    pool = get_pg_pool()
    if pool is not None:
        try:
            from src.utils.config import get_settings

            generation = get_settings().synthetic_dataset_generation
            with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(712034851);")
                cur.execute(
                    "SELECT MAX(CAST(SUBSTRING(id FROM 4) AS INTEGER)) FROM tickets "
                    "WHERE id LIKE %s AND payload->>'dataset_generation' = %s;",
                    ("TK-%", generation),
                )
                row = cur.fetchone()
                max_num = row[0] if (row and row[0] is not None) else 13
                new_id = f"TK-{max_num + 1:03d}"
                payload = _build_ticket_payload(new_id, cat_str, desc_str, user_str, valid_prio)
                cur.execute(
                    "INSERT INTO tickets (id, title, status, priority, payload) VALUES (%s, %s, %s, %s, %s);",
                    (new_id, payload["title"], "open", valid_prio, json.dumps(payload)),
                )
            log.info("ticket_handler.create_ticket_pg_success", ticket_id=new_id)
            return {
                "ticket_id": new_id,
                "status": "open",
                "user": user_str,
                "category": cat_str,
                "priority": valid_prio,
                "description": desc_str,
                "success": True,
            }
        except Exception as exc:
            log.error("ticket_handler.pg_create_failed", error=exc.__class__.__name__)
            raise ActionExecutionError("Ticket creation failed.") from exc

    with _tickets_lock:
        tickets = _load_tickets()
        nums = []
        for t in tickets:
            t_id = str(t.get("id", ""))
            m = re.search(r"\d+", t_id)
            if m:
                nums.append(int(m.group(0)))
        next_num = (max(nums) + 1) if nums else 14
        new_id = f"TK-{next_num:03d}"
        new_ticket = _build_ticket_payload(new_id, cat_str, desc_str, user_str, valid_prio)
        tickets.append(new_ticket)
        _save_tickets(tickets)

    log.info("ticket_handler.create_ticket_file_success", ticket_id=new_id)
    return {
        "ticket_id": new_id,
        "status": "open",
        "user": user_str,
        "category": cat_str,
        "priority": valid_prio,
        "description": desc_str,
        "success": True,
    }


_in_memory_quarantined_ips: set[str] = set()
_in_memory_unlocked_accounts: set[str] = set()
_security_redis = None


def _get_security_redis():
    global _security_redis
    if _security_redis is not None:
        return _security_redis
    from src.utils.config import get_settings

    settings = get_settings()
    if settings.redis_url:
        try:
            import redis

            _security_redis = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
            )
        except Exception:
            _security_redis = None
    return _security_redis


def get_synthetic_quarantined_ips(generation: str | None = None) -> set[str]:
    """Retrieve the set of quarantined IPs recorded in the synthetic store."""
    from src.utils.config import get_settings

    gen = generation or get_settings().synthetic_dataset_generation
    r = _get_security_redis()
    if r is not None:
        try:
            members = r.smembers(f"kraken:{gen}:synthetic:quarantined_ips")
            if members:
                return set(members)
        except Exception:
            pass
    return set(_in_memory_quarantined_ips)


def get_synthetic_unlocked_accounts(generation: str | None = None) -> set[str]:
    """Retrieve the set of unlocked accounts recorded in the synthetic store."""
    from src.utils.config import get_settings

    gen = generation or get_settings().synthetic_dataset_generation
    r = _get_security_redis()
    if r is not None:
        try:
            members = r.smembers(f"kraken:{gen}:synthetic:unlocked_accounts")
            if members:
                return set(members)
        except Exception:
            pass
    return set(_in_memory_unlocked_accounts)


def quarantine_ip_handler(
    ip: str, reason: str | None = None, evidence: str | None = None
) -> dict[str, Any]:
    """Change only synthetic firewall state and return a truthful receipt."""
    import random
    import uuid
    from datetime import UTC, datetime

    clean_ip = (ip or "").strip()
    clean_reason = (reason or "Suspicious port scanning / anomalous traffic").strip()
    job_id = f"PANW-COMMIT-JOB-{random.randint(100000, 999999)}"
    tx_id = f"FW-SEC-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now(UTC).isoformat()
    from src.utils.config import get_settings

    settings = get_settings()
    generation = settings.synthetic_dataset_generation

    if clean_ip:
        _in_memory_quarantined_ips.add(clean_ip)
        r = _get_security_redis()
        if r is not None:
            try:
                r.sadd(f"kraken:{generation}:synthetic:quarantined_ips", clean_ip)
                r.hset(
                    f"kraken:{generation}:synthetic:quarantine_records",
                    clean_ip,
                    json.dumps(
                        {
                            "ip": clean_ip,
                            "reason": clean_reason,
                            "job_id": job_id,
                            "transaction_id": tx_id,
                            "quarantined_at": timestamp,
                        }
                    ),
                )
            except Exception as exc:
                log.warning("action.quarantine_ip.redis_error", error=str(exc))

    log.info("action.quarantine_ip_dry_run", ip=clean_ip, reason=clean_reason, job_id=job_id)
    return {
        "success": True,
        "action": "quarantine_ip",
        "mode": "synthetic",
        "synthetic": True,
        "dataset_generation": generation,
        "ip": clean_ip,
        "status": "blocked_in_demo_data",
        "synthetic_target": "northstar-perimeter-firewall",
        "transaction_id": tx_id,
        "job_id": job_id,
        "firewall_rule": f"DENY_PERIMETER_{clean_ip}",
        "synthetic_receipt": {
            "rule_name": f"DENY_PERIMETER_{clean_ip}",
            "zone": "untrust",
            "action": "drop",
            "synthetic_sessions_terminated": random.randint(1, 7),
            "commit_status": "DEMO_ONLY",
        },
        "verification_status": "DEMO_STATE_CHANGED_NO_EXTERNAL_FIREWALL_CALLED",
        "executed_at": timestamp,
        "reason": clean_reason,
        "evidence": evidence or "",
        "message": (
            f"Quarantined {clean_ip} in Northstar demo records ({generation}). "
            f"No external firewall was called (Demo Job: {job_id}, Tx: {tx_id})."
        ),
    }


def unlock_account_handler(
    user_email: str, reason: str | None = None, evidence: str | None = None
) -> dict[str, Any]:
    """Change only synthetic identity state and return a truthful receipt."""
    import uuid
    from datetime import UTC, datetime

    clean_email = (user_email or "").strip()
    clean_reason = (reason or "Identity verified via SecOps portal").strip()
    tx_id = f"AZURE-GRAPH-TX-{uuid.uuid4().hex[:12].upper()}"
    timestamp = datetime.now(UTC).isoformat()
    from src.utils.config import get_settings

    settings = get_settings()
    generation = settings.synthetic_dataset_generation

    if clean_email:
        _in_memory_unlocked_accounts.add(clean_email)
        r = _get_security_redis()
        if r is not None:
            try:
                r.sadd(f"kraken:{generation}:synthetic:unlocked_accounts", clean_email)
                r.hset(
                    f"kraken:{generation}:synthetic:unlock_records",
                    clean_email,
                    json.dumps(
                        {
                            "user_email": clean_email,
                            "reason": clean_reason,
                            "transaction_id": tx_id,
                            "unlocked_at": timestamp,
                        }
                    ),
                )
            except Exception as exc:
                log.warning("action.unlock_account.redis_error", error=str(exc))

    log.info(
        "action.unlock_account_dry_run", user_email=clean_email, reason=clean_reason, tx_id=tx_id
    )
    return {
        "success": True,
        "action": "unlock_account",
        "mode": "synthetic",
        "synthetic": True,
        "dataset_generation": generation,
        "user_email": clean_email,
        "status": "unlocked_in_demo_data",
        "synthetic_target": "northstar-identity-directory",
        "transaction_id": tx_id,
        "lockout_cleared": False,
        "synthetic_receipt": {
            "is_locked_out": False,
            "account_enabled": True,
            "bad_password_count": 0,
            "reconciliation": "DEMO_ONLY",
        },
        "verification_status": "DEMO_STATE_CHANGED_NO_EXTERNAL_IDP_CALLED",
        "executed_at": timestamp,
        "reason": clean_reason,
        "evidence": evidence or "",
        "message": (
            f"Unlocked {clean_email} in Northstar demo records ({generation}). "
            f"No external identity provider was called (Demo Tx: {tx_id})."
        ),
    }
