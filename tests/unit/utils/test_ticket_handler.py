"""
Unit tests for the new ticket triage handlers.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.tools.ticket import (
    execute_auto_respond,
    execute_close,
    execute_create_ticket,
    execute_escalate,
    execute_get_ticket_status,
    execute_request_info,
    get_synthetic_quarantined_ips,
    get_synthetic_unlocked_accounts,
    quarantine_ip_handler,
    unlock_account_handler,
)
from src.utils.exceptions import ActionExecutionError

_SAMPLE_TICKETS = [
    {
        "id": "TK-001",
        "title": "Critical RCE",
        "status": "open",
        "priority": "critical",
        "category": "pentest",
        "description": "RCE on upload page.",
    },
    {
        "id": "TK-002",
        "title": "SOC 2 Audit",
        "status": "open",
        "priority": "medium",
        "category": "compliance",
        "description": "SOC 2 readiness.",
    },
]


@pytest.fixture(autouse=True)
def patch_workspace(tmp_path: Path):
    """Redirect WORKSPACE_ROOT and _TICKETS_FILE to temp path."""
    fake_workspace = tmp_path
    tickets_file = fake_workspace / "tickets.json"
    tickets_file.write_text(json.dumps(_SAMPLE_TICKETS))
    with (
        patch("src.tools.ticket.WORKSPACE_ROOT", fake_workspace),
        patch("src.tools.ticket._TICKETS_FILE", tickets_file),
        patch("src.tools.ticket._SEED_FILE", tickets_file),
    ):
        yield fake_workspace


class TestTicketHandlers:
    def test_postgres_ticket_creation_uses_transactional_advisory_lock(self) -> None:
        from unittest.mock import MagicMock, patch

        pool = MagicMock()
        connection = pool.connection.return_value.__enter__.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = (13,)

        with patch("src.tools.ticket.get_pg_pool", return_value=pool):
            result = execute_create_ticket("Alice", "IT", "medium", "Laptop issue")

        assert result["ticket_id"] == "TK-014"
        connection.transaction.assert_called_once()
        statements = [call.args[0] for call in cursor.execute.call_args_list]
        assert any("pg_advisory_xact_lock" in statement for statement in statements)
        assert any("INSERT INTO tickets" in statement for statement in statements)
        max_query = next(call for call in cursor.execute.call_args_list if "SELECT MAX" in call.args[0])
        assert max_query.args[1][0] == "TK-%"

    def test_postgres_ticket_mutation_locks_row_inside_transaction(self) -> None:
        from unittest.mock import MagicMock, patch

        pool = MagicMock()
        connection = pool.connection.return_value.__enter__.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [("TK-001",), ("TK-001", "Title", "open", "low", {})]

        with patch("src.tools.ticket.get_pg_pool", return_value=pool):
            result = execute_close("TK-001", "Resolved", "Verified")

        assert result["status_updated_to"] == "closed"
        connection.transaction.assert_called_once()
        assert any("FOR UPDATE" in call.args[0] for call in cursor.execute.call_args_list)

    def test_configured_database_write_error_does_not_fall_back_to_local_file(
        self, patch_workspace: Path
    ) -> None:
        from unittest.mock import MagicMock, patch

        pool = MagicMock()
        cursor = pool.connection.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.execute.side_effect = RuntimeError("database unavailable")
        before = (patch_workspace / "tickets.json").read_text()

        with (
            patch("src.tools.ticket.get_pg_pool", return_value=pool),
            pytest.raises(ActionExecutionError, match="Ticket creation failed"),
        ):
            execute_create_ticket("Alice", "IT", "medium", "Laptop issue")

        assert (patch_workspace / "tickets.json").read_text() == before

    def test_auto_respond_updates_ticket(self, patch_workspace: Path) -> None:
        res = execute_auto_respond("TK-001", "This is an auto response.", "FAQ Section 2")
        assert res["status_updated_to"] == "resolved"
        assert res["ticket_id"] == "TK-001"

        # Check saved data
        saved = json.loads((patch_workspace / "tickets.json").read_text())
        assert saved[0]["status"] == "resolved"
        assert saved[0]["resolution_response"] == "This is an auto response."
        assert saved[0]["evidence_cited"] == "FAQ Section 2"

    def test_auto_respond_general_no_ticket(self) -> None:
        res = execute_auto_respond(None, "General info answer", "FAQ Section 1")
        assert res["response"] == "General info answer"
        assert "ticket_id" not in res

    def test_get_ticket_status_reads_ticket_without_mutation(self, patch_workspace: Path) -> None:
        res = execute_get_ticket_status("TK-001")

        assert res["success"] is True
        assert res["action"] == "get_ticket_status"
        assert res["ticket_id"] == "TK-001"
        assert res["status"] == "open"
        assert res["subject"] == "Critical RCE"

        saved = json.loads((patch_workspace / "tickets.json").read_text())
        assert saved == _SAMPLE_TICKETS

    def test_ticket_lookup_prefers_canonical_seed_over_stale_workspace(
        self, patch_workspace: Path
    ) -> None:
        canonical_file = patch_workspace / "canonical_tickets.json"
        canonical_file.write_text(
            json.dumps(
                [
                    {
                        "ticket_id": "TCK-24001",
                        "subject": "Canonical ticket",
                        "status": "resolved",
                        "priority": "P3",
                    }
                ]
            ),
            encoding="utf-8",
        )

        with patch("src.tools.ticket._SEED_FILE", canonical_file):
            result = execute_get_ticket_status("TCK-24001")

        assert result["subject"] == "Canonical ticket"
        assert result["status"] == "resolved"

    def test_escalate_updates_ticket(self, patch_workspace: Path) -> None:
        res = execute_escalate("TK-002", "Requires Tier 2 review", "SLA policy rule SLA-002")
        assert res["status_updated_to"] == "escalated"
        assert res["priority"] == "high"

        # Check saved data
        saved = json.loads((patch_workspace / "tickets.json").read_text())
        assert saved[1]["status"] == "escalated"
        assert saved[1]["priority"] == "high"
        assert saved[1]["escalation_reason"] == "Requires Tier 2 review"
        assert saved[1]["evidence_cited"] == "SLA policy rule SLA-002"

    def test_request_info_updates_ticket(self, patch_workspace: Path) -> None:
        res = execute_request_info("TK-002", "Please send VPN credentials", "RoE scoping section")
        assert res["status_updated_to"] == "pending"

        # Check saved data
        saved = json.loads((patch_workspace / "tickets.json").read_text())
        assert saved[1]["status"] == "pending"
        assert saved[1]["info_requested"] == "Please send VPN credentials"
        assert saved[1]["evidence_cited"] == "RoE scoping section"

    def test_close_updates_ticket(self, patch_workspace: Path) -> None:
        res = execute_close("TK-001", "Client confirmed mitigation", "Retesting policy section")
        assert res["status_updated_to"] == "closed"

        # Check saved data
        saved = json.loads((patch_workspace / "tickets.json").read_text())
        assert saved[0]["status"] == "closed"
        assert saved[0]["closure_reason"] == "Client confirmed mitigation"
        assert saved[0]["evidence_cited"] == "Retesting policy section"

    def test_invalid_ticket_raises_error(self) -> None:
        with pytest.raises(ActionExecutionError):
            execute_escalate("TK-999", "reason", "evidence")

    def test_postgres_fallback_when_unconfigured(self) -> None:
        from src.tools.ticket import get_pg_pool

        with (
            patch.dict("os.environ", {}, clear=True),
            patch("src.tools.ticket._pg_pool", None),
        ):
            pool = get_pg_pool()
            assert pool is None

    def test_quarantine_ip_returns_explicit_synthetic_receipt(self) -> None:
        res = quarantine_ip_handler(
            "203.0.113.10",
            reason="Suspicious traffic",
            evidence="Firewall alert FW-42",
        )

        assert res["mode"] == "synthetic"
        assert res["synthetic"] is True
        assert res["dataset_generation"] == "northstar-v1"
        assert res["status"] == "blocked_in_demo_data"
        assert "synthetic_receipt" in res
        assert "NO_EXTERNAL_FIREWALL_CALLED" in res["verification_status"]
        assert "No external firewall was called" in res["message"]
        assert "simulated" not in str(res).lower()

    def test_unlock_account_returns_explicit_synthetic_receipt(self) -> None:
        res = unlock_account_handler(
            "user@example.com",
            reason="Verified user",
            evidence="Helpdesk case HD-7",
        )

        assert res["mode"] == "synthetic"
        assert res["synthetic"] is True
        assert res["dataset_generation"] == "northstar-v1"
        assert res["status"] == "unlocked_in_demo_data"
        assert res["lockout_cleared"] is False
        assert "synthetic_receipt" in res
        assert "NO_EXTERNAL_IDP_CALLED" in res["verification_status"]
        assert "No external identity provider was called" in res["message"]
        assert "simulated" not in str(res).lower()

    def test_synthetic_security_state_persistence(self) -> None:
        ip = "198.51.100.99"
        email = "test.operator@northstar.example"

        quarantine_ip_handler(ip, reason="Test block")
        unlock_account_handler(email, reason="Test unlock")

        quarantined = get_synthetic_quarantined_ips()
        assert ip in quarantined

        unlocked = get_synthetic_unlocked_accounts()
        assert email in unlocked
