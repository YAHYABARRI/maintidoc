"""Serveur MCP local fictif de MaintiDoc."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

DEMO_SOURCE = "MaintiDoc local MCP demonstration"
DATA_DIR = Path(os.getenv("MAINTIDOC_MCP_DATA_DIR", Path(__file__).parent / "data"))
TICKETS_PATH = DATA_DIR / "mcp_demo_tickets.json"


class EquipmentEvent(BaseModel):
    timestamp: str
    event: str
    details: str


class EquipmentHistoryResult(BaseModel):
    equipment_id: str
    found: bool
    events: list[EquipmentEvent]
    demo: bool = True
    source: str = DEMO_SOURCE


class TicketSummary(BaseModel):
    ticket_id: str
    equipment_id: str
    title: str
    description: str
    priority: str
    status: str
    idempotency_key: str
    created_at: str
    demo: bool = True
    source: str = DEMO_SOURCE


class OpenTicketsResult(BaseModel):
    equipment_id: str
    found: bool
    tickets: list[TicketSummary]
    demo: bool = True
    source: str = DEMO_SOURCE


class CreateTicketResult(BaseModel):
    created: bool
    duplicate: bool
    ticket: TicketSummary
    idempotency_key: str
    demo: bool = True
    source: str = DEMO_SOURCE


HISTORY = {
    "SAN-LAB-2000": [
        EquipmentEvent(
            timestamp="2026-10-14T09:30:00Z",
            event="maintenance_preventive",
            details="Contrôle visuel des voyants en environnement de laboratoire.",
        ),
        EquipmentEvent(
            timestamp="2026-11-03T14:10:00Z",
            event="observation",
            details="Voyant orange signalé dans le manuel de démonstration.",
        ),
    ]
}


def _read_tickets() -> list[TicketSummary]:
    if not TICKETS_PATH.exists():
        return []
    try:
        return [
            TicketSummary.model_validate(item)
            for item in json.loads(TICKETS_PATH.read_text(encoding="utf-8"))
        ]
    except (OSError, json.JSONDecodeError, ValueError):
        return []


def _write_tickets(tickets: list[TicketSummary]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TICKETS_PATH.write_text(
        json.dumps(
            [ticket.model_dump() for ticket in tickets],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _equipment_id(value: str) -> str:
    value = value.strip()
    if not value:
        raise ToolError("equipment_id ne peut pas être vide.")
    return value


mcp = MCPServer(
    "MaintiDoc local demo",
    instructions="Serveur fictif local; ses résultats ne sont pas des preuves documentaires.",
)


@mcp.tool(title="Consulter l’historique équipement", structured_output=True)
def get_equipment_history(equipment_id: str) -> EquipmentHistoryResult:
    equipment_id = _equipment_id(equipment_id)
    return EquipmentHistoryResult(
        equipment_id=equipment_id,
        found=equipment_id in HISTORY,
        events=HISTORY.get(equipment_id, []),
    )


@mcp.tool(title="Consulter les tickets ouverts", structured_output=True)
def get_open_tickets(equipment_id: str) -> OpenTicketsResult:
    equipment_id = _equipment_id(equipment_id)
    tickets = [
        ticket
        for ticket in _read_tickets()
        if ticket.equipment_id == equipment_id
        and ticket.status in {"open", "in_progress"}
    ]
    return OpenTicketsResult(
        equipment_id=equipment_id,
        found=equipment_id in HISTORY or bool(tickets),
        tickets=tickets,
    )


@mcp.tool(title="Créer un ticket", structured_output=True)
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    priority: Literal["low", "medium", "high", "critical"],
    idempotency_key: Annotated[str, Field(min_length=1)],
) -> CreateTicketResult:
    equipment_id = _equipment_id(equipment_id)
    title = title.strip()
    description = description.strip()
    idempotency_key = idempotency_key.strip()
    if not title or not description or not idempotency_key:
        raise ToolError("title, description et idempotency_key sont obligatoires.")
    tickets = _read_tickets()
    for ticket in tickets:
        if ticket.idempotency_key == idempotency_key:
            return CreateTicketResult(
                created=False,
                duplicate=True,
                ticket=ticket,
                idempotency_key=idempotency_key,
            )
    ticket = TicketSummary(
        ticket_id=f"DEMO-{len(tickets) + 1:04d}",
        equipment_id=equipment_id,
        title=title,
        description=description,
        priority=priority,
        status="open",
        idempotency_key=idempotency_key,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    tickets.append(ticket)
    _write_tickets(tickets)
    return CreateTicketResult(
        created=True,
        duplicate=False,
        ticket=ticket,
        idempotency_key=idempotency_key,
    )


if __name__ == "__main__":
    mcp.run("stdio")
