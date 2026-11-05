from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, Required, TypedDict

from langgraph.channels import UntrackedValue


class ChunkDict(TypedDict):
    source: str
    content: str
    relevance_score: float
    metadata: dict[str, Any]


class GraphState(TypedDict):
    session_id: Required[str]
    user_message: Required[str]
    messages: Required[list[dict[str, str]]]
    final_answer: NotRequired[str]
    user_id: NotRequired[str]
    operator_role: NotRequired[str]
    public_session_id: NotRequired[str]
    public_actor_id: NotRequired[str]
    execution_id: NotRequired[str]
    retrieved_chunks: NotRequired[list[ChunkDict]]
    reasoning: Annotated[NotRequired[str], UntrackedValue(str)]
    selected_action: NotRequired[str | None]
    selected_actions: NotRequired[list[dict[str, Any]] | None]
    action_payload: NotRequired[dict[str, Any] | None]
    risk_level: NotRequired[Literal["SAFE", "CRITICAL"] | None]
    evidence: NotRequired[str | None]
    approval_id: NotRequired[str | None]
    approval_status: NotRequired[Literal["approved", "rejected", "timeout", "failed"] | None]
    action_result: NotRequired[dict[str, Any] | None]
    action_explanation: NotRequired[str]
    error: NotRequired[str | None]
    insufficient_knowledge: NotRequired[bool]


def conversation_context(
    messages: list[dict[str, str]], current_message: str, limit: int = 6
) -> str:
    """Format prior turns for prompts without repeating the current request."""
    history = messages
    if (
        history
        and history[-1].get("role") == "user"
        and history[-1].get("content") == current_message
    ):
        history = history[:-1]
    return "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}" for item in history[-limit:]
    )
