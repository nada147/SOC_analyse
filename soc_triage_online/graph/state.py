"""Shared LangGraph state schema (TypedDict) passed between the investigation graph's nodes."""

try:
    from typing import TypedDict
except ImportError:  # pragma: no cover - Python 3.8 already has TypedDict in typing
    from typing_extensions import TypedDict


class InvestigationState(TypedDict):
    """
    :param alert_data: the alert being investigated -- account_ids/device_ids/ip_ids/hash_ids/
        detector_ids (lists of distinct entity ids gathered across all of the alert's evidence
        rows) and mitre_techniques (a ";"-joined string of technique ids)
    :param messages: full OpenAI/Groq-format conversation history for this investigation
    :param tool_calls_log: trace of every tool call made (name, arguments, result), in order
    :param final_summary: the agent's concluding factual summary (never a verdict)
    :param iteration_count: how many Groq calls the investigation took (tool-enabled + forced)
    :param confidence_score: [0.0, 1.0] internal-coherence score produced by
        graph.nodes.evaluate_coherence, judged in a Groq context entirely separate from
        investigate's own conversation (see that node's docstring for why)
    :param coherence_justification: 2-3 sentences explaining confidence_score, produced by the
        same evaluator call
    :param decided_action: "valider" | "complement" | "escalader" -- a deterministic mapping of
        confidence_score via graph.decision_thresholds.decide_action, no LLM involved
    """
    alert_data: dict
    messages: list
    tool_calls_log: list
    final_summary: str
    iteration_count: int
    confidence_score: float
    coherence_justification: str
    decided_action: str
