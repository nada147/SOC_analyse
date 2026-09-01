"""
Assembles state.InvestigationState, nodes.investigate/evaluate_coherence and edges.add_edges
into the compiled LangGraph investigation graph, and exposes run_investigation() as the
package's public entry point for running one alert through it.
"""

from langgraph.graph import StateGraph

from soc_triage_online.graph.edges import add_edges
from soc_triage_online.graph.nodes import evaluate_coherence, investigate
from soc_triage_online.graph.state import InvestigationState


def build_graph():
    """Compile the LangGraph investigation graph: investigate -> evaluate_coherence -> END."""
    graph = StateGraph(InvestigationState)
    graph.add_node("investigate", investigate)
    graph.add_node("evaluate_coherence", evaluate_coherence)
    graph.set_entry_point("investigate")
    add_edges(graph)
    return graph.compile()


# Built once, on first use, and reused for the process lifetime.
_compiled_graph = None


def get_graph():
    """Return the compiled graph, building it once and reusing it afterwards."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_investigation(alert_data):
    """
    Run one alert through the investigation graph.

    :param alert_data: dict with account_ids/device_ids/ip_ids/hash_ids/detector_ids (lists of
        distinct entity ids) and mitre_techniques (a ";"-joined string of technique ids)
    :return: the final InvestigationState dict (alert_data, messages, tool_calls_log,
        final_summary, iteration_count, confidence_score, coherence_justification,
        decided_action)
    """
    initial_state = {
        "alert_data": alert_data,
        "messages": [],
        "tool_calls_log": [],
        "final_summary": "",
        "iteration_count": 0,
        "confidence_score": 0.0,
        "coherence_justification": "",
        "decided_action": "",
    }
    return get_graph().invoke(initial_state)
