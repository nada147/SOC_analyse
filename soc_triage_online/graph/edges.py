"""Conditional/static routing between LangGraph nodes for the investigation graph."""

from langgraph.graph import END


def add_edges(graph):
    """
    Wire up edges between the graph's nodes.

    investigate -> evaluate_coherence -> END, both unconditional. evaluate_coherence's
    decided_action ("valider"/"complement"/"escalader", see graph.decision_thresholds) is only
    an informational field on the final state at this stage -- there is no conditional routing
    to separate valider/complement/escalader nodes yet, because those nodes don't exist. This
    function becomes meaningful once they do and routing between them needs a real condition.
    """
    graph.add_edge("investigate", "evaluate_coherence")
    graph.add_edge("evaluate_coherence", END)
