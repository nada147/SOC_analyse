"""
Deterministic confidence_score -> action mapping for the investigation graph. Pure code, no LLM
call here: the final decided_action must never depend on network availability or a model's
non-deterministic behavior -- only on the confidence_score already produced (and logged) by
graph.nodes.evaluate_coherence.
"""

COHERENCE_THRESHOLD_VALIDATE = 0.75
COHERENCE_THRESHOLD_COMPLEMENT = 0.4


def decide_action(confidence_score: float) -> str:
    """
    Map a coherence confidence_score (see graph.nodes.evaluate_coherence) to a deterministic
    action. Both band boundaries are inclusive on their lower edge (>=), so a score landing
    exactly on a threshold falls into the higher-confidence band, never the lower one:

      - confidence_score >= COHERENCE_THRESHOLD_VALIDATE (0.75)  -> "valider"
        The report's internal coherence is high enough to hand to an analyst as-is.
      - COHERENCE_THRESHOLD_COMPLEMENT (0.4) <= confidence_score < COHERENCE_THRESHOLD_VALIDATE
        -> "complement"
        Coherent enough to be useful, but thin/uncertain enough to flag for additional context
        before an analyst relies on it.
      - confidence_score < COHERENCE_THRESHOLD_COMPLEMENT (0.4)  -> "escalader"
        Coherence too low to trust as-is -- escalate for human review of the INVESTIGATION
        itself (not a claim that the underlying alert is more or less severe).

    :param confidence_score: float in [0.0, 1.0], as produced by evaluate_coherence
    :return: "valider" | "complement" | "escalader"
    """
    if confidence_score >= COHERENCE_THRESHOLD_VALIDATE:
        return "valider"
    if confidence_score >= COHERENCE_THRESHOLD_COMPLEMENT:
        return "complement"
    return "escalader"
