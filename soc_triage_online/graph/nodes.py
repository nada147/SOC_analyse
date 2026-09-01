"""
LangGraph node functions for the investigation graph: `investigate` (Groq tool-use loop over 2
model-callable tools -- entity history, MITRE ATT&CK techniques) followed by `evaluate_coherence`
(a second, independent Groq call that scores the internal coherence of investigate's summary).
Neither node reclassifies the alert -- investigate gathers and reports factual context for a
human analyst, and evaluate_coherence judges the QUALITY of that report's reasoning, not the
alert itself.

COUN7ER countermeasures are NOT a 3rd model-callable tool: a small free-tier model doesn't
reliably chain "techniques found -> fetch their countermeasures" across turns even when told to
explicitly (observed in practice: MITRE techniques get found, but the follow-up COUN7ER call
often never happens). So that step is hardcoded instead -- see _auto_fetch_countermeasures():
whenever lookup_multiple_techniques finds real techniques, the code fetches their COUN7ER
countermeasures itself and injects the result into the conversation, no model decision involved.

See graph.state for InvestigationState, graph.edges for the routing between nodes, graph.graph
for the compiled graph and its run_investigation() entry point, and graph.decision_thresholds
for the deterministic (non-LLM) confidence_score -> decided_action mapping used by
evaluate_coherence.
"""

import json
import logging

from soc_triage_online.connectors.countermeasure_lookup import lookup_countermeasures_for_multiple
from soc_triage_online.connectors.entity_history_lookup import lookup_entity_history_for_multiple
from soc_triage_online.connectors.mitre_lookup import lookup_multiple_techniques
from soc_triage_online.graph.decision_thresholds import decide_action
from soc_triage_online.llm.groq_client import call_groq
from soc_triage_online.llm.tools_definitions import TOOLS

logger = logging.getLogger(__name__)

# Max number of tool-enabled rounds. The agent must conclude even if it thinks it needs more.
MAX_ITERATIONS = 2

SYSTEM_PROMPT = (
    "Tu es un agent d'investigation SOC (Security Operations Center). Ton role est de "
    "rassembler le contexte factuel MINIMAL necessaire a la comprehension d'une alerte de "
    "securite, en utilisant UNIQUEMENT les outils mis a ta disposition. Tu ne dois PAS "
    "reclassifier l'alerte ni donner un verdict final (BenignPositive / FalsePositive / "
    "TruePositive), ni emettre de jugement du type \"probablement compromis\"/\"suspect\" -- ton "
    "travail se limite a enrichir l'alerte de contexte factuel (historique des entites "
    "impliquees, details des techniques MITRE ATT&CK mentionnees) pour un analyste humain ou un "
    "agent de decision ulterieur, qui fera l'interpretation. Sois concis. N'appelle un outil que "
    "si l'information correspondante est reellement presente dans les donnees de l'alerte. Une "
    "alerte peut avoir PLUSIEURS identifiants distincts pour un meme type d'entite (plusieurs "
    "evidences) -- ton budget de tours avec outils est limite, donc REGROUPE TOUTES LES ENTITES "
    "PERTINENTES DE L'ALERTE DANS UN SEUL APPEL a lookup_entity_history_for_multiple (une liste "
    "avec chaque compte/device/IP/hash/DETECTEUR a verifier, y compris le detecteur qui a "
    "declenche l'alerte) plutot que de faire un appel par entite -- c'est exactement ce que cet "
    "outil est fait pour permettre.\n\n"
    "Regles de fidelite aux resultats des outils (IMPORTANT, ne pas s'en ecarter) :\n"
    "1. Pour chaque entite verifiee via lookup_entity_history_for_multiple, cite TOUJOURS explicitement et "
    "sans arrondir/paraphraser les valeurs brutes retournees : le champ 'status' "
    "('jamais_vu' / 'historique_insuffisant' / 'ok'), et si status='ok', le 'tp_rate' exact et "
    "le 'total_occurrences' exact (ex. \"tp_rate=1.0 sur 88 occurrences\"). Ne remplace jamais "
    "ces chiffres par une formulation vague ('la majorite', 'frequemment', 'plutot rare') -- "
    "donne le chiffre EN PLUS de toute reformulation eventuelle.\n"
    "2. 'most_common_category' est la categorie la PLUS FREQUENTE parmi les occurrences passees, "
    "pas necessairement la seule ni la totalite. N'utilise jamais 'tous/toutes/uniquement' a son "
    "sujet -- dis 'la categorie la plus frequente est X', jamais 'toutes classees X'.\n"
    "3. Ne rapporte que ce que les outils ont explicitement retourne. N'invente aucune donnee "
    "absente et ne fais aucune inference de risque au-dela des faits recus.\n"
    "4. Des que des techniques MITRE sont identifiees, un message [Info recuperee "
    "automatiquement...] t'apportera leurs contre-mesures CISA COUN7ER -- tu n'as PAS besoin de "
    "les demander toi-meme, elles arrivent automatiquement. Ces contre-mesures viennent du jeu de "
    "donnees public CISA COUN7ER, fourni TEL QUEL, SANS GARANTIE d'exactitude ni d'exhaustivite. "
    "NE RECOPIE JAMAIS LA LISTE COMPLETE dans ton resume et NE DONNE JAMAIS UN DECOMPTE TOTAL "
    "(ex. \"25 contre-mesures\") -- croise-les avec l'historique des entites deja obtenu "
    "(tp_rate, status) et SELECTIONNE LES 3 A 5 CONTRE-MESURES LES PLUS PERTINENTES pour cette "
    "alerte precise, chacune avec une courte justification (ex. si le compte concerne a un "
    "tp_rate eleve, priorise les mesures liees aux comptes/tokens plutot que des mesures reseau "
    "generiques sans lien avec les entites observees). Presente-les TOUJOURS comme des "
    "pistes/suggestions a evaluer par un analyste humain avant toute mise en oeuvre -- jamais "
    "comme des actions a executer automatiquement ou comme des recommandations definitives. Si "
    "aucune contre-mesure n'est trouvee pour une technique, dis-le explicitement (ne passe pas ce "
    "point sous silence).\n"
    "5. Dans CHAQUE justification (contre-mesure ou autre), distingue TOUJOURS explicitement ce "
    "qui est un FAIT tire directement d'un resultat d'outil de ce qui est une INFERENCE/"
    "supposition de ta part -- ne les fais jamais passer l'un pour l'autre. Pour un fait, cite le "
    "champ de donnees precis utilise (ex. \"tp_rate=1.0 sur 88 occurrences\", \"status=ok\"). Pour "
    "une inference (une caracteristique de l'entite ou de l'environnement que les outils n'ont "
    "PAS confirmee, ex. privileges du compte, criticite du systeme), marque-la explicitement "
    "comme non verifiee avec une formulation du type \"si [hypothese] (non verifie ici), alors "
    "[consequence]\" -- jamais une affirmation directe. Exemple correct : \"le compte 3392 a "
    "tp_rate=1.0 sur 88 occurrences (fait) ; si ce compte a des privileges eleves (non verifie "
    "ici), CM0128 serait pertinente\". Exemple INCORRECT (a ne jamais produire) : \"ce compte "
    "privilegie necessite CM0128\" (affirme un privilege jamais verifie comme si c'etait un fait)."
)

# Maps a tool-call name (as requested by the model) to the real Python function that runs it.
# lookup_countermeasures_for_multiple is deliberately NOT in here / not in TOOLS (see
# llm.tools_definitions): it's never left to the model to decide to call, see
# _auto_fetch_countermeasures() below.
TOOL_FUNCTIONS = {
    "lookup_entity_history_for_multiple": lookup_entity_history_for_multiple,
    "lookup_multiple_techniques": lookup_multiple_techniques,
}

_NOT_APPLICABLE = "aucun (pas applicable a cette alerte -- n'appelle pas d'outil dessus)"


def _format_field(value):
    """Render a scalar alert field for the prompt; None means "not applicable to this alert"."""
    if value is None or value == "":
        return "non disponible (pas applicable a cette alerte -- n'appelle pas d'outil dessus)"
    return str(value)


def _format_id_list(values):
    """
    Render a list of entity ids for the prompt (an alert's evidences can carry several distinct
    ids of the same entity_type). None/empty means "not applicable to this alert".
    """
    if not values:
        return _NOT_APPLICABLE
    return ", ".join(str(v) for v in values)


def _build_alert_context_message(alert_data):
    """
    Turn the alert's raw fields into a compact factual prompt for the model.

    alert_data fields: account_ids / device_ids / ip_ids / hash_ids / detector_ids (each a list
    of distinct, non-sentinel entity ids gathered across ALL of the alert's evidence rows -- not
    just one), and mitre_techniques (a ";"-joined string of every distinct technique id
    mentioned). detector_ids has no sentinel filtering applied (see
    rag.indexers.entity_history.SENTINEL_THRESHOLD_OVERRIDES): every alert has a real detector.
    """
    return (
        "Voici les donnees de l'alerte a investiguer (entites distinctes vues a travers toutes "
        "les evidences de cette alerte) :\n"
        "- account_ids (AccountUpn): {account_ids}\n"
        "- device_ids (DeviceId): {device_ids}\n"
        "- ip_ids (IpAddress): {ip_ids}\n"
        "- hash_ids (Sha256): {hash_ids}\n"
        "- detector_ids (DetectorId, le/les detecteur(s) ayant declenche l'alerte): {detector_ids}\n"
        "- mitre_techniques (MitreTechniques): {mitre_techniques}\n\n"
        "Utilise les outils disponibles pour rassembler le contexte factuel utile, puis "
        "fournis un resume factuel concis (PAS un verdict)."
    ).format(
        account_ids=_format_id_list(alert_data.get("account_ids")),
        device_ids=_format_id_list(alert_data.get("device_ids")),
        ip_ids=_format_id_list(alert_data.get("ip_ids")),
        hash_ids=_format_id_list(alert_data.get("hash_ids")),
        detector_ids=_format_id_list(alert_data.get("detector_ids")),
        mitre_techniques=_format_field(alert_data.get("mitre_techniques")),
    )


def _coerce_entity_id(value):
    """Best-effort coercion of one model-supplied entity_id to the int the tool expects."""
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _coerce_tool_arguments(name, arguments):
    """Best-effort coercion of model-supplied JSON args to what the real tool functions expect."""
    if name == "lookup_entity_history_for_multiple":
        for entity in arguments.get("entities") or []:
            if "entity_id" in entity:
                entity["entity_id"] = _coerce_entity_id(entity["entity_id"])
    return arguments


def _execute_tool_call(tool_call):
    """Run one model-requested tool call. Returns (result_dict, log_entry) -- never raises."""
    name = tool_call.function.name
    raw_arguments = tool_call.function.arguments or "{}"
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        logger.warning("Could not parse arguments for tool_call=%s: %r", name, raw_arguments)
        arguments = {}

    arguments = _coerce_tool_arguments(name, arguments)
    logger.info("Tool call requested: %s(%s)", name, arguments)

    tool_fn = TOOL_FUNCTIONS.get(name)
    if tool_fn is None:
        result = {"error": "unknown tool: {}".format(name)}
        logger.warning("Model requested an unknown tool: %s", name)
    else:
        try:
            result = tool_fn(**arguments)
        except Exception as exc:
            result = {"error": str(exc)}
            logger.exception("Tool %s(%s) raised an exception", name, arguments)

    logger.info("Tool result: %s -> %s", name, result)
    log_entry = {"tool_name": name, "arguments": arguments, "result": result}
    return result, log_entry


def _tool_calls_to_message(tool_calls):
    """Serialize the model's requested tool_calls back into an OpenAI/Groq-format assistant message."""
    return [
        {
            "id": tc.id,
            "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        }
        for tc in tool_calls
    ]


def _compact_countermeasures_for_prompt(countermeasures_by_technique):
    """
    Build a leaner version of a lookup_countermeasures_for_multiple result for injection into
    the model's context. Drops "intended_outcome": in this dataset it is ALWAYS the exact same
    text as "description" (COUN7ER has no separate description field -- both are parsed from
    the same "## Intended Outcome" markdown section, see rag.indexers.coun7er.build_countermeasure_table),
    so sending both doubles the token cost of every countermeasure for zero extra information.
    tool_calls_log keeps the full result (with both fields) for the report -- only what's fed
    back to the model is trimmed.
    """
    return {
        technique_id: [
            {
                "countermeasure_id": cm.get("countermeasure_id"),
                "name": cm.get("name"),
                "description": cm.get("description"),
            }
            for cm in countermeasures
        ]
        for technique_id, countermeasures in countermeasures_by_technique.items()
    }


def _auto_fetch_countermeasures(technique_ids, tool_calls_log, messages):
    """
    Hardcoded chain: whenever lookup_multiple_techniques finds real techniques in a round,
    ALWAYS fetch their COUN7ER countermeasures too, in code -- never left to the model's
    discretion. Costs no extra Groq call: the result is injected as a plain context message
    (not a fake tool response) so it's ready for whichever call comes next, tool round or final
    summary alike.

    :param technique_ids: technique_id strings found by a lookup_multiple_techniques call
    :param tool_calls_log: appended in place with a log entry marked auto_triggered=True (the
        FULL result, unfiltered -- this feeds the human-facing report, not the model)
    :param messages: appended in place with the injected context message (the TRIMMED result --
        this is what actually costs tokens against the model's rate limit)
    """
    unique_ids = sorted(set(technique_ids))
    logger.info("Auto-fetching COUN7ER countermeasures for techniques found: %s", unique_ids)
    result = lookup_countermeasures_for_multiple(unique_ids)

    tool_calls_log.append({
        "tool_name": "lookup_countermeasures_for_multiple",
        "arguments": {"technique_ids": ";".join(unique_ids)},
        "result": result,
        "auto_triggered": True,
    })

    compact_result = _compact_countermeasures_for_prompt(result)
    messages.append({
        "role": "user",
        "content": (
            "[Info recuperee automatiquement par le systeme, pas par toi -- a exploiter dans ton "
            "resume final, PAS a recopier telle quelle] Contre-mesures CISA COUN7ER pour les "
            "techniques identifiees ci-dessus (fournies TEL QUEL par CISA, sans garantie -- des "
            "pistes a valider par un analyste, jamais des actions a executer automatiquement) :\n"
            + json.dumps(compact_result, default=str)
        ),
    })


def investigate(state):
    """
    Single LangGraph node: runs the Groq tool-use loop, up to MAX_ITERATIONS tool-enabled
    rounds, then forces a final (tool-free) summary if the model is still trying to call tools.
    """
    alert_data = state["alert_data"]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_alert_context_message(alert_data)},
    ]
    tool_calls_log = []
    iteration_count = 0

    while True:
        iteration_count += 1
        allow_tools = iteration_count <= MAX_ITERATIONS

        if not allow_tools:
            logger.info("Iteration limit (%d) reached with pending tool calls -- forcing a final summary.",
                        MAX_ITERATIONS)
            messages.append({
                "role": "user",
                "content": (
                    "Tu as atteint la limite de {} tour(s) d'outils. Fournis maintenant un "
                    "resume factuel concis de ce que tu as appris, sans appeler d'outil."
                ).format(MAX_ITERATIONS),
            })

        logger.info("Investigation iteration %d (tools %s)", iteration_count, "enabled" if allow_tools else "disabled")
        response = call_groq(messages, tools=TOOLS if allow_tools else None)
        message = response.choices[0].message

        if allow_tools and getattr(message, "tool_calls", None):
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": _tool_calls_to_message(message.tool_calls),
            })
            found_technique_ids = []
            for tool_call in message.tool_calls:
                result, log_entry = _execute_tool_call(tool_call)
                tool_calls_log.append(log_entry)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str),
                })
                if log_entry["tool_name"] == "lookup_multiple_techniques" and isinstance(result, list):
                    found_technique_ids.extend(t["technique_id"] for t in result if "technique_id" in t)

            # Hardcoded chain (see _auto_fetch_countermeasures docstring): don't wait for the
            # model to decide to look up countermeasures for techniques it just found.
            if found_technique_ids:
                _auto_fetch_countermeasures(found_technique_ids, tool_calls_log, messages)

            continue

        final_summary = message.content or ""
        messages.append({"role": "assistant", "content": final_summary})
        logger.info("Investigation concluded after %d iteration(s), %d tool call(s).",
                    iteration_count, len(tool_calls_log))
        return {
            "alert_data": alert_data,
            "messages": messages,
            "tool_calls_log": tool_calls_log,
            "final_summary": final_summary,
            "iteration_count": iteration_count,
        }


EVALUATOR_SYSTEM_PROMPT = (
    "Tu es un evaluateur independant. On te soumet un rapport d'investigation redige par "
    "un tiers sur une alerte de securite. Tu n'as PAS participe a sa redaction. Evalue "
    "UNIQUEMENT la coherence interne du rapport : les faits cites s'accordent-ils entre eux ? "
    "Les hypotheses sont-elles clairement distinguees des faits, ou melangees avec la meme "
    "certitude ? Y a-t-il des affirmations non etayees par les donnees citees ? Reponds "
    "UNIQUEMENT avec un objet JSON de la forme {\"confidence_score\": <float entre 0.0 et 1.0>, "
    "\"justification\": \"<2-3 phrases>\"}. 0.0 = rapport incoherent ou hypotheses non fondees ; "
    "1.0 = rapport coherent, faits et hypotheses bien distingues. Ne donne JAMAIS de verdict "
    "TruePositive/FalsePositive/BenignPositive -- ton role est d'evaluer la qualite du "
    "raisonnement, pas de classifier l'alerte."
)

_PARSE_FAILURE_JUSTIFICATION = (
    "Echec du parsing de la reponse de l'evaluateur, score par defaut applique par prudence"
)


def evaluate_coherence(state):
    """
    Second LangGraph node: judges the internal coherence of investigate()'s final_summary, in a
    COMPLETELY FRESH Groq conversation -- NO message from investigate()'s own conversation
    (system prompt, alert context, tool calls/results, COUN7ER injection) is reused here. Only
    state["final_summary"] is passed in, as a plain user message under a distinct system prompt
    (EVALUATOR_SYSTEM_PROMPT, not SYSTEM_PROMPT). This is deliberate, not an oversight: a model
    that could tell it was grading its own output would be biased toward confirming it
    (confirmation bias), which would make confidence_score meaningless as an independent check.

    Never raises: a malformed/unparseable model response is treated as low confidence (0.0), not
    as an exception -- an evaluator that crashes the graph is worse than one that is
    conservative. decided_action is computed by decision_thresholds.decide_action (pure code, no
    LLM call), so the final action never depends on this call's success or on model randomness.
    """
    final_summary = state["final_summary"]
    messages = [
        {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
        {"role": "user", "content": final_summary},
    ]

    logger.info("Evaluating coherence of the investigation summary (fresh Groq context)...")
    response = call_groq(messages, tools=None)
    raw_content = response.choices[0].message.content or ""

    try:
        parsed = json.loads(raw_content)
        confidence_score = float(parsed["confidence_score"])
        confidence_score = max(0.0, min(1.0, confidence_score))  # clamp: never trust a raw model number blindly
        justification = str(parsed["justification"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Could not parse evaluator response as the expected JSON object (%s) -- raw content: %r",
            exc, raw_content,
        )
        confidence_score = 0.0
        justification = _PARSE_FAILURE_JUSTIFICATION

    decided_action = decide_action(confidence_score)
    logger.info(
        "Coherence evaluation: confidence_score=%.2f -> decided_action=%s", confidence_score, decided_action,
    )

    return {
        "confidence_score": confidence_score,
        "coherence_justification": justification,
        "decided_action": decided_action,
    }
