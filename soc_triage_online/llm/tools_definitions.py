"""
OpenAI/Groq-compatible tool (function-calling) definitions exposed to the investigation agent's
LLM: entity history and MITRE ATT&CK techniques. Mirrors the real signatures of
soc_triage_online.connectors.entity_history_lookup and soc_triage_online.connectors.mitre_lookup
-- keep both in sync if those signatures change.

COUN7ER countermeasures are intentionally NOT exposed as a 3rd tool here -- see the note above
TOOLS below for why (hardcoded chain in graph.nodes instead of a model-callable tool).
"""

LOOKUP_ENTITY_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_entity_history_for_multiple",
        "description": (
            "Utilise cet outil pour connaitre l'historique de verdicts passes de PLUSIEURS "
            "entites (comptes, devices, IP, hash, detecteurs) DEJA IDENTIFIEES dans l'alerte en cours "
            "d'investigation, EN UN SEUL APPEL (ne jamais inventer un entity_id qui n'est pas "
            "dans les donnees de l'alerte). METS TOUTES LES ENTITES PERTINENTES DE L'ALERTE DANS "
            "CE SEUL APPEL (ex. les 3 comptes + les 2 IP en une seule liste) plutot que d'appeler "
            "cet outil plusieurs fois -- ton budget d'appels d'outils est limite, un appel groupe "
            "permet de couvrir bien plus d'entites qu'un appel par entite. Pour chaque entite, "
            "retourne le nombre d'occurrences passees reparties par verdict (BenignPositive/"
            "FalsePositive/TruePositive), un taux de vrai positif (tp_rate) et la categorie "
            "d'alerte la plus frequente associee. Chaque resultat porte un champ 'status': "
            "'jamais_vu' (entite jamais vue -- une information en soi, pas une erreur), "
            "'historique_insuffisant' (trop peu d'occurrences pour que tp_rate soit fiable), ou "
            "'ok' (historique exploitable)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "description": (
                        "La liste de TOUTES les entites de l'alerte a verifier en une fois."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "entity_type": {
                                "type": "string",
                                "enum": ["account", "device", "ip", "hash", "detector"],
                                "description": "Le type de cette entite.",
                            },
                            "entity_id": {
                                "type": "integer",
                                "description": (
                                    "L'identifiant anonymise (entier) de l'entite, tel qu'il "
                                    "apparait dans les donnees de l'alerte (AccountUpn, DeviceId, "
                                    "IpAddress, Sha256 ou DetectorId selon entity_type)."
                                ),
                            },
                        },
                        "required": ["entity_type", "entity_id"],
                    },
                },
                "min_occurrences": {
                    "type": "integer",
                    "description": (
                        "Nombre minimal d'occurrences passees requis pour considerer tp_rate "
                        "comme fiable, applique a toutes les entites de la liste. Omets ce "
                        "parametre pour utiliser la valeur par defaut recommandee (3)."
                    ),
                },
            },
            "required": ["entities"],
        },
    },
}

LOOKUP_MULTIPLE_TECHNIQUES_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_multiple_techniques",
        "description": (
            "Utilise cet outil pour obtenir les details (nom, description, tactiques MITRE "
            "ATT&CK, sous-technique ou non) d'une ou plusieurs techniques MITRE mentionnees dans "
            "le champ MitreTechniques de l'alerte (ex. 'T1078;T1110'). Sert a comprendre la "
            "nature technique de l'activite potentiellement malveillante. Les identifiants de "
            "technique inconnus ou mal formes sont simplement ignores dans le resultat, sans "
            "erreur -- n'appelle cet outil que si l'alerte mentionne au moins une technique."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "technique_ids": {
                    "type": "string",
                    "description": (
                        "Un ou plusieurs identifiants de technique MITRE ATT&CK tels que fournis "
                        "dans l'alerte, separes par des points-virgules si plusieurs "
                        "(ex. 'T1078;T1110')."
                    ),
                },
            },
            "required": ["technique_ids"],
        },
    },
}

# NOTE: there is deliberately NO tool schema here for lookup_countermeasures_for_multiple.
# It used to be a 3rd model-callable tool, but a small free-tier model doesn't reliably chain
# "techniques found -> fetch their countermeasures" across turns even when explicitly told to in
# the system prompt (observed in practice: the model finds MITRE techniques and then simply
# never calls the countermeasures tool). That step is now hardcoded in
# graph.nodes._auto_fetch_countermeasures() instead: whenever lookup_multiple_techniques finds
# real techniques, the code fetches their COUN7ER countermeasures itself, no model decision
# involved. See soc_triage_online.connectors.countermeasure_lookup for the underlying function.

# Full tool list passed as-is to `client.chat.completions.create(..., tools=TOOLS)`.
TOOLS = [LOOKUP_ENTITY_HISTORY_TOOL, LOOKUP_MULTIPLE_TECHNIQUES_TOOL]
