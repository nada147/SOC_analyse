"""
Renders a pipeline_result dict (see run_full_pipeline.py / api.main -- both build the exact same
shape) into a PDF investigation report.

Design principle (this module was rewritten around it -- see project history for why): tabular
data (entities, MITRE techniques, raw countermeasures) is built from tool_calls_log via
reports.data_extraction, NEVER from the LLM's markdown prose -- fpdf2 never interprets `**`/`|`/
`#`, so feeding it raw LLM markdown used to print that syntax literally. The LLM's own text
(final_summary, coherence_justification) is used only where it's genuinely free-form reasoning
(the agent's narrative + countermeasure selection/justification, the coherence justification),
and even there it's run through reports.data_extraction.clean_llm_prose/parse_bold_segments
first so table/heading syntax is dropped and **bold** becomes real PDF bold instead of asterisks.

Uses fpdf2 (2.8.8 here, table() available since 2.7.4 -- confirmed before writing this; no need
for reportlab).
"""

import datetime
import logging
import os

from fpdf import FPDF
from fpdf.fonts import FontFace

from soc_triage_online.config.settings import REPORTS_OUTPUT_DIR
from soc_triage_online.graph.decision_thresholds import (
    COHERENCE_THRESHOLD_COMPLEMENT,
    COHERENCE_THRESHOLD_VALIDATE,
)
from soc_triage_online.reports.data_extraction import (
    clean_llm_prose,
    extract_countermeasures_table,
    extract_entity_table,
    extract_mitre_table,
    parse_bold_segments,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# Brand palette -- NOT Devoteam's official brand colors (not confirmed at the time this was
# written): a neutral professional default (dark blue-grey), deliberately isolated here as named
# constants so it's a one-place edit once the real chart is confirmed. Semantic colors
# (grade/coherence/synthesis) are separate from the brand palette on purpose -- they encode
# meaning (good/warning/critical), not identity, and shouldn't change with a rebrand.
# ---------------------------------------------------------------------------------------------
BRAND_PRIMARY = (26, 43, 66)        # headings, header rule, table header fill
BRAND_MUTED = (110, 120, 135)       # secondary text, footer
BRAND_PANEL_BG = (240, 242, 245)    # identification banner background

GRADE_COLORS = {
    "BenignPositive": (46, 125, 50),
    "FalsePositive": (230, 145, 30),
    "TruePositive": (198, 40, 40),
}
GRADE_COLOR_DEFAULT = BRAND_MUTED

COHERENT_COLOR = (46, 125, 50)
TENSION_COLOR = (198, 40, 40)
NEUTRAL_COLOR = BRAND_MUTED

LOGO_PATH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "logo.png"))

# fpdf2's core "Helvetica" font only supports latin-1 -- which excludes the "oe"/"OE" ligature
# (U+0153/U+0152, Latin Extended-A, needed for French words like "oeuvre") along with a long tail
# of other characters LLM output can contain. Rather than transliterating/dropping those
# characters (the previous approach here), a full Unicode TTF font is embedded instead, per
# fpdf2's own recommendation for exactly this situation: DejaVu Sans, already available on this
# machine as a matplotlib-bundled font (see SOC/'s own dependency on matplotlib) and copied into
# assets/fonts/ so this package doesn't reach into another environment's site-packages at
# runtime. DejaVu Sans covers Latin Extended-A/B, general punctuation (curly quotes, en/em dashes,
# ellipsis, bullets), arrows, Greek and Cyrillic -- effectively everything this report's text
# (French prose, LLM output) needs.
FONT_FAMILY = "DejaVu"
_FONT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts"))
_FONT_FILES = {
    "": os.path.join(_FONT_DIR, "DejaVuSans.ttf"),
    "B": os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf"),
    "I": os.path.join(_FONT_DIR, "DejaVuSans-Oblique.ttf"),
}


def _register_fonts(pdf):
    for style, path in _FONT_FILES.items():
        pdf.add_font(FONT_FAMILY, style, path)


def _safe_text(text):
    """
    Light cosmetic cleanup only -- DejaVu Sans (a real Unicode font, see above) renders French
    accents/the oe ligature and LLM typographic punctuation natively, so this no longer
    transliterates or drops characters. Only a true no-op (zero-width space) and a purely
    cosmetic normalization (narrow/thin/figure spaces to a regular space) remain.
    """
    text = str(text)
    text = text.replace(chr(0x200B), "")  # zero-width space: invisible either way, dropped
    for codepoint in (0x2009, 0x2002, 0x2007, 0x202F):  # narrow/thin/figure spaces
        text = text.replace(chr(codepoint), " ")
    return text


class _ReportPDF(FPDF):
    """FPDF subclass carrying only cross-cutting layout: the repeated page footer (page number +
    COUN7ER disclaimer, per-page as specified) and small section-title/prose helpers reused
    throughout generate_pdf_report()."""

    def footer(self):
        self.set_y(-15)
        self.set_draw_color(*BRAND_MUTED)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(1)
        self.set_font(FONT_FAMILY, "I", 7)
        self.set_text_color(*BRAND_MUTED)
        self.cell(0, 4, _safe_text(
            "Contre-mesures CISA COUN7ER fournies telles quelles, sans garantie d'exactitude ni d'exhaustivité."
        ), align="L")
        self.cell(0, 4, _safe_text("Page {}/{{nb}}".format(self.page_no())), align="R")
        self.set_text_color(0, 0, 0)

    def section_title(self, title):
        self.set_font(FONT_FAMILY, "B", 12)
        self.set_text_color(*BRAND_PRIMARY)
        self.cell(0, 8, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*BRAND_PRIMARY)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def body_text(self, text):
        self.set_font(FONT_FAMILY, "", 9)
        self.multi_cell(0, 5, _safe_text(text))
        self.ln(1)

    def prose_with_bold(self, text):
        """Render LLM prose with **bold** spans as real bold runs, line by line (a plain
        multi_cell can't mix fonts mid-paragraph, so each line is written with a sequence of
        write() calls instead)."""
        self.set_font(FONT_FAMILY, "", 9)
        for line in text.splitlines():
            if not line.strip():
                self.ln(4)
                continue
            for segment, is_bold in parse_bold_segments(line):
                self.set_font(FONT_FAMILY, "B" if is_bold else "", 9)
                self.write(5, _safe_text(segment))
            self.ln(5)
        self.ln(1)

    def data_table(self, headers, rows, col_widths=None, empty_message="Aucune donnée."):
        if not rows:
            self.body_text(empty_message)
            return
        self.set_font(FONT_FAMILY, "", 8)
        # fpdf2's table() uses whatever fill color is CURRENTLY set as the data rows' default
        # background when no per-row FontFace overrides it -- without this reset, data rows pick
        # up whatever set_fill_color() was last called for elsewhere on the page (the ML grade
        # box, probability bars...), which is how a table ended up fully red in testing.
        self.set_fill_color(255, 255, 255)
        header_style = FontFace(family=FONT_FAMILY, emphasis="BOLD", fill_color=BRAND_PANEL_BG, color=BRAND_PRIMARY)
        data_style = FontFace(family=FONT_FAMILY, fill_color=(255, 255, 255), color=(0, 0, 0))
        with self.table(
            [headers] + rows,
            col_widths=col_widths,
            text_align="LEFT",
            headings_style=header_style,
            cell_fill_color=data_style.fill_color,
            cell_fill_mode="ROWS",
            line_height=5,
            padding=1.5,
        ):
            pass
        self.set_fill_color(255, 255, 255)
        self.ln(1)


def _default_output_path(alert_id):
    timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    filename = "rapport_alerte_{}_{}.pdf".format(alert_id, timestamp)
    return os.path.join(REPORTS_OUTPUT_DIR, filename)


def _coherence_color(score):
    if score >= COHERENCE_THRESHOLD_VALIDATE:
        return COHERENT_COLOR
    if score >= COHERENCE_THRESHOLD_COMPLEMENT:
        return GRADE_COLORS["FalsePositive"]  # orange, same "intermediate" semantic as decide_action
    return TENSION_COLOR


def generate_pdf_report(pipeline_result, output_path=None):
    """
    :param pipeline_result: dict with keys:
        - alert: the raw alert dict (OrgId, IncidentId, AlertId, IncidentGrade, evidence, ...)
        - alert_data: entities handed to the agent (account_ids/device_ids/.../mitre_techniques)
        - ml_result: predict_alert()'s output ({"predicted_grade", "probabilities"})
        - agent_result: run_investigation()'s output (final_summary, tool_calls_log,
          confidence_score, coherence_justification, decided_action, ...)
        - synthese: str, produced by run_full_pipeline.build_synthese()
    :param output_path: where to write the PDF; defaults to
        REPORTS_OUTPUT_DIR/rapport_alerte_<AlertId>_<timestamp>.pdf
    :return: the output_path actually written to
    """
    alert = pipeline_result["alert"]
    alert_data = pipeline_result["alert_data"]
    ml_result = pipeline_result["ml_result"]
    agent_result = pipeline_result["agent_result"]
    synthese = pipeline_result["synthese"]
    tool_calls_log = agent_result.get("tool_calls_log") or []

    if output_path is None:
        output_path = _default_output_path(alert["AlertId"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pdf = _ReportPDF()
    _register_fonts(pdf)
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # -- En-tête : logo + titre --------------------------------------------------------------
    header_top_y = pdf.get_y()
    if os.path.exists(LOGO_PATH):
        try:
            pdf.image(LOGO_PATH, x=pdf.l_margin, y=header_top_y, h=10)
        except Exception:
            logger.warning("Logo trouvé à %s mais illisible par fpdf2 -- rapport généré sans logo.", LOGO_PATH)
    else:
        logger.warning("Logo introuvable à %s, rapport généré sans logo.", LOGO_PATH)

    pdf.set_xy(pdf.l_margin, header_top_y)
    pdf.set_font(FONT_FAMILY, "B", 16)
    pdf.set_text_color(*BRAND_PRIMARY)
    pdf.cell(0, 10, _safe_text("Rapport d'investigation SOC"), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_y(max(pdf.get_y(), header_top_y + 12))
    pdf.set_draw_color(*BRAND_PRIMARY)
    pdf.set_line_width(0.8)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(4)

    # -- Bandeau d'identification --------------------------------------------------------------
    pdf.set_fill_color(*BRAND_PANEL_BG)
    pdf.set_font(FONT_FAMILY, "B", 10)
    banner_text = "AlertId={}   |   OrgId={}   |   IncidentId={}   |   Généré le {}".format(
        alert["AlertId"], alert["OrgId"], alert["IncidentId"],
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    pdf.cell(0, 9, _safe_text(banner_text), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # -- 1. Prédiction ML (Phase 1) -------------------------------------------------------------
    pdf.section_title("1. Prédiction ML (Phase 1)")
    grade = ml_result["predicted_grade"]
    grade_color = GRADE_COLORS.get(grade, GRADE_COLOR_DEFAULT)
    pdf.set_fill_color(*grade_color)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(FONT_FAMILY, "B", 12)
    pdf.cell(0, 10, _safe_text("Grade prédit : {}".format(grade)), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    pdf.set_font(FONT_FAMILY, "", 9)
    bar_max_width = 60
    for prob_grade, proba in ml_result["probabilities"].items():
        pdf.cell(45, 6, _safe_text("{} :".format(prob_grade)))
        pdf.cell(18, 6, _safe_text("{:.1f}%".format(proba * 100)))
        bar_x, bar_y = pdf.get_x(), pdf.get_y() + 1.2
        pdf.set_fill_color(*BRAND_PANEL_BG)
        pdf.rect(bar_x, bar_y, bar_max_width, 3.5, style="F")
        pdf.set_fill_color(*GRADE_COLORS.get(prob_grade, GRADE_COLOR_DEFAULT))
        pdf.rect(bar_x, bar_y, bar_max_width * min(proba, 1.0), 3.5, style="F")
        pdf.ln(7)
    pdf.ln(2)

    # -- 2. Entités soumises à l'agent ------------------------------------------------------------
    pdf.section_title("2. Entités soumises à l'agent")
    pdf.body_text(
        "comptes: {}  |  devices: {}  |  IPs: {}  |  hashes: {}  |  détecteurs: {}".format(
            alert_data.get("account_ids") or "aucun",
            alert_data.get("device_ids") or "aucun",
            alert_data.get("ip_ids") or "aucun",
            alert_data.get("hash_ids") or "aucun",
            alert_data.get("detector_ids") or "aucun",
        )
    )
    entity_rows = extract_entity_table(tool_calls_log)
    pdf.data_table(
        headers=["Type", "ID", "Statut", "Occurrences", "TP-rate", "Catégorie freq.", "Vu le"],
        rows=[
            [r["entity_type"], str(r["entity_id"]), r["status"], r["total_occurrences"],
             r["tp_rate"], r["most_common_category"], r["last_seen"]]
            for r in entity_rows
        ],
        col_widths=(20, 18, 24, 22, 18, 40, 32),
        empty_message="Aucune entité vérifiée par l'agent (pas d'outil lookup_entity_history_for_multiple appelé).",
    )

    # -- 3. Techniques MITRE ---------------------------------------------------------------------
    pdf.section_title("3. Techniques MITRE ATT&CK identifiées")
    mitre_rows = extract_mitre_table(tool_calls_log)
    pdf.data_table(
        headers=["ID", "Nom", "Tactiques"],
        rows=[[r["technique_id"], r["name"], r["tactics"]] for r in mitre_rows],
        col_widths=(22, 60, 92),
        empty_message="Aucune technique MITRE sur cette alerte.",
    )

    # -- 4. Contre-mesures ------------------------------------------------------------------------
    pdf.section_title("4. Contre-mesures CISA COUN7ER")
    cm_rows = extract_countermeasures_table(tool_calls_log)
    pdf.body_text("Contre-mesures brutes disponibles pour les techniques identifiées (liste complète CISA COUN7ER) :")
    pdf.data_table(
        headers=["Technique", "ID", "Nom"],
        rows=[[r["technique_id"], r["countermeasure_id"], r["name"]] for r in cm_rows],
        col_widths=(24, 22, 128),
        empty_message="Aucune contre-mesure (aucune technique MITRE sur cette alerte).",
    )
    pdf.ln(1)
    pdf.set_font(FONT_FAMILY, "B", 9)
    pdf.cell(0, 6, _safe_text("Analyse et sélection de l'agent (texte libre -- raisonnement du LLM) :"),
             new_x="LMARGIN", new_y="NEXT")
    # final_summary mixes an entity recap (now redundant with section 2's real table), MITRE
    # prose, and the countermeasure selection/justification (the genuinely free-form part) --
    # splitting those apart reliably from the raw text isn't feasible, so the redundant table
    # rows/headings are stripped and the rest (mostly the selection+justification) is kept as
    # real prose with **bold** rendered as actual bold, not asterisks.
    pdf.prose_with_bold(clean_llm_prose(agent_result.get("final_summary") or "(aucun résumé)"))

    # -- 5. Évaluation de cohérence -----------------------------------------------------------------
    pdf.section_title("5. Évaluation de cohérence")
    score = agent_result.get("confidence_score", 0.0)
    pdf.set_font(FONT_FAMILY, "B", 22)
    pdf.set_text_color(*_coherence_color(score))
    pdf.cell(30, 12, _safe_text("{:.2f}".format(score)))
    pdf.set_text_color(0, 0, 0)
    pdf.set_font(FONT_FAMILY, "B", 10)
    pdf.cell(0, 12, _safe_text("Action décidée : {}".format(agent_result.get("decided_action", "-"))),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.prose_with_bold(clean_llm_prose(agent_result.get("coherence_justification") or ""))

    # -- 6. Synthèse ML <-> Agent ---------------------------------------------------------------------
    pdf.section_title("6. Synthèse ML <-> Agent")
    is_tension = synthese.strip().upper().startswith("EN TENSION")
    is_coherent = synthese.strip().upper().startswith("COHERENT")
    box_color = TENSION_COLOR if is_tension else (COHERENT_COLOR if is_coherent else NEUTRAL_COLOR)
    pdf.set_fill_color(*box_color)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(FONT_FAMILY, "B", 9)
    label = "EN TENSION" if is_tension else ("COHÉRENT" if is_coherent else "NON CONCLUANT")
    pdf.cell(0, 8, _safe_text(label), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)
    pdf.body_text(synthese)

    # -- Réserve vérification : vrai label -----------------------------------------------------------
    pdf.ln(2)
    pdf.set_draw_color(*BRAND_MUTED)
    pdf.set_line_width(0.3)
    box_y = pdf.get_y()
    pdf.rect(pdf.l_margin, box_y, pdf.w - pdf.l_margin - pdf.r_margin, 16)
    pdf.set_xy(pdf.l_margin + 3, box_y + 2)
    pdf.set_font(FONT_FAMILY, "I", 8)
    pdf.set_text_color(*BRAND_MUTED)
    pdf.cell(0, 5, _safe_text("RÉSERVE VÉRIFICATION INTERNE -- jamais fourni au système (ML ou agent)"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin + 3)
    pdf.set_font(FONT_FAMILY, "B", 10)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 6, _safe_text("Vrai IncidentGrade : {}".format(alert.get("IncidentGrade", "?"))))

    pdf.output(output_path)
    logger.info("Rapport PDF généré : %s", output_path)
    return output_path
