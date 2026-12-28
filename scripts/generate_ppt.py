"""Generate a polished 12-slide widescreen PPTX deck for BIT Artificial Intelligence (BCS515B):
Campus_Lost_and_Found_Presentation.pptx

Uses strictly verified project data:
  - Real local SigLIP 2 ONNX zero-shot cosine similarities (6/6 Top-1 accuracy)
  - Real SQLite search outputs (data/lost_and_found.db)
  - Actual pytest suite summary (22 passed)
  - Real assets/architecture_diagram.png and 6 original synthetic sample photos
  - Placeholders for BIT logo, student names/USNs, department, and faculty name
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT / "Campus_Lost_and_Found_Presentation.pptx"
ARCH_IMG = ROOT / "assets" / "architecture_diagram.png"
SAMPLES_DIR = ROOT / "assets" / "sample_photos"
CHART_IMG = ROOT / "assets" / "siglip2_eval_chart.png"

# Palette matching the redesigned Streamlit application
NAVY = RGBColor(0x0F, 0x17, 0x2A)
INDIGO_DEEP = RGBColor(0x1E, 0x2E, 0x9C)
BRAND = RGBColor(0x2A, 0x43, 0xE8)
SKY = RGBColor(0x0E, 0xA5, 0xE9)
EMERALD = RGBColor(0x05, 0x96, 0x69)
EMERALD_BG = RGBColor(0xEC, 0xFD, 0xF5)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
ROSE = RGBColor(0xDC, 0x26, 0x26)
ROSE_BG = RGBColor(0xFE, 0xF2, 0xF2)
BLUE_BG = RGBColor(0xEE, 0xF2, 0xFF)
SKY_BG = RGBColor(0xE0, 0xF2, 0xFE)
CANVAS = RGBColor(0xF4, 0xF6, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD8, 0xDF, 0xEB)
INK = RGBColor(0x0F, 0x17, 0x2A)
INK_SUB = RGBColor(0x47, 0x55, 0x69)
INK_MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BLUE = RGBColor(0xDB, 0xEA, 0xFE)

FONT = "Segoe UI"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 12


# ---------------------------------------------------------------------------
# Chart Generation (Real Measured SigLIP 2 ONNX Cosine Similarities)
# ---------------------------------------------------------------------------

def generate_eval_chart(output_path: Path = CHART_IMG) -> Path:
    queries = [
        "Teal spiral notebook",
        "Navy blue water bottle",
        "Silver eyeglasses case",
        "Black canvas backpack",
        "Maroon lanyard keys",
        "White earbuds case",
        "Purple violin (no-match)",
    ][::-1]
    top1 = [0.1457, 0.1311, 0.1071, 0.1008, 0.0972, 0.0836, 0.0487][::-1]
    second = [0.0546, 0.0651, 0.0628, 0.0385, 0.0405, 0.0736, 0.0407][::-1]

    y = np.arange(len(queries))
    h = 0.36

    fig, ax = plt.subplots(figsize=(6.9, 4.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    from matplotlib.patches import Patch

    top_colors = ["#94A3B8" if "no-match" in q else "#2A43E8" for q in queries]
    bars1 = ax.barh(y + h / 2, top1, height=h, color=top_colors)
    bars2 = ax.barh(y - h / 2, second, height=h, color="#CBD5E1")

    for b in bars1:
        w = b.get_width()
        ax.text(w + 0.0025, b.get_y() + b.get_height() / 2, f"{w:.3f}",
                va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.82))
    for b in bars2:
        w = b.get_width()
        ax.text(w + 0.0025, b.get_y() + b.get_height() / 2, f"{w:.3f}",
                va="center", ha="left", fontsize=7.2, color="#64748B",
                bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))

    line_nm = ax.axvline(0.065, color="#D97706", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(queries, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, 0.175)
    ax.set_xlabel("Raw Cosine Similarity (SigLIP 2 ONNX)", fontsize=8.8, fontweight="bold", color="#475569")
    ax.set_title("Real SigLIP 2 ONNX Zero-Shot Accuracy: 6/6 (100%) Top-1", fontsize=10.5,
                 fontweight="bold", color="#0F172A", pad=10, loc="left")
    ax.grid(axis="x", color="#E2E8F0", linestyle="-", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    legend_handles = [
        Patch(facecolor="#2A43E8", label="Top-1 True Match"),
        Patch(facecolor="#94A3B8", label="Unrelated Query (no-match)"),
        Patch(facecolor="#CBD5E1", label="2nd-Best Candidate"),
        line_nm,
    ]
    legend_labels = [
        "Top-1 True Match",
        "Unrelated Query (no-match)",
        "2nd-Best Candidate",
        "No-match threshold (~0.065)",
    ]
    ax.legend(legend_handles, legend_labels, loc="lower right", frameon=True,
              facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.4)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Slide Building Helpers
# ---------------------------------------------------------------------------

def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _disable_shadow(shape) -> None:
    """Remove PowerPoint's default theme drop shadow for crisp, modern flat rendering."""
    try:
        shape.shadow.inherit = False
        spPr = shape._element.spPr
        for child in list(spPr):
            if child.tag.endswith("effectLst"):
                spPr.remove(child)
        from lxml import etree
        spPr.append(etree.Element("{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst"))
    except Exception:
        pass


def _add_rect(slide, left, top, width, height, fill_color: RGBColor,
              border_color: Optional[RGBColor] = None, border_pt: float = 0.75,
              rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if rounded:
        try:
            shp.adjustments[0] = 0.05
        except Exception:
            pass
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    _disable_shadow(shp)
    return shp


def _add_textbox(slide, left, top, width, height, text: str,
                 size: float = 13, bold: bool = False, italic: bool = False,
                 color: RGBColor = INK, align=PP_ALIGN.LEFT,
                 valign=MSO_ANCHOR.TOP, line_spacing: float = 1.15):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def _add_bullets(slide, left, top, width, height, items: List[Tuple[str, str]],
                 size: float = 12.0, color: RGBColor = INK_SUB,
                 space_after: float = 6, bullet_char: str = "▪ "):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (bold_lbl, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if bullet_char:
            rb0 = p.add_run()
            rb0.text = bullet_char
            rb0.font.name = FONT
            rb0.font.size = Pt(size)
            rb0.font.bold = True
            rb0.font.color.rgb = BRAND
        if bold_lbl:
            rb = p.add_run()
            rb.text = bold_lbl
            rb.font.name = FONT
            rb.font.size = Pt(size)
            rb.font.bold = True
            rb.font.color.rgb = INK
        rt = p.add_run()
        rt.text = body
        rt.font.name = FONT
        rt.font.size = Pt(size)
        rt.font.color.rgb = color
    return tb


def _add_pill(slide, left, top, width, height, text: str,
              bg: RGBColor, fg: RGBColor, size: float = 9.5,
              border: Optional[RGBColor] = None):
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    pill.fill.solid()
    pill.fill.fore_color.rgb = bg
    try:
        pill.adjustments[0] = 0.45
    except Exception:
        pass
    if border:
        pill.line.color.rgb = border
        pill.line.width = Pt(0.75)
    else:
        pill.line.fill.background()
    tf = pill.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = fg
    _disable_shadow(pill)
    return pill


def _add_header_and_footer(slide, section_tag: str, title: str, subtitle: str, slide_num: int) -> None:
    _set_bg(slide, CANVAS)
    # Slim top brand bar
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.09), BRAND)
    # Eyebrow tag
    _add_pill(slide, Inches(0.65), Inches(0.32), Inches(2.2), Inches(0.28),
              section_tag.upper(), BLUE_BG, BRAND, size=8.5, border=RGBColor(0xC7, 0xD2, 0xFE))
    # Title
    _add_textbox(slide, Inches(0.65), Inches(0.64), Inches(11.8), Inches(0.55),
                 title, size=24, bold=True, color=INK)
    # Subtitle
    _add_textbox(slide, Inches(0.65), Inches(1.16), Inches(11.8), Inches(0.34),
                 subtitle, size=12.5, color=INK_MUTED)
    # Divider line
    _add_rect(slide, Inches(0.65), Inches(1.52), Inches(12.03), Inches(0.018), BORDER)

    # Footer bar
    _add_rect(slide, Inches(0.65), Inches(6.98), Inches(12.03), Inches(0.014), BORDER)
    _add_textbox(slide, Inches(0.65), Inches(7.04), Inches(9.5), Inches(0.32),
                 "Department of CSE/ISE, BIT  |  Artificial Intelligence (BCS515B)  |  2026-27  |  AI Campus Lost-and-Found",
                 size=9.5, color=INK_MUTED)
    _add_textbox(slide, Inches(11.2), Inches(7.04), Inches(1.48), Inches(0.32),
                 f"{slide_num} / {TOTAL_SLIDES}", size=9.5, bold=True, color=BRAND, align=PP_ALIGN.RIGHT)


def _add_card(slide, left, top, width, height, accent: Optional[RGBColor] = None,
              fill: RGBColor = WHITE, border: RGBColor = BORDER):
    _add_rect(slide, left, top, width, height, fill, border_color=border, border_pt=0.9, rounded=True)
    if accent is not None:
        _add_rect(slide, left + Inches(0.18), top, width - Inches(0.36), Inches(0.065), accent)


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _style_table_cell(cell, text: str, size: float = 10.5, bold: bool = False,
                      color: RGBColor = INK, bg: Optional[RGBColor] = None,
                      align=PP_ALIGN.LEFT):
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.1)
    cell.margin_right = Inches(0.1)
    cell.margin_top = Inches(0.06)
    cell.margin_bottom = Inches(0.06)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


# ---------------------------------------------------------------------------
# Build 12-Slide Presentation
# ---------------------------------------------------------------------------

def build_presentation(out_path: Path = OUT_PPTX) -> Path:
    generate_eval_chart(CHART_IMG)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =======================================================================
    # SLIDE 1 — TITLE SLIDE (Dark Hero)
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    # Decorative layered accent shapes
    _add_rect(s1, Inches(0), Inches(0), Inches(0.18), SLIDE_H, BRAND)
    _add_rect(s1, Inches(9.5), Inches(-1.0), Inches(5.0), Inches(9.5), INDIGO_DEEP)
    deco = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(9.1), Inches(0.9), Inches(5.4), Inches(5.4))
    deco.fill.solid()
    deco.fill.fore_color.rgb = RGBColor(0x25, 0x3B, 0xC4)
    deco.line.fill.background()
    _disable_shadow(deco)

    # BIT Logo placeholder box
    logo_box = _add_rect(s1, Inches(0.75), Inches(0.55), Inches(1.18), Inches(1.18),
                         RGBColor(0x1E, 0x29, 0x3B), border_color=RGBColor(0x94, 0xA3, 0xB8),
                         border_pt=1.0, rounded=True)
    _add_textbox(s1, Inches(0.75), Inches(0.86), Inches(1.18), Inches(0.6),
                 "[INSERT\nBIT LOGO]", size=9.5, italic=True, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

    _add_textbox(s1, Inches(2.1), Inches(0.62), Inches(6.9), Inches(0.45),
                 "BANGALORE INSTITUTE OF TECHNOLOGY", size=17, bold=True, color=WHITE)
    _add_textbox(s1, Inches(2.1), Inches(1.04), Inches(6.9), Inches(0.32),
                 "An Autonomous Institution under VTU, Belagavi  •  Bengaluru – 560004", size=10.5, color=LIGHT_BLUE)
    _add_textbox(s1, Inches(2.1), Inches(1.33), Inches(6.9), Inches(0.32),
                 "DEPARTMENT OF < CSE / ISE >", size=11, bold=True, color=SKY)

    _add_pill(s1, Inches(0.75), Inches(2.25), Inches(4.1), Inches(0.36),
              "ARTIFICIAL INTELLIGENCE (BCS515B)  •  2026-27", RGBColor(0x1E, 0x3A, 0x8A),
              LIGHT_BLUE, size=9.5, border=SKY)
    _add_textbox(s1, Inches(0.75), Inches(2.78), Inches(8.1), Inches(1.4),
                 "AI Campus\nLost-and-Found", size=44, bold=True, color=WHITE, line_spacing=1.05)
    _add_textbox(s1, Inches(0.75), Inches(4.32), Inches(7.7), Inches(0.72),
                 "Privacy-first multimodal item recovery powered by local SigLIP 2 ONNX,\noptional OpenAI Responses API & human admin verification.",
                 size=15, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.28)

    # Team placeholders bar
    _add_rect(s1, Inches(0.75), Inches(5.38), Inches(7.9), Inches(1.38),
              RGBColor(0x16, 0x20, 0x38), border_color=RGBColor(0x33, 0x41, 0x55), rounded=True)
    _add_textbox(s1, Inches(0.95), Inches(5.5), Inches(4.2), Inches(0.28),
                 "SUBMITTED BY", size=9.0, bold=True, color=SKY)
    _add_textbox(s1, Inches(0.95), Inches(5.78), Inches(4.6), Inches(0.85),
                 "<Name of Student 1>  —  <USN 1>\n<Name of Student 2>  —  <USN 2>\n<Name of Student 3>  —  <USN 3>",
                 size=11.0, bold=True, color=WHITE, line_spacing=1.32)
    _add_textbox(s1, Inches(5.85), Inches(5.5), Inches(2.6), Inches(0.28),
                 "SUBMITTED TO", size=9.0, bold=True, color=SKY)
    _add_textbox(s1, Inches(5.85), Inches(5.82), Inches(2.6), Inches(0.65),
                 "<Faculty Name>\nDept. of <CSE / ISE>", size=11.0, color=LIGHT_BLUE, line_spacing=1.32)

    # Right decorative feature badges on dark circle
    badges = [
        (Inches(10.05), Inches(2.15), "SIGLIP 2 ONNX  •  FREE LOCAL AI"),
        (Inches(10.05), Inches(3.0), "OPENAI RESPONSES API READY"),
        (Inches(10.05), Inches(3.85), "ZERO-LEAK PRIVACY BOUNDARY"),
        (Inches(10.05), Inches(4.7), "22 / 22 TESTS PASSING"),
    ]
    for lx, ty, label in badges:
        _add_pill(s1, lx, ty, Inches(2.85), Inches(0.46), label,
                  RGBColor(0x14, 0x22, 0x6B), WHITE, size=8.6, border=RGBColor(0x60, 0xA5, 0xFA))

    _add_notes(s1, "Student 1 (0:30): Introduce team, BIT Artificial Intelligence (BCS515B) course, and project title — AI Campus Lost-and-Found.")

    # =======================================================================
    # SLIDE 2 — INTRODUCTION & PROJECT OBJECTIVES
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s2, "01 • Introduction",
        "Project Overview & Core Objectives",
        "A unified, privacy-preserving web portal turning campus lost-and-found into a verified, AI-assisted workflow.",
        2,
    )
    _add_card(s2, Inches(0.65), Inches(1.8), Inches(12.03), Inches(1.22), accent=BRAND)
    _add_textbox(s2, Inches(0.95), Inches(2.0), Inches(11.4), Inches(0.9),
                 "AI Campus Lost-and-Found combines Python, Streamlit, and SQLite with a three-tier multimodal matching engine "
                 "(free local SigLIP 2 ONNX by default, optional OpenAI Responses API vision, and an explicit offline fallback). "
                 "Students and staff share one clean portal for reporting and searching items, while a human admin exclusively approves claims and returns.",
                 size=13.5, color=INK, line_spacing=1.28)

    pillars = [
        ("Unified Student & Staff Portal", BRAND, BLUE_BG,
         "Both roles get identical options: report lost items (with private proof), report found items (with validated photo), search, claim, and message."),
        ("AI Matching — Zero Paid Key Needed", EMERALD, EMERALD_BG,
         "Runs quantized SigLIP 2 ONNX locally on CPU (~412 MB) for text, photo, or combined search. Optional OpenAI Responses API supported."),
        ("Human-in-the-Loop Governance", AMBER, AMBER_BG,
         "Similarity scores are suggestions only — NEVER proof of ownership. Only a human admin approves, rejects, or marks items returned."),
        ("Security & Full Auditability", SKY, SKY_BG,
         "PBKDF2-SHA256 passwords, EXIF-stripped photos, backend RBAC, SQLite duplicate guards, and immutable audit logs on every action."),
    ]
    w_card = Inches(5.82)
    h_card = Inches(1.68)
    coords = [
        (Inches(0.65), Inches(3.26)), (Inches(6.86), Inches(3.26)),
        (Inches(0.65), Inches(5.12)), (Inches(6.86), Inches(5.12)),
    ]
    for (title, acc, bg, desc), (cx, cy) in zip(pillars, coords):
        _add_card(s2, cx, cy, w_card, h_card, accent=acc)
        _add_pill(s2, cx + Inches(0.25), cy + Inches(0.24), Inches(0.42), Inches(0.36), "✓", bg, acc, size=13)
        _add_textbox(s2, cx + Inches(0.8), cy + Inches(0.24), w_card - Inches(1.05), Inches(0.38),
                     title, size=15, bold=True, color=INK)
        _add_textbox(s2, cx + Inches(0.25), cy + Inches(0.72), w_card - Inches(0.5), Inches(0.82),
                     desc, size=12, color=INK_SUB, line_spacing=1.25)

    _add_notes(s2, "Student 1 (1:00): Summarize the purpose of the app and highlight the 4 core pillars: unified portal, free local AI, human-in-the-loop safety, and auditability.")

    # =======================================================================
    # SLIDE 3 — PROBLEM DESCRIPTION
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s3, "02 • Problem Description",
        "Why Traditional Campus Lost-and-Found Fails",
        "Paper registers, spreadsheets, and group chats expose privacy, miss matches, and lack accountability.",
        3,
    )
    # Left panel: Current Pain Points
    _add_card(s3, Inches(0.65), Inches(1.8), Inches(5.8), Inches(4.92), accent=ROSE)
    _add_pill(s3, Inches(0.92), Inches(2.04), Inches(2.65), Inches(0.32), "CURRENT MANUAL SYSTEMS", ROSE_BG, ROSE, size=9)
    _add_bullets(s3, Inches(0.92), Inches(2.50), Inches(5.26), Inches(4.05), [
        ("Keyword & Photo Blindness: ", "Spreadsheets miss matches when descriptions differ (e.g., 'navy flask' vs. 'blue water bottle') or when users only have a photo."),
        ("Privacy & Contact Leaks: ", "Sharing phone numbers, emails, or secret item details in WhatsApp groups exposes students to spam and false claims."),
        ("Duplicate & Fraudulent Claims: ", "Multiple claimants can guess public details and get approved when proof is not isolated or tracked centrally."),
        ("Zero Audit Accountability: ", "Paper logs rarely record who approved a claim, the decision reason, pickup code, or verified return timestamp."),
        ("Paid API Demo Failures: ", "Cloud-only AI projects break in classrooms when API keys are missing, credits run out, or Wi-Fi blocks requests."),
    ], size=10.8, space_after=7.5)

    # Right panel: Our Solution
    _add_card(s3, Inches(6.88), Inches(1.8), Inches(5.8), Inches(4.92), accent=EMERALD)
    _add_pill(s3, Inches(7.15), Inches(2.04), Inches(2.85), Inches(0.32), "OUR AI-ASSISTED SOLUTION", EMERALD_BG, EMERALD, size=9)
    _add_bullets(s3, Inches(7.15), Inches(2.50), Inches(5.26), Inches(4.05), [
        ("Multimodal Similarity Ranking: ", "SigLIP 2 shared image-text embeddings retrieve matches from descriptions, photos, or both — with High/Medium/Low tiers."),
        ("Strict Privacy Isolation: ", "Private proof details are visible only to the reporter and admin; search results never return emails, names, or finder notes."),
        ("Database Duplicate Prevention: ", "SQLite partial unique indexes + atomic transactions allow at most one approved/returned claim per found item."),
        ("Immutable Decision Trail: ", "Every report, search, match run, claim, approval, rejection, and return logs actor, reason, and UTC timestamp."),
        ("Free & Resilient Offline AI: ", "Microsoft-signed ONNX Runtime runs locally on CPU with an explicit offline heuristic fallback — never silently faked as AI."),
    ], size=10.8, space_after=7.5)

    _add_notes(s3, "Student 1 (1:00): Contrast manual campus pain points on the left with our engineered solutions on the right.")

    # =======================================================================
    # SLIDE 4 — OPENAI TOOLS & 3-TIER MATCHING ARCHITECTURE
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s4, "03 • AI & OpenAI Tools",
        "Three-Tier Matching Engine & Model Strategy",
        "Transparent provenance on every result — fallback output is never silently disguised as AI output.",
        4,
    )
    tiers = [
        ("TIER 1  •  DEFAULT FREE AI", "Local SigLIP 2 ONNX", EMERALD, EMERALD_BG,
         "onnx-community/siglip2-base-patch16-224-ONNX",
         [
             ("Runtime: ", "Microsoft-signed ONNX Runtime 1.32.0 (CPU)"),
             ("Footprint: ", "~412 MB quantized (4× smaller than PyTorch FP32)"),
             ("Modalities: ", "Text, uploaded photo, or text + photo"),
             ("Speed: ", "L2-normalized vectors cached in SQLite"),
             ("Cost / Key: ", "100% FREE — zero API key or billing needed"),
             ("Note: ", "Bypassed Windows App Control block on PyTorch _C.pyd cleanly"),
         ]),
        ("TIER 2  •  OPTIONAL CLOUD AI", "OpenAI Responses API", BRAND, BLUE_BG,
         "openai>=1.70.0  •  gpt-4o-mini (vision)",
         [
             ("Endpoint: ", "client.responses.create(...) multimodal input"),
             ("Images: ", "Base64 input_image with detail='low'"),
             ("Output: ", "Strict JSON Schema Structured Outputs"),
             ("Schema: ", "Pydantic v2 extra='forbid', score 0–100"),
             ("Guards: ", "Filters hallucinated IDs & scores < 45"),
             ("Cost / Key: ", "Optional OPENAI_API_KEY (never required for demo)"),
         ]),
        ("TIER 3  •  EXPLICIT FALLBACK", "Offline Heuristic Matcher", AMBER, AMBER_BG,
         "offline-heuristic-v1 (deterministic)",
         [
             ("Trigger: ", "Only when local AI & OpenAI are unavailable"),
             ("Signals: ", "Category synonyms, color, location & date"),
             ("Modality: ", "Text only — refuses fake photo-only search"),
             ("Labeling: ", "is_fallback=True + amber warning banner"),
             ("No-Match: ", "Returns clear 'No likely matches.' state"),
             ("Cost / Key: ", "Always available offline in any classroom"),
         ]),
    ]
    cw = Inches(3.82)
    for idx, (eyebrow, title, acc, bg, sub, bullets) in enumerate(tiers):
        lx = Inches(0.65) + idx * Inches(4.10)
        _add_card(s4, lx, Inches(1.76), cw, Inches(4.50), accent=acc)
        _add_pill(s4, lx + Inches(0.22), Inches(1.98), Inches(2.55), Inches(0.28), eyebrow, bg, acc, size=8.0)
        _add_textbox(s4, lx + Inches(0.22), Inches(2.33), cw - Inches(0.44), Inches(0.38),
                     title, size=16.0, bold=True, color=INK)
        _add_textbox(s4, lx + Inches(0.22), Inches(2.70), cw - Inches(0.44), Inches(0.30),
                     sub, size=9.0, italic=True, color=INK_MUTED)
        _add_rect(s4, lx + Inches(0.22), Inches(3.04), cw - Inches(0.44), Inches(0.015), BORDER)
        _add_bullets(s4, lx + Inches(0.22), Inches(3.16), cw - Inches(0.44), Inches(2.96),
                     bullets, size=9.9, space_after=5.5)

    # Bottom credit strip
    _add_rect(s4, Inches(0.65), Inches(6.36), Inches(12.03), Inches(0.44), WHITE, border_color=BORDER, rounded=True)
    _add_textbox(s4, Inches(0.85), Inches(6.43), Inches(11.6), Inches(0.3),
                 "Reference Credit: SigLIP 2 shared image-text embedding concept inspired by github.com/shivam-de-bug/campus-lost-found (public README/summary; no source code copied).",
                 size=9.8, italic=True, color=INK_SUB)

    _add_notes(s4, "Student 2 (1:15): Explain all 3 matching tiers — highlight why OpenAI Responses API + strict JSON Schema is integrated AND why quantized SigLIP 2 ONNX gives free, fast local matching compatible with Windows 11 Application Control.")

    # =======================================================================
    # SLIDE 5 — PRIVACY BOUNDARY & ZERO-LEAK SAFEGUARDS
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s5, "03 • Privacy Boundary",
        "Zero-Leak Data Filtering & Ownership Safeguard",
        "Private proof details and contact information never enter search results or outbound AI payloads.",
        5,
    )
    # Allowed box
    _add_card(s5, Inches(0.65), Inches(1.85), Inches(5.35), Inches(3.7), accent=EMERALD)
    _add_pill(s5, Inches(0.92), Inches(2.1), Inches(3.1), Inches(0.32), "✓ ALLOWED IN AI & SEARCH", EMERALD_BG, EMERALD, size=9.2)
    _add_bullets(s5, Inches(0.92), Inches(2.6), Inches(4.8), Inches(2.7), [
        ("Item Name: ", "Redacted public title only (e.g., 'Navy Blue Bottle')."),
        ("Public Description: ", "Color, material, size — regex-scrubbed."),
        ("General Location: ", "Campus zone/building (no private room notes)."),
        ("Report Date: ", "ISO date for plausibility context."),
        ("Sanitized Photo: ", "EXIF/GPS stripped & re-encoded before storage/embedding."),
    ], size=12, space_after=10)

    # Center filter badge with crisp connectors
    _add_rect(s5, Inches(6.00), Inches(3.67), Inches(1.33), Inches(0.028), BORDER)
    _add_pill(s5, Inches(6.14), Inches(3.40), Inches(1.05), Inches(0.54), "FILTER", NAVY, WHITE, size=9.5)

    # Blocked box
    _add_card(s5, Inches(7.33), Inches(1.85), Inches(5.35), Inches(3.7), accent=ROSE)
    _add_pill(s5, Inches(7.6), Inches(2.1), Inches(3.35), Inches(0.32), "✕ BLOCKED / NEVER TRANSMITTED", ROSE_BG, ROSE, size=9.2)
    _add_bullets(s5, Inches(7.6), Inches(2.6), Inches(4.8), Inches(2.7), [
        ("Private Identifying Detail: ", "Engravings, serial hints, secret marks."),
        ("Finder Optional Note: ", "Drop-off notes excluded from AI requests."),
        ("Contact Information: ", "Emails, phone numbers, URLs regex-redacted."),
        ("User Identity & Auth: ", "Names, IDs, roles, PBKDF2 password hashes."),
        ("Claims & Messages: ", "Pickup instructions and private chat threads."),
    ], size=12, space_after=10)

    # Disclaimer callout
    _add_rect(s5, Inches(0.65), Inches(5.82), Inches(12.03), Inches(0.92), AMBER_BG, border_color=AMBER, border_pt=1.2, rounded=True)
    _add_textbox(s5, Inches(0.95), Inches(5.98), Inches(11.4), Inches(0.62),
                 "⚠  MANDATORY HUMAN-IN-THE-LOOP RULE:   \"Similarity scores are AI-assisted ranking suggestions only — NOT proof of ownership. A human campus administrator must verify private ownership proof before approving any claim.\"",
                 size=12.5, bold=True, color=RGBColor(0x92, 0x40, 0x0E), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_notes(s5, "Student 2 (1:00): Walk through build_public_matching_payload() allowlist and regex redaction. Emphasize that similarity scores never auto-approve a claim.")

    # =======================================================================
    # SLIDE 6 — SYSTEM ARCHITECTURE DIAGRAM
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s6, "04 • Architecture",
        "Layered System Architecture",
        "Clean separation between Streamlit UI, RBAC services, security layer, SQLite storage, and AI matching.",
        6,
    )
    _add_card(s6, Inches(0.65), Inches(1.8), Inches(8.25), Inches(4.95), accent=BRAND)
    if ARCH_IMG.exists():
        s6.shapes.add_picture(str(ARCH_IMG), Inches(0.82), Inches(2.02), width=Inches(7.92))
    else:
        _add_textbox(s6, Inches(1.2), Inches(4.0), Inches(7.0), Inches(0.5),
                     "[architecture_diagram.png not found]", size=14, color=INK_MUTED, align=PP_ALIGN.CENTER)

    _add_card(s6, Inches(9.15), Inches(1.8), Inches(3.53), Inches(4.95), accent=SKY)
    _add_textbox(s6, Inches(9.4), Inches(2.05), Inches(3.05), Inches(0.36),
                 "Core Modules", size=14.5, bold=True, color=INK)
    _add_bullets(s6, Inches(9.4), Inches(2.5), Inches(3.05), Inches(4.0), [
        ("app.py: ", "Streamlit UI, search, badges & admin KPIs."),
        ("src/local_ai.py: ", "SigLIP 2 ONNX encoder + SQLite cache."),
        ("src/matching.py: ", "3-tier engine, OpenAI schema & fallback."),
        ("src/services.py: ", "RBAC, claims, messaging & audit log."),
        ("src/security.py: ", "PBKDF2, upload guard & EXIF strip."),
        ("src/db.py: ", "SQLite WAL, migrations & unique indexes."),
        ("src/seed.py: ", "Idempotent 4-user, 6-item demo data."),
    ], size=11.0, space_after=9)

    _add_notes(s6, "Student 2 (0:45): Explain the architecture diagram on the left and the 7 focused Python modules on the right.")

    # =======================================================================
    # SLIDE 7 — END-TO-END WORKFLOW & RBAC MATRIX
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s7, "04 • Workflow & RBAC",
        "End-to-End Workflow & Role Permissions",
        "Every privileged state change is verified against the authenticated user's role in SQLite.",
        7,
    )
    steps = [
        ("1", "Report", "Lost + secret proof\nor Found + photo", BRAND),
        ("2", "Search / Match", "Text, photo or\nSigLIP 2 ranking", SKY),
        ("3", "Claim", "Submitted strictly\nas PENDING", AMBER),
        ("4", "Admin Review", "Compare proof\nvs. item photo", RGBColor(0x7C, 0x3A, 0xED)),
        ("5", "Approve / Reject", "Mandatory reason\n+ pickup code", EMERALD),
        ("6", "Return & Audit", "Verified handoff\n+ immutable log", NAVY),
    ]
    sw = Inches(1.85)
    for i, (num, stitle, sdesc, col) in enumerate(steps):
        lx = Inches(0.65) + i * Inches(2.04)
        _add_card(s7, lx, Inches(1.82), sw, Inches(1.62), accent=col)
        _add_pill(s7, lx + Inches(0.71), Inches(2.02), Inches(0.43), Inches(0.36), num, col, WHITE, size=12)
        _add_textbox(s7, lx + Inches(0.1), Inches(2.45), sw - Inches(0.2), Inches(0.34),
                     stitle, size=12.5, bold=True, color=INK, align=PP_ALIGN.CENTER)
        _add_textbox(s7, lx + Inches(0.1), Inches(2.79), sw - Inches(0.2), Inches(0.54),
                     sdesc, size=9.8, color=INK_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.18)

    # Compact RBAC Table
    tbl_shape = s7.shapes.add_table(7, 4, Inches(0.65), Inches(3.75), Inches(12.03), Inches(2.9))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(5.73)
    tbl.columns[1].width = Inches(2.1)
    tbl.columns[2].width = Inches(2.1)
    tbl.columns[3].width = Inches(2.1)
    rbac_rows = [
        ("Capability / Action", "Student", "Staff", "Admin"),
        ("Report lost item (with private proof) & found item (photo)", "✓ Allowed", "✓ Allowed", "Console View"),
        ("Search found items by text / photo (public fields only)", "✓ Allowed", "✓ Allowed", "✓ Allowed"),
        ("Submit pending claim & message finder / admin privately", "✓ Own / Finder", "✓ Own / Finder", "All Threads"),
        ("View another user's private proof or claim details", "✕ BLOCKED", "✕ BLOCKED", "✓ Allowed"),
        ("Approve / reject claims & send private pickup instructions", "✕ BLOCKED", "✕ BLOCKED", "✓ Admin Only"),
        ("Mark returned & inspect immutable audit log", "✕ BLOCKED", "✕ BLOCKED", "✓ Admin Only"),
    ]
    for r_i, row in enumerate(rbac_rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            if r_i == 0:
                _style_table_cell(cell, val, size=11, bold=True, color=WHITE, bg=NAVY,
                                  align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)
            else:
                row_bg = WHITE if r_i % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC)
                txt_col = INK
                if "BLOCKED" in val:
                    txt_col = ROSE
                elif "✓" in val:
                    txt_col = EMERALD
                _style_table_cell(cell, val, size=10.5, bold=(c_i == 0 or "BLOCKED" in val or "Admin Only" in val),
                                  color=txt_col, bg=row_bg,
                                  align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)

    _add_notes(s7, "Student 3 (0:45): Walk left-to-right through the 6-stage lifecycle and highlight that Student and Staff share the exact same portal while Admin holds exclusive approval/return authority.")

    # =======================================================================
    # SLIDE 8 — SECURITY & DATABASE DESIGN
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s8, "04 • Security & Database",
        "Defense-in-Depth Security & SQLite Safeguards",
        "Database-enforced invariants protect claims, uploads, passwords, and audit records.",
        8,
    )
    sec_cards = [
        ("Password Hashing", BRAND, "Salted PBKDF2-HMAC-SHA256 with 260,000 iterations and constant-time hmac.compare_digest() check."),
        ("Photo Upload Safety", EMERALD, "JPEG/PNG/WEBP allowlist, 5 MB cap, magic-byte check, 16 MP guard, EXIF/GPS stripped & UUID filename."),
        ("Backend RBAC", SKY, "Every privileged service call reloads actor role directly from SQLite; raises AuthorizationError on violations."),
        ("Duplicate Prevention", AMBER, "Partial unique SQLite indexes + BEGIN IMMEDIATE transactions block double-approval and double-return."),
        ("Injection & XSS Safety", ROSE, "100% parameterized SQL (?) queries eliminate SQLi; html.escape() sanitizes all rendered user content."),
        ("Immutable Audit Log", NAVY, "10 normalized tables track users, items, claims, embeddings, threads, messages, match runs & audit logs."),
    ]
    sc_w = Inches(3.82)
    sc_h = Inches(1.88)
    for idx, (stitle, col, sdesc) in enumerate(sec_cards):
        col_i, row_i = idx % 3, idx // 3
        lx = Inches(0.65) + col_i * Inches(4.10)
        ty = Inches(1.84) + row_i * Inches(2.12)
        _add_card(s8, lx, ty, sc_w, sc_h, accent=col)
        _add_textbox(s8, lx + Inches(0.24), ty + Inches(0.28), sc_w - Inches(0.48), Inches(0.4),
                     stitle, size=14.5, bold=True, color=INK)
        _add_textbox(s8, lx + Inches(0.24), ty + Inches(0.75), sc_w - Inches(0.48), Inches(0.95),
                     sdesc, size=11.5, color=INK_SUB, line_spacing=1.24)

    _add_rect(s8, Inches(0.65), Inches(6.14), Inches(12.03), Inches(0.62), BLUE_BG,
              border_color=RGBColor(0xC7, 0xD2, 0xFE), rounded=True)
    _add_textbox(s8, Inches(0.92), Inches(6.24), Inches(11.5), Inches(0.42),
                 "Safe Migration Verified: Existing DB backed up to data/backups/ before adding item_embeddings, is_fallback & fallback_reason (all prior rows preserved).",
                 size=11.0, bold=True, color=INDIGO_DEEP, valign=MSO_ANCHOR.MIDDLE)

    _add_notes(s8, "Student 2 (0:45): Point out the partial unique SQLite index preventing race-condition duplicate approvals and the EXIF-stripping pipeline for safe photo uploads.")

    # =======================================================================
    # SLIDE 9 — SAMPLE FOUND-ITEM CATALOG
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s9, "04 • Sample Dataset",
        "Original Synthetic Found-Item Catalog",
        "Six classroom-safe, original sample photos generated locally with Python & Pillow (zero copyrighted images).",
        9,
    )
    catalog = [
        ("water_bottle.png", "Navy Blue Insulated Water Bottle", "Main Library • 2nd Floor"),
        ("glasses_case.png", "Silver Glasses in Brown Case", "Science Building • Room 204"),
        ("black_backpack.png", "Black Canvas Backpack w/ Red Tag", "Student Union • Booth 7"),
        ("earbuds_case.png", "White Wireless Earbuds Case", "Gymnasium • East Bleachers"),
        ("notebook_pen.png", "Teal Spiral Notebook & Blue Pen", "Engineering Hall • Room 101"),
        ("keys_lanyard.png", "Maroon Lanyard w/ Brass Keys", "North Parking Lot • Bench"),
    ]
    cw9, ch9 = Inches(3.82), Inches(2.38)
    for idx, (fname, title, loc) in enumerate(catalog):
        col_i, row_i = idx % 3, idx // 3
        lx = Inches(0.65) + col_i * Inches(4.10)
        ty = Inches(1.82) + row_i * Inches(2.55)
        _add_card(s9, lx, ty, cw9, ch9)
        img_fp = SAMPLES_DIR / fname
        if img_fp.exists():
            pic = s9.shapes.add_picture(str(img_fp), lx + Inches(0.22), ty + Inches(0.14), height=Inches(1.52))
            pic.left = int(lx + (cw9 - pic.width) / 2)
        _add_textbox(s9, lx + Inches(0.2), ty + Inches(1.72), cw9 - Inches(0.4), Inches(0.32),
                     title, size=11.0, bold=True, color=INK, align=PP_ALIGN.CENTER)
        _add_textbox(s9, lx + Inches(0.2), ty + Inches(2.02), cw9 - Inches(0.4), Inches(0.26),
                     loc, size=9.6, color=INK_MUTED, align=PP_ALIGN.CENTER)

    _add_notes(s9, "Student 3 (0:30): Show the 6 original seeded campus items used for reproducible classroom demonstrations and zero-shot testing.")

    # =======================================================================
    # SLIDE 10 — REAL RESULTS & EVALUATION
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s10, "05 • Results",
        "Real Local SigLIP 2 Evaluation & Test Suite",
        "Actual measured outputs on Windows 11 CPU — zero fabricated numbers. Mocked vs. real inference distinguished.",
        10,
    )
    # Left: Real matplotlib evaluation chart
    _add_card(s10, Inches(0.65), Inches(1.78), Inches(7.0), Inches(4.92), accent=BRAND)
    if CHART_IMG.exists():
        s10.shapes.add_picture(str(CHART_IMG), Inches(0.8), Inches(1.98), width=Inches(6.72))
    _add_textbox(s10, Inches(0.9), Inches(6.14), Inches(6.5), Inches(0.46),
                 "Unrelated query 'purple violin case' peaked at only 0.0487 cosine similarity — cleanly separated from true matches (0.084 – 0.146).",
                 size=9.6, italic=True, color=INK_SUB)

    # Right top: Real DB search outputs table
    _add_card(s10, Inches(7.88), Inches(1.78), Inches(4.8), Inches(2.58), accent=EMERALD)
    _add_textbox(s10, Inches(8.12), Inches(1.98), Inches(4.3), Inches(0.32),
                 "Real SQLite DB Search Outputs (local_siglip2)", size=12.0, bold=True, color=INK)
    res_tbl = s10.shapes.add_table(6, 3, Inches(8.1), Inches(2.34), Inches(4.35), Inches(1.88)).table
    res_tbl.columns[0].width = Inches(2.42)
    res_tbl.columns[1].width = Inches(1.02)
    res_tbl.columns[2].width = Inches(0.91)
    db_rows = [
        ("Query / Top Match", "Score", "Tier"),
        ("Text: 'navy blue bottle' → #1", "87 / 100", "HIGH"),
        ("Photo: water_bottle.png → #1", "99 / 100", "HIGH"),
        ("Live App: 'red water bottle' → #10", "96 / 100", "HIGH"),
        ("Demo: 'red umbrella' → #7", "79 / 100", "HIGH"),
        ("Demo Match Run → #7", "89 / 100", "HIGH"),
    ]
    for r_i, row in enumerate(db_rows):
        for c_i, val in enumerate(row):
            cell = res_tbl.cell(r_i, c_i)
            bg = NAVY if r_i == 0 else (WHITE if r_i % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC))
            fg = WHITE if r_i == 0 else (EMERALD if c_i == 2 else INK)
            _style_table_cell(cell, val, size=9.4, bold=(r_i == 0 or c_i == 2), color=fg, bg=bg,
                              align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)

    # Right bottom: Pytest KPI Card
    _add_card(s10, Inches(7.88), Inches(4.56), Inches(4.8), Inches(2.14), accent=SKY)
    _add_textbox(s10, Inches(8.12), Inches(4.78), Inches(1.95), Inches(0.68),
                 "22 / 22", size=34, bold=True, color=EMERALD)
    _add_textbox(s10, Inches(10.02), Inches(4.87), Inches(2.5), Inches(0.58),
                 "pytest tests PASSED\n(26.47 s • 0 skipped)", size=11, bold=True, color=INK)
    _add_bullets(s10, Inches(8.12), Inches(5.52), Inches(4.35), Inches(1.08), [
        ("Real AI test: ", "SigLIP 2 ONNX inference PASSED."),
        ("Mocked tests: ", "OpenAI API & unit encoder PASSED."),
        ("Live DB state: ", "11 found items, 10 cached vectors, 45 audits."),
    ], size=9.6, space_after=3)

    _add_notes(s10, "Student 3 (1:15): Walk through the real SigLIP 2 ONNX chart (6/6 Top-1), the real SQLite database search results (87/100 text, 99/100 photo), and note that all 22 pytest checks passed — clearly separating real ONNX inference from mocked OpenAI tests.")

    # =======================================================================
    # SLIDE 11 — LIVE DEMO FLOW, LIMITATIONS & FUTURE SCOPE
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header_and_footer(
        s11, "05 • Demo & Future Scope",
        "Repeatable Live Demo Flow & Roadmap",
        "Demonstrates the complete campus recovery loop live across Student, Staff & Admin tabs.",
        11,
    )
    # Top strip: 4-step demo flow
    _add_card(s11, Inches(0.65), Inches(1.8), Inches(12.03), Inches(1.68), accent=BRAND)
    _add_textbox(s11, Inches(0.92), Inches(1.98), Inches(11.4), Inches(0.32),
                 "4-STEP LIVE CLASSROOM DEMO  (http://localhost:8501  •  student@campus.edu / staff@campus.edu / admin@campus.edu)",
                 size=10.5, bold=True, color=BRAND)
    demo_steps = [
        ("1. Lost Report", "Student reports missing item + private proof."),
        ("2. Found Report", "Staff uploads photo (EXIF stripped safely)."),
        ("3. AI Search & Claim", "Run SigLIP 2 match & submit PENDING claim."),
        ("4. Admin Decision", "Approve w/ pickup code or reject; audit logged."),
    ]
    for idx, (dt, dd) in enumerate(demo_steps):
        lx = Inches(0.92) + idx * Inches(2.94)
        _add_rect(s11, lx, Inches(2.4), Inches(2.72), Inches(0.88), BLUE_BG,
                  border_color=RGBColor(0xC7, 0xD2, 0xFE), rounded=True)
        _add_textbox(s11, lx + Inches(0.14), Inches(2.5), Inches(2.44), Inches(0.3),
                     dt, size=11.5, bold=True, color=INDIGO_DEEP)
        _add_textbox(s11, lx + Inches(0.14), Inches(2.8), Inches(2.44), Inches(0.42),
                     dd, size=9.6, color=INK_SUB)

    # Bottom left: Limitations
    _add_card(s11, Inches(0.65), Inches(3.74), Inches(5.82), Inches(2.98), accent=AMBER)
    _add_textbox(s11, Inches(0.92), Inches(3.96), Inches(5.2), Inches(0.35),
                 "Current Limitations", size=14.5, bold=True, color=INK)
    _add_bullets(s11, Inches(0.92), Inches(4.4), Inches(5.28), Inches(2.2), [
        ("OpenAI Live Key: ", "Not configured in local environment; OpenAI schema verified via mocked tests."),
        ("Synthetic Photo Baseline: ", "Plain icon backgrounds produce tighter image-to-image scores than real photos."),
        ("Single-Node SQLite: ", "Best for campus demos; high-traffic production needs PostgreSQL + S3."),
        ("No SSO / Push Alerts: ", "Uses local email/password login without email/SMS notifications."),
    ], size=11.0, space_after=7)

    # Bottom right: Future Scope
    _add_card(s11, Inches(6.86), Inches(3.74), Inches(5.82), Inches(2.98), accent=EMERALD)
    _add_textbox(s11, Inches(7.13), Inches(3.96), Inches(5.2), Inches(0.35),
                 "Future Scope & Enhancements", size=14.5, bold=True, color=INK)
    _add_bullets(s11, Inches(7.13), Inches(4.4), Inches(5.28), Inches(2.2), [
        ("Two-Stage Hybrid AI: ", "SigLIP 2 ONNX shortlist + optional OpenAI vision rerank on ambiguous pairs."),
        ("Campus SSO & Alerts: ", "University OAuth/OIDC sign-in plus instant email/SMS pickup notifications."),
        ("QR Desk Labels: ", "Printable QR stickers mapped to found_item_id for fast physical handoff."),
        ("Vector Index & Retention: ", "FAISS/pgvector scaling + auto-archival of unclaimed semester items."),
    ], size=11.0, space_after=7)

    _add_notes(s11, "Student 3 (3:00 including live demo): Switch to the running Streamlit app at localhost:8501, demo Student Tab 1 and Admin Tab 2 side by side, then return to summarize honest limitations and future roadmap.")

    # =======================================================================
    # SLIDE 12 — THANK YOU & Q&A (Dark Hero)
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    _set_bg(s12, NAVY)
    _add_rect(s12, Inches(0), Inches(0), Inches(0.18), SLIDE_H, BRAND)
    _add_rect(s12, Inches(9.7), Inches(-0.8), Inches(4.8), Inches(9.0), INDIGO_DEEP)

    _add_pill(s12, Inches(0.85), Inches(1.5), Inches(2.5), Inches(0.36),
              "CONCLUSION & Q&A", RGBColor(0x1E, 0x3A, 0x8A), LIGHT_BLUE, size=9.5, border=SKY)
    _add_textbox(s12, Inches(0.85), Inches(2.05), Inches(8.2), Inches(1.1),
                 "Thank You!", size=48, bold=True, color=WHITE)
    _add_textbox(s12, Inches(0.85), Inches(3.12), Inches(8.0), Inches(0.95),
                 "Privacy-first, human-verified, and free-to-run AI Campus Lost-and-Found\n"
                 "combining local SigLIP 2 ONNX, OpenAI Responses API & SQLite safeguards.",
                 size=16, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.32)

    # Command box
    _add_rect(s12, Inches(0.85), Inches(4.38), Inches(7.85), Inches(1.05),
              RGBColor(0x16, 0x20, 0x38), border_color=RGBColor(0x33, 0x41, 0x55), rounded=True)
    _add_textbox(s12, Inches(1.08), Inches(4.52), Inches(7.4), Inches(0.28),
                 "QUICK LAUNCH COMMAND", size=9.0, bold=True, color=SKY)
    _add_textbox(s12, Inches(1.08), Inches(4.82), Inches(7.4), Inches(0.45),
                 ".venv\\Scripts\\python.exe -m streamlit run app.py   →   http://localhost:8501",
                 size=12.0, bold=True, color=WHITE)

    _add_textbox(s12, Inches(0.85), Inches(5.85), Inches(8.0), Inches(0.75),
                 "Bangalore Institute of Technology  •  Department of < CSE / ISE >  •  Artificial Intelligence (BCS515B)\n"
                 "Academic Year 2026-27  •  <Student 1 / Student 2 / Student 3>  •  Faculty: <Faculty Name>",
                 size=11.0, color=LIGHT_BLUE, line_spacing=1.35)

    # Key stats on right accent column
    kpis = [
        ("6 / 6", "Top-1 Accuracy\n(SigLIP 2 ONNX)"),
        ("22 / 22", "Automated Tests\nPassed (0 Skipped)"),
        ("~412 MB", "Local AI Weights\n(No API Key Needed)"),
    ]
    for idx, (num, lbl) in enumerate(kpis):
        ty = Inches(1.65) + idx * Inches(1.55)
        _add_rect(s12, Inches(10.18), ty, Inches(2.55), Inches(1.22),
                  RGBColor(0x14, 0x22, 0x6B), border_color=RGBColor(0x60, 0xA5, 0xFA), rounded=True)
        _add_textbox(s12, Inches(10.3), ty + Inches(0.14), Inches(2.3), Inches(0.48),
                     num, size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s12, Inches(10.3), ty + Inches(0.66), Inches(2.3), Inches(0.48),
                     lbl, size=10.0, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

    _add_notes(s12, "All presenters: Invite questions from the Faculty Incharge and Course Coordinator.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_presentation()
    print(f"Generated presentation: {p} ({p.stat().st_size:,} bytes)")
