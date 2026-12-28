"""AI Campus Lost-and-Found — Streamlit Web Application."""

from __future__ import annotations

import base64
import html
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.config import (
    SCORE_DISCLAIMER,
    get_local_ai_model,
    get_openai_model,
    get_uploads_dir,
    is_live_openai_configured,
)
from src.db import init_db
from src.local_ai import get_local_ai_status
from src.matching import MatchingServiceError
from src.security import UploadValidationError, resolve_safe_photo_path
from src.seed import seed_database
from src.services import (
    AuthError,
    AuthorizationError,
    NotFoundError,
    ServiceError,
    admin_decide_claim,
    admin_mark_item_returned,
    admin_update_pickup_instructions,
    authenticate_user,
    create_found_item,
    create_lost_item,
    create_message_thread,
    get_admin_metrics,
    get_latest_matches,
    get_thread_messages,
    get_user_by_id,
    list_accessible_threads,
    list_all_claims_admin,
    list_all_found_items_admin,
    list_all_lost_items_admin,
    list_audit_logs_admin,
    list_found_items_public,
    list_my_claims,
    list_my_found_items,
    list_my_lost_items,
    register_user,
    run_and_store_matches,
    search_found_items,
    send_message,
    submit_claim,
)

# ---------------------------------------------------------------------------
# Page Config & Design System
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Campus Lost-and-Found",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg-canvas: #F4F6FA;
    --surface: #FFFFFF;
    --surface-soft: #F8FAFC;
    --border: #E5E9F2;
    --border-strong: #CBD5E1;
    --ink: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --brand: #2A43E8;
    --brand-deep: #1E2E9C;
    --brand-soft: #EEF2FF;
    --teal: #0EA5E9;
    --success: #059669;
    --success-bg: #ECFDF5;
    --warning: #D97706;
    --warning-bg: #FFFBEB;
    --danger: #DC2626;
    --danger-bg: #FEF2F2;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 2px 6px rgba(15, 23, 42, 0.03);
    --shadow-md: 0 4px 14px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    --shadow-lg: 0 14px 36px rgba(30, 46, 156, 0.14);
}

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}

h1, h2, h3, h4, .brand-font {
    font-family: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif !important;
    letter-spacing: -0.02em;
}

code, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Canvas with subtle ambient light */
.stApp {
    background:
        radial-gradient(950px 420px at 8% -5%, rgba(42, 67, 232, 0.075), transparent 62%),
        radial-gradient(800px 380px at 92% 0%, rgba(14, 165, 233, 0.065), transparent 58%),
        var(--bg-canvas);
}

/* Keep top header unobtrusive while keeping sidebar toggle usable */
header[data-testid="stHeader"] {
    background: rgba(244, 246, 250, 0.72) !important;
    backdrop-filter: blur(8px);
}
[data-testid="stDecoration"] {
    display: none;
}
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] {
    visibility: hidden;
    display: none;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.25rem;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.15rem 0.1rem 1rem 0.1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.sidebar-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #2A43E8 0%, #0EA5E9 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 16px rgba(42, 67, 232, 0.25);
    flex-shrink: 0;
}
.sidebar-brand-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.98rem;
    color: var(--ink);
    line-height: 1.15;
}
.sidebar-brand-sub {
    font-size: 0.72rem;
    color: var(--ink-muted);
    font-weight: 500;
}

.profile-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.9rem;
    margin-bottom: 0.85rem;
    box-shadow: var(--shadow-sm);
}
.profile-row {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.avatar {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.9rem;
    color: #FFFFFF;
    flex-shrink: 0;
}
.avatar-member {
    background: linear-gradient(135deg, #2A43E8 0%, #4F46E5 100%);
}
.avatar-admin {
    background: linear-gradient(135deg, #92400E 0%, #D97706 100%);
}
.profile-name {
    font-weight: 700;
    font-size: 0.9rem;
    color: var(--ink);
    line-height: 1.25;
}
.profile-email {
    font-size: 0.74rem;
    color: var(--ink-muted);
    word-break: break-all;
}

.sidebar-stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    margin: 0.65rem 0 0.85rem 0;
}
.sidebar-stat {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.55rem 0.65rem;
}
.sidebar-stat-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.15rem;
    color: var(--ink);
    line-height: 1.1;
}
.sidebar-stat-lbl {
    font-size: 0.68rem;
    color: var(--ink-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-top: 0.15rem;
}

.engine-card {
    border-radius: 12px;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.9rem;
    font-size: 0.78rem;
    line-height: 1.4;
}
.engine-live {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #065F46;
}
.engine-offline {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
}
.pulse-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 0.4rem;
    vertical-align: middle;
}
.pulse-live {
    background: #10B981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
}
.pulse-offline {
    background: #F59E0B;
    box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}

/* Hero Banners */
.hero-shell {
    position: relative;
    overflow: hidden;
    border-radius: 22px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.1rem;
    color: #FFFFFF;
    box-shadow: var(--shadow-lg);
}
.hero-member {
    background:
        radial-gradient(500px 260px at 88% 12%, rgba(56, 189, 248, 0.34), transparent 62%),
        radial-gradient(380px 220px at 14% 110%, rgba(99, 102, 241, 0.42), transparent 60%),
        linear-gradient(128deg, #0F172A 0%, #1E2E9C 48%, #2A43E8 100%);
}
.hero-admin {
    background:
        radial-gradient(460px 250px at 90% 10%, rgba(251, 191, 36, 0.28), transparent 60%),
        radial-gradient(380px 220px at 12% 115%, rgba(217, 119, 6, 0.32), transparent 60%),
        linear-gradient(128deg, #1C1917 0%, #451A03 52%, #92400E 100%);
    box-shadow: 0 14px 36px rgba(120, 53, 15, 0.18);
}
.hero-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-bottom: 0.85rem;
}
.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(8px);
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #F8FAFC;
}
.hero-mode-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    backdrop-filter: blur(8px);
}
.hero-mode-live {
    background: rgba(16, 185, 129, 0.22);
    border: 1px solid rgba(110, 231, 183, 0.45);
    color: #ECFDF5;
}
.hero-mode-offline {
    background: rgba(245, 158, 11, 0.22);
    border: 1px solid rgba(252, 211, 77, 0.5);
    color: #FEF3C7;
}
.hero-shell h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.15;
    color: #FFFFFF;
}
.hero-shell p {
    margin: 0;
    font-size: 0.96rem;
    color: rgba(241, 245, 249, 0.88);
    max-width: 680px;
    line-height: 1.5;
}
.hero-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-top: 1.15rem;
}
.hero-stat-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 12px;
    padding: 0.5rem 0.9rem;
    min-width: 112px;
    backdrop-filter: blur(6px);
}
.hero-stat-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.25rem;
    color: #FFFFFF;
    line-height: 1.1;
}
.hero-stat-txt {
    font-size: 0.7rem;
    color: rgba(226, 232, 240, 0.86);
    font-weight: 500;
    margin-top: 0.1rem;
}

/* Compact Offline Transparency Bar */
.offline-bar {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    border-radius: 12px;
    padding: 0.65rem 1rem;
    margin-bottom: 1.15rem;
    font-size: 0.83rem;
    color: #92400E;
    line-height: 1.4;
}
.offline-bar code {
    background: rgba(217, 119, 6, 0.12);
    color: #78350F;
    padding: 0.08rem 0.35rem;
    border-radius: 5px;
    font-size: 0.78rem;
}

/* Segmented Pill Tabs */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.35rem;
    gap: 0.3rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.9rem;
    overflow-x: auto;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: var(--ink-secondary) !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.18s ease !important;
    white-space: nowrap;
}
div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    background: #F1F5F9 !important;
    color: var(--ink) !important;
}
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
    background: linear-gradient(135deg, #2A43E8 0%, #3B55F5 100%) !important;
    color: #FFFFFF !important;
}
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    box-shadow: 0 4px 12px rgba(42, 67, 232, 0.25) !important;
}
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
    background: transparent !important;
    margin: 0 !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

/* Bordered Containers / Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    box-shadow: var(--shadow-sm) !important;
    transition: box-shadow 0.2s ease, border-color 0.2s ease !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: var(--shadow-md) !important;
    border-color: #D5DCE8 !important;
}

/* Forms inside cards shouldn't double-border awkwardly */
div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1.35rem !important;
    box-shadow: var(--shadow-sm);
}

/* Inputs & Textareas */
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
    border-radius: 11px !important;
    border-color: #DCE2EE !important;
    background: #FAFBFD !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="textarea"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--brand) !important;
    background: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(42, 67, 232, 0.12) !important;
}

/* Buttons (supports both legacy kind= and Streamlit 1.40+ stBaseButton testids) */
.stButton > button,
.stFormSubmitButton > button {
    border-radius: 11px !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.87rem !important;
    padding: 0.52rem 1.15rem !important;
    transition: transform 0.12s ease, box-shadow 0.18s ease, background 0.18s ease !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, #2A43E8 0%, #3F5BF6 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(42, 67, 232, 0.25) !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p,
.stFormSubmitButton > button[kind="primary"] p,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] p {
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(42, 67, 232, 0.34) !important;
}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stFormSubmitButton > button[kind="secondary"],
.stFormSubmitButton > button[data-testid="stBaseButton-secondaryFormSubmit"] {
    background: #FFFFFF !important;
    border: 1px solid #D4DCE8 !important;
    color: var(--ink) !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stFormSubmitButton > button[kind="secondary"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    background: #F8FAFC !important;
    border-color: #94A3B8 !important;
}

/* Expanders */
details[data-testid="stExpander"],
div[data-testid="stExpander"] details {
    background: #F8FAFC !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    overflow: hidden;
}
details[data-testid="stExpander"] summary,
div[data-testid="stExpander"] details summary {
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: var(--ink) !important;
}

/* Rounded Images */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--border);
    object-fit: cover;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    vertical-align: middle;
    white-space: nowrap;
}
.badge-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
}
.badge-role { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
.badge-admin { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.badge-status-pending { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.badge-status-pending .badge-dot { background: #F59E0B; }
.badge-status-approved { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.badge-status-approved .badge-dot { background: #10B981; }
.badge-status-available { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.badge-status-available .badge-dot { background: #10B981; }
.badge-status-rejected { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.badge-status-rejected .badge-dot { background: #EF4444; }
.badge-status-returned { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
.badge-status-returned .badge-dot { background: #4F46E5; }
.badge-status-open { background: #F0F9FF; color: #0369A1; border: 1px solid #BAE6FD; }
.badge-status-open .badge-dot { background: #0EA5E9; }

/* Section Heading */
.section-head {
    margin: 0.2rem 0 0.85rem 0;
}
.section-head h2 {
    margin: 0;
    font-size: 1.32rem;
    font-weight: 800;
    color: var(--ink);
}
.section-head p {
    margin: 0.2rem 0 0 0;
    font-size: 0.87rem;
    color: var(--ink-muted);
}

/* Info / Privacy / Pickup Callouts */
.privacy-note {
    display: flex;
    gap: 0.65rem;
    align-items: flex-start;
    background: linear-gradient(135deg, #F0F9FF 0%, #EEF2FF 100%);
    border: 1px solid #C7D2FE;
    border-radius: 13px;
    padding: 0.8rem 1rem;
    font-size: 0.84rem;
    color: #1E3A8A;
    margin-bottom: 0.9rem;
    line-height: 1.48;
}
.privacy-icon {
    flex-shrink: 0;
    margin-top: 0.1rem;
}
.pickup-box {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
    border: 1px solid #6EE7B7;
    border-left: 4px solid #059669;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    color: #065F46;
    margin-top: 0.6rem;
    font-size: 0.88rem;
    line-height: 1.5;
}

/* Tips Side Card */
.guide-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.2rem 1.25rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.9rem;
}
.guide-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.95rem;
    color: var(--ink);
    margin: 0 0 0.7rem 0;
}
.guide-step {
    display: flex;
    gap: 0.65rem;
    align-items: flex-start;
    margin-bottom: 0.65rem;
    font-size: 0.83rem;
    color: var(--ink-secondary);
    line-height: 1.42;
}
.guide-step:last-child {
    margin-bottom: 0;
}
.step-num {
    width: 22px;
    height: 22px;
    border-radius: 7px;
    background: var(--brand-soft);
    color: var(--brand);
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.72rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.08rem;
}

/* Auth Demo Cards */
.demo-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.6rem;
    margin-top: 0.55rem;
}
.demo-acct {
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.68rem 0.78rem;
}
.demo-acct-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.25rem;
}
.demo-acct-name {
    font-weight: 700;
    font-size: 0.79rem;
    color: var(--ink);
}
.demo-cred {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--ink-secondary);
    display: block;
    line-height: 1.45;
    word-break: break-all;
}

/* Sample Showcase Strip on Auth */
.showcase-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem;
    margin-top: 0.55rem;
}
.showcase-tile {
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    text-align: center;
}
.showcase-tile img {
    width: 100%;
    height: 76px;
    object-fit: cover;
    display: block;
}
.showcase-tile span {
    display: block;
    padding: 0.28rem 0.35rem;
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--ink-secondary);
}

/* How-it-works 3-column strip */
.how-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin-top: 1.15rem;
}
.how-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    box-shadow: var(--shadow-sm);
}
.how-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.6rem;
    font-size: 1rem;
    font-weight: 800;
}
.how-card h4 {
    margin: 0 0 0.25rem 0;
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink);
}
.how-card p {
    margin: 0;
    font-size: 0.8rem;
    color: var(--ink-muted);
    line-height: 1.45;
}

/* Match Score Visual Bar */
.match-header-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.55rem;
}
.rank-pill {
    display: inline-flex;
    align-items: center;
    background: linear-gradient(135deg, #0F172A 0%, #334155 100%);
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-right: 0.45rem;
}
.rank-pill-top {
    background: linear-gradient(135deg, #2A43E8 0%, #0EA5E9 100%);
}
.score-wrap {
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.65rem 0.85rem;
    margin: 0.5rem 0 0.75rem 0;
}
.score-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.38rem;
}
.score-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--ink);
}
.score-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #E2E8F0;
    overflow: hidden;
}
.score-fill-high {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #059669 0%, #10B981 100%);
}
.score-fill-medium {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #D97706 0%, #F59E0B 100%);
}
.score-fill-low {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #64748B 0%, #94A3B8 100%);
}
.conf-chip {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
}
.conf-high { background: #DCFCE7; color: #166534; }
.conf-medium { background: #FEF3C7; color: #92400E; }
.conf-low { background: #F1F5F9; color: #475569; }

/* Meta pills (location, date) */
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.45rem 0 0.6rem 0;
}
.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    color: #334155;
    padding: 0.22rem 0.6rem;
    border-radius: 8px;
    font-size: 0.76rem;
    font-weight: 500;
}

/* Admin KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.15rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 0.95rem 1rem 0.85rem 1rem;
    box-shadow: var(--shadow-sm);
    position: relative;
    overflow: hidden;
}
.kpi-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3.5px;
}
.kpi-label {
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
    margin-bottom: 0.35rem;
}
.kpi-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    color: var(--ink);
    line-height: 1.05;
}
.kpi-sub {
    font-size: 0.7rem;
    color: var(--ink-muted);
    margin-top: 0.28rem;
}

/* Empty States */
.empty-state {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 16px;
    padding: 2rem 1.5rem;
    text-align: center;
    margin: 0.5rem 0;
}
.empty-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    color: var(--ink);
    margin: 0.55rem 0 0.22rem 0;
}
.empty-desc {
    font-size: 0.85rem;
    color: var(--ink-muted);
    max-width: 440px;
    margin: 0 auto;
    line-height: 1.45;
}

/* Chat Bubbles */
.chat-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    padding: 0.5rem 0.25rem 0.85rem 0.25rem;
}
.msg-row {
    display: flex;
    flex-direction: column;
}
.msg-row-me { align-items: flex-end; }
.msg-row-other { align-items: flex-start; }
.msg-bubble {
    max-width: 78%;
    border-radius: 16px;
    padding: 0.72rem 1rem;
    box-shadow: var(--shadow-sm);
}
.msg-me {
    background: linear-gradient(135deg, #2A43E8 0%, #3F5BF6 100%);
    color: #FFFFFF;
    border-bottom-right-radius: 5px;
}
.msg-other {
    background: #F8FAFC;
    border: 1px solid var(--border);
    color: var(--ink);
    border-bottom-left-radius: 5px;
}
.msg-meta {
    font-size: 0.7rem;
    margin-bottom: 0.28rem;
    opacity: 0.82;
    font-weight: 600;
}
.msg-body {
    font-size: 0.9rem;
    line-height: 1.48;
    white-space: pre-wrap;
}

/* Item description block inside browse card */
.card-desc {
    font-size: 0.86rem;
    color: var(--ink-secondary);
    line-height: 1.48;
    margin: 0.25rem 0 0.7rem 0;
}

/* Responsive tweaks */
@media (max-width: 980px) {
    .kpi-grid { grid-template-columns: repeat(3, 1fr); }
    .how-grid { grid-template-columns: 1fr; }
    .demo-grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .hero-shell { padding: 1.3rem 1.25rem; }
    .hero-shell h1 { font-size: 1.5rem; }
    .msg-bubble { max-width: 92%; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SHIELD_SVG = (
    '<svg class="privacy-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="#2A43E8" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)

BRAND_LOGO_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>'
    '<path d="M11 8v6M8 11h6" opacity="0.65"/></svg>'
)


@st.cache_resource
def bootstrap_app() -> bool:
    """Initialize SQLite schema and seed demo data once per process."""
    init_db()
    seed_database()
    return True


bootstrap_app()


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _initials(name: str) -> str:
    parts = [p for p in str(name or "").replace(".", " ").split() if p]
    if not parts:
        return "U"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _fmt_ts(ts: Optional[str]) -> str:
    if not ts:
        return "—"
    return str(ts)[:19].replace("T", " ")


def _status_badge(status: str) -> str:
    cls_map = {
        "pending": "badge-status-pending",
        "claim_pending": "badge-status-pending",
        "approved": "badge-status-approved",
        "claim_approved": "badge-status-approved",
        "available": "badge-status-available",
        "rejected": "badge-status-rejected",
        "returned": "badge-status-returned",
        "open": "badge-status-open",
        "closed": "badge-status-returned",
    }
    css = cls_map.get(status, "badge-role")
    label = status.replace("_", " ").upper()
    return f'<span class="badge {css}"><span class="badge-dot"></span>{_esc(label)}</span>'


def _load_image_path(photo_filename: str) -> Optional[Path]:
    try:
        p = resolve_safe_photo_path(photo_filename, get_uploads_dir())
        return p if p.exists() else None
    except ValueError:
        return None


@st.cache_data
def _load_sample_preview_uris() -> List[Dict[str, str]]:
    """Load up to 3 static sample thumbnails as data URIs for the sign-in showcase."""
    sample_dir = Path(__file__).resolve().parent / "assets" / "sample_photos"
    picks = [
        ("water_bottle.png", "Water Bottle"),
        ("earbuds_case.png", "Earbuds Case"),
        ("black_backpack.png", "Backpack"),
    ]
    out: List[Dict[str, str]] = []
    for fname, label in picks:
        fp = sample_dir / fname
        if fp.exists():
            try:
                b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                out.append({"label": label, "uri": f"data:image/png;base64,{b64}"})
            except OSError:
                continue
    return out


def _current_user() -> Optional[Dict[str, Any]]:
    uid = st.session_state.get("user_id")
    if not uid:
        return None
    user = get_user_by_id(int(uid))
    if user is None:
        st.session_state.pop("user_id", None)
    return user


def _section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="section-head"><h2>{_esc(title)}</h2><p>{_esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def _empty_state(icon: str, title: str, desc: str) -> None:
    st.markdown(
        f'<div class="empty-state">'
        f'<div style="font-size:1.75rem;line-height:1;">{_esc(icon)}</div>'
        f'<div class="empty-title">{_esc(title)}</div>'
        f'<div class="empty-desc">{_esc(desc)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _engine_badge_html(mode: str, model_name: str, is_fallback: bool = False) -> str:
    """Explicitly label whether output came from local AI, live OpenAI, or heuristic fallback."""
    if mode == "local_siglip2" and not is_fallback:
        return (
            f'<span class="badge badge-status-approved">'
            f'<span class="badge-dot"></span>LOCAL AI • {_esc(model_name)}</span>'
        )
    if mode == "openai_live" and not is_fallback:
        return (
            f'<span class="badge badge-status-open">'
            f'<span class="badge-dot"></span>LIVE OPENAI • {_esc(model_name)}</span>'
        )
    return (
        f'<span class="badge badge-status-pending">'
        f'<span class="badge-dot"></span>OFFLINE FALLBACK • {_esc(model_name)}</span>'
    )


def _render_hero(
    eyebrow: str,
    title: str,
    subtitle: str,
    variant: str = "member",
    stats: Optional[List[tuple[str, str]]] = None,
) -> None:
    local_status = get_local_ai_status()
    live_openai = is_live_openai_configured()
    if local_status.available:
        mode_pill = (
            f'<span class="hero-mode-pill hero-mode-live">'
            f'<span class="pulse-dot pulse-live"></span>'
            f'LOCAL AI READY • {_esc(local_status.model_name.split("/")[-1])}</span>'
        )
    elif live_openai:
        mode_pill = (
            f'<span class="hero-mode-pill hero-mode-live">'
            f'<span class="pulse-dot pulse-live"></span>'
            f'LIVE OPENAI • {_esc(get_openai_model())}</span>'
        )
    else:
        mode_pill = (
            '<span class="hero-mode-pill hero-mode-offline">'
            '<span class="pulse-dot pulse-offline"></span>'
            'OFFLINE FALLBACK MODE</span>'
        )

    stats_html = ""
    if stats:
        pills = "".join(
            f'<div class="hero-stat-pill">'
            f'<div class="hero-stat-num">{_esc(num)}</div>'
            f'<div class="hero-stat-txt">{_esc(lbl)}</div></div>'
            for num, lbl in stats
        )
        stats_html = f'<div class="hero-stats">{pills}</div>'

    cls = "hero-admin" if variant == "admin" else "hero-member"
    st.markdown(
        f'<div class="hero-shell {cls}">'
        f'<div class="hero-top-row">'
        f'<span class="hero-eyebrow">{_esc(eyebrow)}</span>'
        f'{mode_pill}'
        f'</div>'
        f'<h1>{_esc(title)}</h1>'
        f'<p>{subtitle}</p>'
        f'{stats_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_mode_banner() -> None:
    local_status = get_local_ai_status()
    if local_status.available:
        return
    if not is_live_openai_configured():
        st.markdown(
            f'<div class="offline-bar">'
            f'<span style="font-size:1.05rem;">⚡</span>'
            f'<div><strong>OFFLINE FALLBACK MODE (No AI Model Active):</strong> '
            f'{_esc(local_status.reason)} Searches and matches use a clearly labeled '
            f'<strong>text, location, and date heuristic fallback</strong> — never presented as AI output. '
            f'To enable free local SigLIP 2 AI (no API key needed), install '
            f'<code>requirements-local-ai.txt</code> (see README).</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _msg_bubble_html(msg: Dict[str, Any], current_user_id: int) -> str:
    is_me = int(msg["sender_id"]) == current_user_id
    row_cls = "msg-row-me" if is_me else "msg-row-other"
    bub_cls = "msg-me" if is_me else "msg-other"
    role_tag = msg["sender_role"].upper()
    ts = _fmt_ts(msg["created_at"])
    sender = "You" if is_me else msg["sender_name"]
    return (
        f'<div class="msg-row {row_cls}">'
        f'<div class="msg-bubble {bub_cls}">'
        f'<div class="msg-meta">{_esc(sender)} · {_esc(role_tag)} · {_esc(ts)} UTC</div>'
        f'<div class="msg-body">{_esc(msg["body"])}</div>'
        f'</div></div>'
    )


# ---------------------------------------------------------------------------
# Authentication Screen
# ---------------------------------------------------------------------------

def render_auth_screen() -> None:
    _render_hero(
        eyebrow="Campus Recovery Hub",
        title="AI Campus Lost-and-Found",
        subtitle=(
            "A privacy-first portal for students, staff, and campus safety. "
            "Report lost or found items, review AI-suggested matches, and complete "
            "human-verified returns effortlessly."
        ),
        variant="member",
    )
    _render_mode_banner()

    col_left, col_right = st.columns([1.08, 0.92], gap="large")

    with col_left:
        tab_login, tab_register = st.tabs(["Sign In", "Create Account"])
        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                st.markdown(
                    '<div style="margin-bottom:0.65rem;">'
                    '<div class="brand-font" style="font-size:1.18rem;font-weight:800;color:#0F172A;">Welcome back</div>'
                    '<div style="font-size:0.84rem;color:#64748B;">Sign in with your campus email to access reports, matches, and private messages.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                email = st.text_input("Campus Email", placeholder="student@campus.edu")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
            if submitted:
                try:
                    user = authenticate_user(email, password)
                    st.session_state["user_id"] = user["id"]
                    st.success(f"Welcome back, {user['full_name']}!")
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))

        with tab_register:
            with st.form("register_form", clear_on_submit=True):
                st.markdown(
                    '<div style="margin-bottom:0.65rem;">'
                    '<div class="brand-font" style="font-size:1.18rem;font-weight:800;color:#0F172A;">Join Campus Portal</div>'
                    '<div style="font-size:0.84rem;color:#64748B;">Students and staff can register below. Admin accounts are provisioned separately.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                full_name = st.text_input("Full Name", placeholder="Jordan Taylor")
                reg_email = st.text_input("Campus Email", placeholder="name@campus.edu")
                reg_role = st.selectbox("Campus Role", ["student", "staff"], format_func=str.title)
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    reg_pw = st.text_input("Password (8+ chars)", type="password")
                with c_p2:
                    reg_pw2 = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("Create Account", type="primary", width="stretch")
            if reg_submit:
                if reg_pw != reg_pw2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = register_user(full_name, reg_email, reg_pw, role=reg_role)
                        st.session_state["user_id"] = user["id"]
                        st.success("Account created! Signing you in...")
                        st.rerun()
                    except (ServiceError, AuthorizationError, ValueError) as exc:
                        st.error(str(exc))

    with col_right:
        previews = _load_sample_preview_uris()
        preview_html = ""
        if previews:
            tiles = "".join(
                f'<div class="showcase-tile">'
                f'<img src="{p["uri"]}" alt="{_esc(p["label"])}"/>'
                f'<span>{_esc(p["label"])}</span></div>'
                for p in previews
            )
            preview_html = f'<div class="showcase-grid">{tiles}</div>'

        st.markdown(
            f'<div class="guide-card">'
            f'<div class="guide-title">Try a Demo Account</div>'
            f'<div style="font-size:0.8rem;color:#64748B;margin-bottom:0.35rem;">'
            f'Pre-seeded with 6 sample found items and 2 demo lost reports (match &amp; no-match).'
            f'</div>'
            f'<div class="demo-grid">'
            f'<div class="demo-acct">'
            f'<div class="demo-acct-top"><span class="demo-acct-name">Alex Rivera</span>'
            f'<span class="badge badge-role">STUDENT</span></div>'
            f'<span class="demo-cred">student@campus.edu</span>'
            f'<span class="demo-cred">StudentPass123!</span></div>'
            f'<div class="demo-acct">'
            f'<div class="demo-acct-top"><span class="demo-acct-name">Maya Patel</span>'
            f'<span class="badge badge-role">STUDENT</span></div>'
            f'<span class="demo-cred">maya@campus.edu</span>'
            f'<span class="demo-cred">MayaPass123!</span></div>'
            f'<div class="demo-acct">'
            f'<div class="demo-acct-top"><span class="demo-acct-name">Prof. Jordan Lee</span>'
            f'<span class="badge badge-status-open">STAFF</span></div>'
            f'<span class="demo-cred">staff@campus.edu</span>'
            f'<span class="demo-cred">StaffPass123!</span></div>'
            f'<div class="demo-acct">'
            f'<div class="demo-acct-top"><span class="demo-acct-name">Casey Morgan</span>'
            f'<span class="badge badge-admin">ADMIN</span></div>'
            f'<span class="demo-cred">admin@campus.edu</span>'
            f'<span class="demo-cred">AdminPass123!</span></div>'
            f'</div>'
            f'{preview_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="privacy-note">'
            f'{SHIELD_SVG}'
            f'<div><strong>Built-in Privacy &amp; Safety</strong><br/>'
            f'• Salted PBKDF2-SHA256 password hashing &amp; EXIF-stripped photo uploads.<br/>'
            f'• Secret proofs, messages &amp; contact info are <strong>never</strong> sent to AI models.<br/>'
            f'• Every claim requires human admin verification before pickup.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="how-grid">'
        '<div class="how-card">'
        '<div class="how-icon" style="background:#EEF2FF;color:#2A43E8;">1</div>'
        '<h4>Report Lost or Found</h4>'
        '<p>Submit a quick description with private ownership proof, or upload a photo of an item you discovered on campus.</p>'
        '</div>'
        '<div class="how-card">'
        '<div class="how-icon" style="background:#E0F2FE;color:#0284C7;">2</div>'
        '<h4>AI Matches Privately</h4>'
        '<p>Only sanitized public descriptions and photos are ranked for likely matches — private details never leave the server.</p>'
        '</div>'
        '<div class="how-card">'
        '<div class="how-icon" style="background:#ECFDF5;color:#059669;">3</div>'
        '<h4>Human Admin Verifies</h4>'
        '<p>A campus admin compares ownership proof, approves the claim, issues private pickup instructions, and logs the return.</p>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Reusable Student/Staff Workflows
# ---------------------------------------------------------------------------

def _render_lost_form(user: Dict[str, Any]) -> None:
    _section_header(
        "I lost an item",
        "Describe what went missing and include a private detail only you and the admin will see.",
    )
    col_form, col_side = st.columns([1.45, 0.8], gap="large")

    with col_form:
        with st.form("lost_item_form", clear_on_submit=True):
            c1, c2 = st.columns([2, 1])
            with c1:
                item_name = st.text_input("Item name*", placeholder="e.g., Navy Blue Water Bottle")
            with c2:
                date_lost = st.date_input("Date lost*", value=date.today(), max_value=date.today())
            last_seen_location = st.text_input(
                "Last-seen location*",
                placeholder="e.g., Main Library 2nd Floor Study Tables",
            )
            description = st.text_area(
                "Public description* (color, material, general appearance)",
                placeholder="Do NOT put emails, phone numbers, or secret identifying marks here.",
                height=105,
            )
            private_detail = st.text_area(
                "Private identifying detail* (ONLY visible to you and Admin)",
                placeholder="e.g., Small engraved initials inside the cap or scratch pattern beneath base.",
                height=90,
            )
            run_now = st.checkbox("Run AI / demo matching immediately after submitting", value=True)
            submit = st.form_submit_button("Submit Lost Item Report", type="primary", width="stretch")

        if submit:
            try:
                report = create_lost_item(
                    actor_user_id=user["id"],
                    item_name=item_name,
                    description=description,
                    last_seen_location=last_seen_location,
                    date_lost=date_lost.isoformat(),
                    private_identifying_detail=private_detail,
                )
                st.success(f"Lost-item report #{report['id']} submitted.")
                if run_now:
                    with st.spinner("Checking available found items for likely matches..."):
                        try:
                            res = run_and_store_matches(user["id"], report["id"])
                            st.session_state["selected_lost_id"] = report["id"]
                            if res["no_likely_matches"]:
                                st.info("Match check complete: **No likely matches.**")
                            else:
                                st.success(
                                    f"Match check complete ({res['mode']}): "
                                    f"found {len(res['matches'])} suggested match(es). Open **AI Matches & Claims** to review!"
                                )
                        except MatchingServiceError as m_exc:
                            st.warning(f"Report saved, but live matching failed: {m_exc}")
            except ServiceError as exc:
                st.error(str(exc))

    with col_side:
        st.markdown(
            f'<div class="privacy-note">'
            f'{SHIELD_SVG}'
            f'<div><strong>Zero-Leak Protection</strong><br/>'
            f'Your private identifying detail is stored strictly for admin verification and is '
            f'<strong>never sent</strong> to the OpenAI model or other users.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="guide-card">'
            '<div class="guide-title">Tips for better matches</div>'
            '<div class="guide-step"><span class="step-num">1</span>'
            '<div>Mention primary <strong>color, size, brand</strong>, or distinct material in the public description.</div></div>'
            '<div class="guide-step"><span class="step-num">2</span>'
            '<div>Save unique <strong>engravings, stickers, or serial hints</strong> strictly for the private field.</div></div>'
            '<div class="guide-step"><span class="step-num">3</span>'
            '<div>Include the <strong>building or zone</strong> where you last remember seeing the item.</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )


def _render_found_form(user: Dict[str, Any]) -> None:
    _section_header(
        "I found an item",
        "Upload a clear photo and share general details so the owner can locate and claim it safely.",
    )
    col_form, col_side = st.columns([1.45, 0.8], gap="large")

    with col_form:
        with st.form("found_item_form", clear_on_submit=True):
            c1, c2 = st.columns([2, 1])
            with c1:
                item_name = st.text_input("Item name*", placeholder="e.g., Black Canvas Backpack")
            with c2:
                date_found = st.date_input("Date found*", value=date.today(), max_value=date.today())
            general_location = st.text_input(
                "General location found*",
                placeholder="e.g., Student Union Cafeteria (avoid exact personal details)",
            )
            description = st.text_area(
                "Description*",
                placeholder="Describe color, type, and visible condition without revealing secret ownership proofs.",
                height=100,
            )
            optional_message = st.text_area(
                "Optional message (e.g., handed to campus desk; excluded from AI requests)",
                placeholder="Optional helpful note for the admin or owner.",
                height=72,
            )
            uploaded = st.file_uploader(
                "Upload photo* (JPEG, PNG, or WEBP — max 5 MB)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                st.image(uploaded, caption="Preview of uploaded photo", width=260)
            submit = st.form_submit_button("Submit Found Item Report", type="primary", width="stretch")

        if submit:
            if uploaded is None:
                st.error("Please upload a photo of the found item.")
                return
            try:
                found = create_found_item(
                    actor_user_id=user["id"],
                    item_name=item_name,
                    description=description,
                    general_location=general_location,
                    date_found=date_found.isoformat(),
                    photo_bytes=uploaded.getvalue(),
                    photo_filename=uploaded.name,
                    optional_message=optional_message,
                )
                st.success(f"Found-item report #{found['id']} submitted safely! Thank you for helping campus.")
            except (UploadValidationError, ServiceError) as exc:
                st.error(str(exc))

    with col_side:
        st.markdown(
            f'<div class="privacy-note">'
            f'{SHIELD_SVG}'
            f'<div><strong>Automatic Photo Safety</strong><br/>'
            f'Images are validated (JPEG/PNG/WEBP, ≤ 5 MB), re-encoded to strip EXIF/GPS metadata, '
            f'and stored under random UUID filenames.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="guide-card">'
            '<div class="guide-title">Photo guidelines</div>'
            '<div class="guide-step"><span class="step-num">1</span>'
            '<div>Photograph the item in good light against a clean, neutral background.</div></div>'
            '<div class="guide-step"><span class="step-num">2</span>'
            '<div>Avoid showing personal IDs, cards, or secret inside contents in the photo.</div></div>'
            '<div class="guide-step"><span class="step-num">3</span>'
            '<div>Note where you dropped it off in the optional note — excluded from AI requests.</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )


def _render_claim_form(
    user: Dict[str, Any],
    found_item_id: int,
    found_item_name: str,
    my_lost_items: List[Dict[str, Any]],
    key_prefix: str,
) -> None:
    lost_options = [None] + [item["id"] for item in my_lost_items]
    lost_labels = {None: "None (claim directly)"} | {
        item["id"]: f"#{item['id']} — {item['item_name']}" for item in my_lost_items
    }
    with st.form(f"{key_prefix}_claim_form_{found_item_id}", clear_on_submit=True):
        st.caption(f"Submitting a claim for **{found_item_name}** — always reviewed by a human admin.")
        linked_lost_id = st.selectbox(
            "Link to one of my lost reports (optional)",
            options=lost_options,
            format_func=lambda x: lost_labels.get(x, str(x)),
            key=f"{key_prefix}_lost_{found_item_id}",
        )
        detail = st.text_area(
            "Private identifying detail (proof of ownership)*",
            placeholder="Describe a detail not shown in the photo (engraving, contents, sticker, etc.).",
            key=f"{key_prefix}_detail_{found_item_id}",
            height=80,
        )
        note = st.text_input(
            "Optional note for admin",
            key=f"{key_prefix}_note_{found_item_id}",
        )
        go = st.form_submit_button("Submit Pending Claim", type="primary", width="stretch")
    if go:
        try:
            claim = submit_claim(
                actor_user_id=user["id"],
                found_item_id=found_item_id,
                identifying_detail=detail,
                lost_item_id=linked_lost_id,
                claim_message=note,
            )
            st.success(
                f"Claim #{claim['id']} submitted with status **PENDING**. "
                "An administrator will review your private detail and send pickup instructions if approved."
            )
        except (ServiceError, AuthorizationError) as exc:
            st.error(str(exc))


def _render_quick_message_form(
    user: Dict[str, Any],
    found_item_id: int,
    found_item_name: str,
    key_prefix: str,
) -> None:
    with st.form(f"{key_prefix}_msg_form_{found_item_id}", clear_on_submit=True):
        channel = st.radio(
            "Send private message to",
            options=["finder", "admin"],
            format_func=lambda c: "Finder of this item" if c == "finder" else "Campus Admin",
            horizontal=True,
            key=f"{key_prefix}_chan_{found_item_id}",
        )
        subj = st.text_input(
            "Subject",
            value=f"Question about: {found_item_name}"[:150],
            key=f"{key_prefix}_subj_{found_item_id}",
        )
        body = st.text_area(
            "Private message",
            placeholder="Ask about condition or drop-off timing (only you, recipient, and admin can see this).",
            key=f"{key_prefix}_body_{found_item_id}",
            height=75,
        )
        send_it = st.form_submit_button("Send Private Message", width="stretch")
    if send_it:
        try:
            thread = create_message_thread(
                actor_user_id=user["id"],
                channel=channel,
                subject=subj,
                initial_body=body,
                found_item_id=found_item_id,
            )
            st.success(f"Private message sent (Thread #{thread['id']}). View replies in **Messages**.")
        except (ServiceError, AuthorizationError) as exc:
            st.error(str(exc))


def _render_matches_and_browse(user: Dict[str, Any]) -> None:
    my_lost = list_my_lost_items(user["id"])
    local_status = get_local_ai_status()
    openai_ready = is_live_openai_configured()

    # --- 1. Direct Multimodal Search (Description or Uploaded Photo) ---
    _section_header(
        "Search Found Items (Text or Photo)",
        "Search unclaimed items using a description, an uploaded photo, or both. No contact details are exposed in results.",
    )
    with st.container(border=True):
        s_col1, s_col2 = st.columns([1.45, 1.0], gap="medium")
        with s_col1:
            q_text = st.text_input(
                "Describe the item you're looking for",
                placeholder="e.g., matte navy blue water bottle with black loop cap near library",
                key="mm_search_text",
            )
            mode_options = ["auto", "local_siglip2", "offline_demo"]
            mode_labels = {
                "auto": "Auto (Local SigLIP 2 AI first, explicit fallback if unavailable)",
                "local_siglip2": "Local SigLIP 2 AI (image + text)",
                "offline_demo": "Offline Heuristic Fallback (text only)",
            }
            s_mode = st.selectbox(
                "Search engine",
                options=mode_options,
                format_func=lambda m: mode_labels[m],
                key="mm_search_mode",
            )
        with s_col2:
            q_photo = st.file_uploader(
                "Or upload a photo of your lost item (optional, JPG/PNG/WEBP ≤ 5 MB)",
                type=["jpg", "jpeg", "png", "webp"],
                key="mm_search_photo",
            )
            if q_photo is not None:
                st.image(q_photo, caption="Search photo preview (EXIF stripped)", width=150)

        run_search = st.button("Search Found Items", type="primary", key="mm_search_btn")

    if run_search:
        if not q_text.strip() and q_photo is None:
            st.warning("Enter a description or upload a photo to search.")
        else:
            with st.spinner("Ranking available found items by similarity..."):
                try:
                    search_out = search_found_items(
                        actor_user_id=user["id"],
                        query_text=q_text,
                        query_image_bytes=q_photo.getvalue() if q_photo is not None else None,
                        query_image_filename=q_photo.name if q_photo is not None else None,
                        preferred_mode=s_mode,
                        top_k=6,
                        min_score=10,
                    )
                    st.session_state["last_mm_search"] = search_out
                except (UploadValidationError, ServiceError) as exc:
                    st.error(str(exc))

    last_search = st.session_state.get("last_mm_search")
    if last_search:
        st.markdown(
            f'<div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.5rem;margin:0.35rem 0;">'
            f'{_engine_badge_html(last_search["mode"], last_search["model_name"], last_search["is_fallback"])}'
            f'<span class="meta-pill">Modality: {_esc(last_search["query_modality"].upper())}</span>'
            f'<span class="meta-pill">Results: {len(last_search["results"])}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if last_search["is_fallback"] and last_search["fallback_reason"]:
            st.warning(f"**Fallback Notice (Not AI output):** {last_search['fallback_reason']}")
        st.caption(f"ℹ️ {last_search['disclaimer']}")

        if not last_search["results"]:
            _empty_state(
                "🔍",
                "No similar items found",
                "Try a broader description, upload a clear photo (with local SigLIP 2 enabled), or check back later.",
            )
        else:
            for rank_idx, r in enumerate(last_search["results"], start=1):
                with st.container(border=True):
                    c_img, c_info = st.columns([0.9, 2.6], gap="medium")
                    with c_img:
                        p = _load_image_path(r["photo_filename"])
                        if p:
                            st.image(str(p), width="stretch")
                        else:
                            st.caption("Photo unavailable")
                    with c_info:
                        score_val = max(0, min(100, int(r["score"])))
                        conf = str(r["confidence"]).lower()
                        fill_cls = (
                            "score-fill-high" if conf == "high"
                            else "score-fill-medium" if conf == "medium"
                            else "score-fill-low"
                        )
                        conf_cls = f"conf-chip conf-{conf}" if conf in ("high", "medium", "low") else "conf-chip conf-low"
                        rank_cls = "rank-pill rank-pill-top" if rank_idx == 1 else "rank-pill"
                        st.markdown(
                            f'<div class="match-header-row">'
                            f'<div><span class="{rank_cls}">RESULT #{rank_idx}</span>'
                            f'<span class="brand-font" style="font-size:1.08rem;font-weight:800;color:#0F172A;">'
                            f'{_esc(r["item_name"])}</span></div>'
                            f'{_status_badge(r["status"])}</div>'
                            f'<div class="score-wrap">'
                            f'<div class="score-top">'
                            f'<span class="score-val">{score_val} / 100 similarity</span>'
                            f'<span class="{conf_cls}">{_esc(conf.upper())} CONFIDENCE</span></div>'
                            f'<div class="score-track"><div class="{fill_cls}" style="width:{score_val}%;"></div></div>'
                            f'</div>'
                            f'<div class="meta-row">'
                            f'<span class="meta-pill">📍 {_esc(r["general_location"])}</span>'
                            f'<span class="meta-pill">📅 {_esc(r["date_found"])}</span>'
                            f'</div>'
                            f'<div class="card-desc">{_esc(r["description"])}<br/>'
                            f'<strong>Match basis:</strong> {_esc(r["reason"])}</div>',
                            unsafe_allow_html=True,
                        )
                        if r["status"] == "available":
                            e1, e2 = st.columns(2)
                            with e1:
                                with st.expander("Submit a Claim"):
                                    _render_claim_form(
                                        user,
                                        int(r["found_item_id"]),
                                        r["item_name"],
                                        my_lost,
                                        key_prefix="mmsearch",
                                    )
                            with e2:
                                with st.expander("Message Finder / Admin"):
                                    _render_quick_message_form(
                                        user,
                                        int(r["found_item_id"]),
                                        r["item_name"],
                                        key_prefix="mmsearchmsg",
                                    )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    # --- 2. Match Against One of My Lost Reports ---
    _section_header(
        "AI-Suggested Matches for My Lost Reports",
        "Select one of your lost reports to run and save ranked match suggestions. Human admin approval is always required.",
    )

    if not my_lost:
        _empty_state(
            "🔎",
            "No lost reports yet",
            "Submit a report under 'I lost an item' to unlock ranked AI match suggestions.",
        )
    else:
        default_idx = 0
        preferred = st.session_state.get("selected_lost_id")
        if preferred is not None:
            for idx, item in enumerate(my_lost):
                if item["id"] == preferred:
                    default_idx = idx
                    break

        c_sel, c_eng, c_btn = st.columns([1.8, 1.1, 0.95], gap="medium")
        with c_sel:
            selected_lost = st.selectbox(
                "Select one of your lost-item reports",
                options=my_lost,
                index=default_idx,
                format_func=lambda x: f"#{x['id']} — {x['item_name']} ({x['date_lost']} • {x['status']})",
            )
        st.session_state["selected_lost_id"] = selected_lost["id"]

        run_mode_opts = ["auto", "local_siglip2", "offline_demo"]
        if openai_ready:
            run_mode_opts.append("openai_live")
        run_mode_lbls = {
            "auto": "Auto (Free Local AI)",
            "local_siglip2": "Local SigLIP 2 AI",
            "offline_demo": "Offline Fallback",
            "openai_live": "OpenAI Live (Optional)",
        }
        with c_eng:
            chosen_engine = st.selectbox(
                "Matching engine",
                options=run_mode_opts,
                format_func=lambda m: run_mode_lbls[m],
                key="lost_match_engine",
            )
        with c_btn:
            st.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
            if st.button("Run Matching", type="primary", width="stretch"):
                with st.spinner("Comparing your lost description against available found items..."):
                    try:
                        run_and_store_matches(
                            user["id"],
                            selected_lost["id"],
                            preferred_mode=chosen_engine,
                        )
                        st.rerun()
                    except MatchingServiceError as exc:
                        st.error(f"Matching error: {exc}")

        if local_status.available:
            st.caption(
                f"Local SigLIP 2 ready (`{local_status.model_name}` on `{local_status.device}`) — free, private, no API key needed."
            )
        elif openai_ready:
            st.caption(
                f"Local SigLIP 2 not installed yet. Optional OpenAI Responses API (`{get_openai_model()}`) is available."
            )
        else:
            st.caption(
                "Local SigLIP 2 not installed yet — auto mode uses the clearly labeled **offline heuristic fallback**."
            )

        latest = get_latest_matches(user["id"], selected_lost["id"])
        if latest is None:
            _empty_state(
                "✨",
                "Ready to run matching",
                "Click 'Run Matching' above to compare this lost report against all available campus found items.",
            )
        else:
            st.markdown(
                f'<div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.5rem;margin:0.35rem 0;">'
                f'{_engine_badge_html(latest["mode"], latest["model_name"], latest["is_fallback"])}'
                f'<span class="meta-pill">🕒 {_esc(_fmt_ts(latest["created_at"]))} UTC</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if latest["is_fallback"] and latest["fallback_reason"]:
                st.warning(f"**Fallback Notice (Not AI output):** {latest['fallback_reason']}")
            st.caption(f"ℹ️ {latest.get('disclaimer', SCORE_DISCLAIMER)}")

            if latest["no_likely_matches"] or not latest["matches"]:
                st.warning(
                    "**No likely matches.** Try updating your description or check back after new items are turned in."
                )
            else:
                st.success(latest["summary"])
                for m in latest["matches"]:
                    with st.container(border=True):
                        col_img, col_info = st.columns([1.0, 2.55], gap="medium")
                        with col_img:
                            p = _load_image_path(m["photo_filename"])
                            if p:
                                st.image(str(p), width="stretch")
                            else:
                                st.caption("Photo unavailable")
                        with col_info:
                            rank_num = int(m["rank"])
                            rank_cls = "rank-pill rank-pill-top" if rank_num == 1 else "rank-pill"
                            rank_txt = "RANK #1 • TOP MATCH" if rank_num == 1 else f"RANK #{rank_num}"
                            score_val = max(0, min(100, int(round(float(m["score"])))))
                            conf = str(m["confidence"]).lower()
                            if conf == "high":
                                fill_cls, conf_cls = "score-fill-high", "conf-chip conf-high"
                            elif conf == "medium":
                                fill_cls, conf_cls = "score-fill-medium", "conf-chip conf-medium"
                            else:
                                fill_cls, conf_cls = "score-fill-low", "conf-chip conf-low"

                            st.markdown(
                                f'<div class="match-header-row">'
                                f'<div><span class="{rank_cls}">{rank_txt}</span>'
                                f'<span class="brand-font" style="font-size:1.18rem;font-weight:800;color:#0F172A;">'
                                f'{_esc(m["item_name"])}</span></div>'
                                f'{_status_badge(m["status"])}'
                                f'</div>'
                                f'<div class="score-wrap">'
                                f'<div class="score-top">'
                                f'<span class="score-val">{score_val} / 100 similarity</span>'
                                f'<span class="{conf_cls}">{_esc(conf.upper())} CONFIDENCE</span>'
                                f'</div>'
                                f'<div class="score-track">'
                                f'<div class="{fill_cls}" style="width:{score_val}%;"></div>'
                                f'</div></div>'
                                f'<div class="meta-row">'
                                f'<span class="meta-pill">📍 {_esc(m["general_location"])}</span>'
                                f'<span class="meta-pill">📅 {_esc(m["date_found"])}</span>'
                                f'</div>'
                                f'<div class="card-desc"><strong>Why it matched:</strong> {_esc(m["reason"])}</div>',
                                unsafe_allow_html=True,
                            )
                            if m["status"] == "available":
                                exp_claim, exp_msg = st.columns(2)
                                with exp_claim:
                                    with st.expander("Submit a Claim"):
                                        _render_claim_form(
                                            user,
                                            int(m["found_item_id"]),
                                            m["item_name"],
                                            my_lost,
                                            key_prefix=f"match_{selected_lost['id']}",
                                        )
                                with exp_msg:
                                    with st.expander("Message Finder / Admin"):
                                        _render_quick_message_form(
                                            user,
                                            int(m["found_item_id"]),
                                            m["item_name"],
                                            key_prefix=f"matchmsg_{selected_lost['id']}",
                                        )
                            else:
                                st.caption("This item already has an active approved claim or has been returned.")

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
    _section_header(
        "Browse Available Found Items",
        "Search all unclaimed campus items turned in by students and staff.",
    )
    c_search, c_count = st.columns([3, 1], gap="medium")
    with c_search:
        search = st.text_input(
            "Filter found items by name or location",
            placeholder="Search by item, color, or building (e.g., library, glasses, backpack)...",
            label_visibility="collapsed",
        )
    found_items = list_found_items_public(user["id"], include_returned=False)
    if search.strip():
        q = search.strip().lower()
        found_items = [
            f for f in found_items
            if q in f["item_name"].lower()
            or q in f["description"].lower()
            or q in f["general_location"].lower()
        ]
    with c_count:
        st.markdown(
            f'<div style="text-align:right;padding-top:0.5rem;font-size:0.84rem;color:#64748B;font-weight:600;">'
            f'Showing <span style="color:#0F172A;font-weight:800;">{len(found_items)}</span> item(s)</div>',
            unsafe_allow_html=True,
        )

    if not found_items:
        _empty_state(
            "📦",
            "No matching found items",
            "Try clearing your search filter or check back once more items are turned in.",
        )
    else:
        for row_start in range(0, len(found_items), 3):
            cols = st.columns(3, gap="medium")
            for idx, item in enumerate(found_items[row_start:row_start + 3]):
                with cols[idx]:
                    with st.container(border=True):
                        p = _load_image_path(item["photo_filename"])
                        if p:
                            st.image(str(p), width="stretch")
                        st.markdown(
                            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;margin-top:0.35rem;">'
                            f'<span class="brand-font" style="font-weight:800;font-size:0.98rem;color:#0F172A;line-height:1.25;">'
                            f'{_esc(item["item_name"])}</span>'
                            f'{_status_badge(item["status"])}</div>'
                            f'<div class="meta-row">'
                            f'<span class="meta-pill">📍 {_esc(item["general_location"])}</span>'
                            f'<span class="meta-pill">📅 {_esc(item["date_found"])}</span>'
                            f'</div>'
                            f'<div class="card-desc">{_esc(item["description"])}</div>',
                            unsafe_allow_html=True,
                        )
                        if item["status"] == "available":
                            with st.expander("Claim Item"):
                                _render_claim_form(
                                    user, int(item["id"]), item["item_name"], my_lost, key_prefix="browse"
                                )
                            with st.expander("Message Finder / Admin"):
                                _render_quick_message_form(
                                    user, int(item["id"]), item["item_name"], key_prefix="browsemsg"
                                )


def _render_my_reports_and_claims(user: Dict[str, Any]) -> None:
    _section_header(
        "My Reports & Claims",
        "Track status updates, admin decisions, private pickup instructions, and items you turned in.",
    )
    sub_claims, sub_lost, sub_found = st.tabs(["My Claims", "My Lost Reports", "My Found Reports"])

    with sub_claims:
        claims = list_my_claims(user["id"])
        if not claims:
            _empty_state(
                "📝",
                "No claims submitted yet",
                "When you find a likely match under 'AI Matches & Claims', submit a claim with private ownership proof.",
            )
        for c in claims:
            with st.container(border=True):
                c1, c2 = st.columns([1, 2.8], gap="medium")
                with c1:
                    p = _load_image_path(c["photo_filename"])
                    if p:
                        st.image(str(p), width="stretch")
                with c2:
                    st.markdown(
                        f'<div class="match-header-row">'
                        f'<span class="brand-font" style="font-size:1.08rem;font-weight:800;color:#0F172A;">'
                        f'Claim #{c["id"]} — {_esc(c["found_item_name"])}</span>'
                        f'{_status_badge(c["status"])}</div>'
                        f'<div class="meta-row">'
                        f'<span class="meta-pill">📍 {_esc(c["found_location"])}</span>'
                        f'<span class="meta-pill">🕒 {_esc(_fmt_ts(c["created_at"]))} UTC</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.write(f"**Your private identifying detail:** {c['identifying_detail']}")
                    if c["claim_message"]:
                        st.write(f"**Your note:** {c['claim_message']}")
                    if c["decision_reason"]:
                        st.write(
                            f"**Admin decision:** `{c['status'].upper()}` by **{c['decided_by_admin_name'] or 'Admin'}** "
                            f"on `{_fmt_ts(c['decided_at'])} UTC`  \n"
                            f"**Reason:** {c['decision_reason']}"
                        )
                    if c["pickup_instructions"] and c["status"] in ("approved", "returned"):
                        st.markdown(
                            f'<div class="pickup-box"><strong>Private Pickup Instructions</strong><br/>'
                            f'{_esc(c["pickup_instructions"])}</div>',
                            unsafe_allow_html=True,
                        )
                    if c["returned_at"]:
                        st.info(
                            f"Marked **RETURNED** by **{c['returned_by_admin_name'] or 'Admin'}** "
                            f"at `{_fmt_ts(c['returned_at'])} UTC` — {c['return_notes']}"
                        )

    with sub_lost:
        lost_items = list_my_lost_items(user["id"])
        if not lost_items:
            _empty_state(
                "🎒",
                "No lost-item reports",
                "Use 'I lost an item' whenever something goes missing on campus.",
            )
        for l in lost_items:
            with st.container(border=True):
                st.markdown(
                    f'<div class="match-header-row">'
                    f'<span class="brand-font" style="font-size:1.05rem;font-weight:800;color:#0F172A;">'
                    f'Lost Report #{l["id"]} — {_esc(l["item_name"])}</span>'
                    f'{_status_badge(l["status"])}</div>'
                    f'<div class="meta-row">'
                    f'<span class="meta-pill">📍 {_esc(l["last_seen_location"])}</span>'
                    f'<span class="meta-pill">📅 {_esc(l["date_lost"])}</span>'
                    f'</div>'
                    f'<div class="card-desc">{_esc(l["description"])}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"🔒 Private identifying detail (only you & admin): {l['private_identifying_detail']}")
                with st.expander("Message Admin about this lost report"):
                    with st.form(f"msg_lost_admin_{l['id']}", clear_on_submit=True):
                        body = st.text_area("Message to Admin", key=f"msg_lost_body_{l['id']}", height=70)
                        if st.form_submit_button("Send to Admin", type="primary"):
                            try:
                                create_message_thread(
                                    actor_user_id=user["id"],
                                    channel="admin",
                                    subject=f"Lost Report #{l['id']}: {l['item_name']}"[:150],
                                    initial_body=body,
                                    lost_item_id=int(l["id"]),
                                )
                                st.success("Sent to Admin! View replies in **Messages**.")
                            except (ServiceError, AuthorizationError) as exc:
                                st.error(str(exc))

    with sub_found:
        found_items = list_my_found_items(user["id"])
        if not found_items:
            _empty_state(
                "🤝",
                "No found-item reports yet",
                "Found something on campus? Submit it under 'I found an item' to help reunite it with its owner.",
            )
        for f in found_items:
            with st.container(border=True):
                c1, c2 = st.columns([1, 2.8], gap="medium")
                with c1:
                    p = _load_image_path(f["photo_filename"])
                    if p:
                        st.image(str(p), width="stretch")
                with c2:
                    st.markdown(
                        f'<div class="match-header-row">'
                        f'<span class="brand-font" style="font-size:1.05rem;font-weight:800;color:#0F172A;">'
                        f'Found Report #{f["id"]} — {_esc(f["item_name"])}</span>'
                        f'{_status_badge(f["status"])}</div>'
                        f'<div class="meta-row">'
                        f'<span class="meta-pill">📍 {_esc(f["general_location"])}</span>'
                        f'<span class="meta-pill">📅 {_esc(f["date_found"])}</span>'
                        f'</div>'
                        f'<div class="card-desc">{_esc(f["description"])}</div>',
                        unsafe_allow_html=True,
                    )
                    if f["optional_message"]:
                        st.caption(f"Your note: {f['optional_message']}")
                    if f["returned_at"]:
                        st.info(f"Item returned on {_fmt_ts(f['returned_at'])} UTC.")


def _render_messages_panel(user: Dict[str, Any]) -> None:
    _section_header(
        "Private Messages",
        "Finder threads are visible only to the inquirer, finder, and Admin. Admin threads stay private between participant and Admin.",
    )
    threads = list_accessible_threads(user["id"])
    if not threads:
        _empty_state(
            "💬",
            "No conversations yet",
            "Start a private thread from any found item card or one of your lost-item reports.",
        )
        return

    selected_thread = st.selectbox(
        "Select a conversation",
        options=threads,
        format_func=lambda t: (
            f"Thread #{t['id']} [{t['channel'].upper()}] — {t['subject']} "
            f"({t['message_count']} msg)"
        ),
    )

    try:
        bundle = get_thread_messages(user["id"], int(selected_thread["id"]))
    except (AuthorizationError, NotFoundError) as exc:
        st.error(str(exc))
        return

    th = bundle["thread"]
    with st.container(border=True):
        chan_badge_cls = "badge-status-open" if th["channel"] == "finder" else "badge-admin"
        st.markdown(
            f'<div style="border-bottom:1px solid #E5E9F2;padding-bottom:0.75rem;margin-bottom:0.85rem;'
            f'display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">'
            f'<div><div class="brand-font" style="font-size:1.05rem;font-weight:800;color:#0F172A;">'
            f'{_esc(th["subject"])}</div>'
            f'<div style="font-size:0.78rem;color:#64748B;">Started by <strong>{_esc(th["initiator_name"])}</strong> '
            f'({_esc(th["initiator_role"])})</div></div>'
            f'<span class="badge {chan_badge_cls}">{_esc(th["channel"].upper())} THREAD</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        bubbles_html = "".join(_msg_bubble_html(msg, user["id"]) for msg in bundle["messages"])
        st.markdown(f'<div class="chat-wrap">{bubbles_html}</div>', unsafe_allow_html=True)

        with st.form(f"reply_thread_{th['id']}", clear_on_submit=True):
            reply = st.text_area("Write a reply", height=78, placeholder="Type your private reply...")
            if st.form_submit_button("Send Reply", type="primary"):
                try:
                    send_message(user["id"], int(th["id"]), reply)
                    st.success("Reply sent.")
                    st.rerun()
                except (ServiceError, AuthorizationError) as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Student / Staff Portal (Same two main options for both roles)
# ---------------------------------------------------------------------------

def render_member_portal(user: Dict[str, Any]) -> None:
    my_lost = list_my_lost_items(user["id"])
    my_claims = list_my_claims(user["id"])
    available_found = list_found_items_public(user["id"], include_returned=False)

    _render_hero(
        eyebrow=f"{user['role'].upper()} PORTAL",
        title=f"Hello, {user['full_name'].split()[0]} 👋",
        subtitle=(
            "Report lost or found items, review AI-suggested matches, submit claims "
            "with private proof, and message finders or campus admin securely."
        ),
        variant="member",
        stats=[
            (str(len(available_found)), "Available Found"),
            (str(len(my_lost)), "My Lost Reports"),
            (str(len(my_claims)), "My Claims"),
        ],
    )
    _render_mode_banner()

    tab_lost, tab_found, tab_matches, tab_track, tab_msgs = st.tabs(
        [
            "I lost an item",
            "I found an item",
            "AI Matches & Claims",
            "My Reports & Claims",
            "Messages",
        ]
    )
    with tab_lost:
        _render_lost_form(user)
    with tab_found:
        _render_found_form(user)
    with tab_matches:
        _render_matches_and_browse(user)
    with tab_track:
        _render_my_reports_and_claims(user)
    with tab_msgs:
        _render_messages_panel(user)


# ---------------------------------------------------------------------------
# Admin Dashboard (Single Review Console)
# ---------------------------------------------------------------------------

def render_admin_dashboard(user: Dict[str, Any]) -> None:
    _render_hero(
        eyebrow="ADMIN REVIEW CONSOLE",
        title="Campus Safety Dashboard",
        subtitle=(
            f"Signed in as <strong>{_esc(user['full_name'])}</strong> — sole authority to verify "
            "private ownership proof, approve or reject claims, issue pickup instructions, and confirm returns."
        ),
        variant="admin",
    )
    _render_mode_banner()

    metrics = get_admin_metrics(user["id"])
    kpi_items = [
        ("Lost Reports", metrics["lost_reports"], "Submitted by members", "#2A43E8"),
        ("Found Items", metrics["found_items"], "Logged in inventory", "#0EA5E9"),
        ("Pending Claims", metrics["pending_claims"], "Awaiting review", "#F59E0B"),
        ("Approved", metrics["approved_claims"], "Ready for pickup", "#10B981"),
        ("Returned", metrics["returned_items"], "Verified handoffs", "#6366F1"),
        ("Msg Threads", metrics["message_threads"], "Private conversations", "#EC4899"),
    ]
    kpi_cards = "".join(
        f'<div class="kpi-card">'
        f'<div class="kpi-bar" style="background:{color};"></div>'
        f'<div class="kpi-label">{_esc(lbl)}</div>'
        f'<div class="kpi-num">{_esc(val)}</div>'
        f'<div class="kpi-sub">{_esc(sub)}</div>'
        f'</div>'
        for lbl, val, sub, color in kpi_items
    )
    st.markdown(f'<div class="kpi-grid">{kpi_cards}</div>', unsafe_allow_html=True)

    tab_pending, tab_active, tab_reports, tab_msgs, tab_audit = st.tabs(
        [
            f"Pending Claims ({metrics['pending_claims']})",
            "Approved & Returned",
            "All Reports",
            "Messages",
            "Audit Log",
        ]
    )

    with tab_pending:
        _section_header(
            "Pending Claims Queue",
            "Review each claimant's private proof side-by-side with the item photo before making a decision.",
        )
        pending = list_all_claims_admin(user["id"], status_filter="pending")
        if not pending:
            _empty_state(
                "✅",
                "All caught up!",
                "There are no pending claims waiting for review right now.",
            )
        for c in pending:
            with st.container(border=True):
                col_img, col_det = st.columns([1.0, 2.5], gap="medium")
                with col_img:
                    p = _load_image_path(c["photo_filename"])
                    if p:
                        st.image(str(p), width="stretch")
                with col_det:
                    st.markdown(
                        f'<div class="match-header-row">'
                        f'<span class="brand-font" style="font-size:1.18rem;font-weight:800;color:#0F172A;">'
                        f'Claim #{c["id"]} — {_esc(c["found_item_name"])}</span>'
                        f'{_status_badge(c["status"])}</div>'
                        f'<div class="meta-row">'
                        f'<span class="meta-pill">👤 {_esc(c["claimant_name"])} ({_esc(c["claimant_role"].upper())})</span>'
                        f'<span class="meta-pill">✉️ {_esc(c["claimant_email"])}</span>'
                        f'<span class="meta-pill">📍 {_esc(c["found_location"])}</span>'
                        f'<span class="meta-pill">🕒 {_esc(_fmt_ts(c["created_at"]))} UTC</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="privacy-note">'
                        f'{SHIELD_SVG}'
                        f'<div><strong>Claimant\'s private identifying detail:</strong><br/>'
                        f'{_esc(c["identifying_detail"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if c["lost_private_detail"]:
                        st.caption(f"Linked lost report private detail: {c['lost_private_detail']}")
                    if c["claim_message"]:
                        st.caption(f"Claimant note: {c['claim_message']}")

                    if c["found_status"] in ("claim_approved", "returned"):
                        st.warning(
                            "This found item already has an approved or returned claim. "
                            "You may only reject this duplicate claim."
                        )

                    with st.form(f"admin_decision_{c['id']}", clear_on_submit=False):
                        reason = st.text_area(
                            "Decision reason* (recorded in audit log)",
                            placeholder="Explain why ownership proof matches or is insufficient.",
                            key=f"dec_reason_{c['id']}",
                            height=70,
                        )
                        pickup = st.text_area(
                            "Private pickup instructions (REQUIRED for Approve)",
                            placeholder="e.g., Visit Campus Safety Desk, Student Union Room 104, Mon-Fri 9am-4pm with photo ID. Code: LNF-482.",
                            key=f"dec_pickup_{c['id']}",
                            height=70,
                        )
                        b1, b2 = st.columns(2)
                        approve_btn = b1.form_submit_button(
                            "Accept Claim & Send Pickup Instructions",
                            type="primary",
                            disabled=(c["found_status"] in ("claim_approved", "returned")),
                            width="stretch",
                        )
                        reject_btn = b2.form_submit_button("Reject Claim", width="stretch")

                    if approve_btn:
                        try:
                            admin_decide_claim(
                                actor_user_id=user["id"],
                                claim_id=int(c["id"]),
                                decision="approved",
                                reason=reason,
                                pickup_instructions=pickup,
                            )
                            st.success(f"Claim #{c['id']} APPROVED with private pickup instructions.")
                            st.rerun()
                        except (ServiceError, AuthorizationError) as exc:
                            st.error(str(exc))
                    elif reject_btn:
                        try:
                            admin_decide_claim(
                                actor_user_id=user["id"],
                                claim_id=int(c["id"]),
                                decision="rejected",
                                reason=reason,
                            )
                            st.info(f"Claim #{c['id']} REJECTED and logged.")
                            st.rerun()
                        except (ServiceError, AuthorizationError) as exc:
                            st.error(str(exc))

    with tab_active:
        _section_header(
            "Approved, Rejected & Returned Claims",
            "Update pickup instructions for approved claims or confirm final item handoffs.",
        )
        filter_status = st.selectbox(
            "Filter by status",
            ["approved", "returned", "rejected", "all"],
            format_func=lambda s: s.title(),
        )
        claims = list_all_claims_admin(user["id"], status_filter=filter_status)
        if not claims:
            _empty_state(
                "🗂️",
                f"No {filter_status} claims",
                "Switch the status filter above to browse other decided claims.",
            )
        for c in claims:
            with st.container(border=True):
                st.markdown(
                    f'<div class="match-header-row">'
                    f'<span class="brand-font" style="font-size:1.08rem;font-weight:800;color:#0F172A;">'
                    f'Claim #{c["id"]} — {_esc(c["found_item_name"])}</span>'
                    f'{_status_badge(c["status"])}</div>'
                    f'<div class="meta-row">'
                    f'<span class="meta-pill">👤 {_esc(c["claimant_name"])} ({_esc(c["claimant_role"].upper())})</span>'
                    f'<span class="meta-pill">✉️ {_esc(c["claimant_email"])}</span>'
                    f'<span class="meta-pill">🕒 {_esc(_fmt_ts(c["decided_at"]))} UTC</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.write(
                    f"**Decision by:** {c['decided_by_admin_name'] or '—'}  \n"
                    f"**Reason:** {c['decision_reason'] or '—'}"
                )
                if c["pickup_instructions"]:
                    st.markdown(
                        f'<div class="pickup-box"><strong>Private Pickup Instructions:</strong> '
                        f'{_esc(c["pickup_instructions"])}</div>',
                        unsafe_allow_html=True,
                    )
                if c["status"] == "approved":
                    col_u, col_r = st.columns(2, gap="medium")
                    with col_u:
                        with st.form(f"upd_pickup_{c['id']}", clear_on_submit=False):
                            new_pickup = st.text_area(
                                "Update private pickup instructions",
                                value=c["pickup_instructions"] or "",
                                key=f"new_pick_{c['id']}",
                                height=70,
                            )
                            if st.form_submit_button("Save Updated Instructions", width="stretch"):
                                try:
                                    admin_update_pickup_instructions(user["id"], int(c["id"]), new_pickup)
                                    st.success("Pickup instructions updated.")
                                    st.rerun()
                                except (ServiceError, AuthorizationError) as exc:
                                    st.error(str(exc))
                    with col_r:
                        with st.form(f"mark_ret_{c['id']}", clear_on_submit=True):
                            ret_note = st.text_area(
                                "Return confirmation note* (verified ID, handoff details)",
                                placeholder="e.g., Photo ID verified at Student Union desk; item handed over.",
                                key=f"ret_note_{c['id']}",
                                height=70,
                            )
                            if st.form_submit_button("Mark Item as Returned", type="primary", width="stretch"):
                                try:
                                    admin_mark_item_returned(user["id"], int(c["id"]), ret_note)
                                    st.success(f"Item marked RETURNED for Claim #{c['id']}.")
                                    st.rerun()
                                except (ServiceError, AuthorizationError) as exc:
                                    st.error(str(exc))
                elif c["status"] == "returned":
                    st.caption(
                        f"Returned by **{c['returned_by_admin_name'] or 'Admin'}** "
                        f"on `{_fmt_ts(c['returned_at'])} UTC` — {c['return_notes']}"
                    )

    with tab_reports:
        _section_header(
            "All Campus Reports",
            "Inspect all lost and found records across students and staff, or trigger AI matching manually.",
        )
        r_lost, r_found = st.tabs(["All Lost Reports", "All Found Reports"])
        with r_lost:
            for l in list_all_lost_items_admin(user["id"]):
                with st.container(border=True):
                    st.markdown(
                        f'<div class="match-header-row">'
                        f'<span class="brand-font" style="font-size:1.05rem;font-weight:800;color:#0F172A;">'
                        f'Lost #{l["id"]} — {_esc(l["item_name"])}</span>'
                        f'{_status_badge(l["status"])}</div>'
                        f'<div class="meta-row">'
                        f'<span class="meta-pill">👤 {_esc(l["reporter_name"])} ({_esc(l["reporter_role"].upper())})</span>'
                        f'<span class="meta-pill">📍 {_esc(l["last_seen_location"])}</span>'
                        f'<span class="meta-pill">📅 {_esc(l["date_lost"])}</span>'
                        f'</div>'
                        f'<div class="card-desc">{_esc(l["description"])}</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🔒 Private identifying detail: {l['private_identifying_detail']}")
                    if st.button(f"Run Matching for Lost #{l['id']}", key=f"adm_match_{l['id']}"):
                        try:
                            res = run_and_store_matches(user["id"], int(l["id"]))
                            if res["no_likely_matches"]:
                                st.info("No likely matches.")
                            else:
                                top = res["matches"][0]
                                st.success(
                                    f"Mode: {res['mode']} — Top match: Found #{top['found_item_id']} "
                                    f"({top['item_name']}, {top['score']}/100)"
                                )
                        except MatchingServiceError as exc:
                            st.error(str(exc))

        with r_found:
            for f in list_all_found_items_admin(user["id"]):
                with st.container(border=True):
                    c1, c2 = st.columns([1, 2.8], gap="medium")
                    with c1:
                        p = _load_image_path(f["photo_filename"])
                        if p:
                            st.image(str(p), width="stretch")
                    with c2:
                        st.markdown(
                            f'<div class="match-header-row">'
                            f'<span class="brand-font" style="font-size:1.05rem;font-weight:800;color:#0F172A;">'
                            f'Found #{f["id"]} — {_esc(f["item_name"])}</span>'
                            f'{_status_badge(f["status"])}</div>'
                            f'<div class="meta-row">'
                            f'<span class="meta-pill">👤 {_esc(f["finder_name"])} ({_esc(f["finder_role"].upper())})</span>'
                            f'<span class="meta-pill">📍 {_esc(f["general_location"])}</span>'
                            f'<span class="meta-pill">📅 {_esc(f["date_found"])}</span>'
                            f'</div>'
                            f'<div class="card-desc">{_esc(f["description"])}</div>',
                            unsafe_allow_html=True,
                        )
                        if f["optional_message"]:
                            st.caption(f"Finder note (excluded from AI): {f['optional_message']}")
                        if f["returned_at"]:
                            st.caption(
                                f"Returned by {f['returned_by_admin_name']} on {_fmt_ts(f['returned_at'])} UTC"
                            )

    with tab_msgs:
        _render_messages_panel(user)

    with tab_audit:
        _section_header(
            "Decision & Security Audit Log",
            "Immutable record of reports, match checks, claims, approvals, rejections, pickup updates, and returns.",
        )
        logs = list_audit_logs_admin(user["id"], limit=100)
        if not logs:
            _empty_state("📜", "No audit entries yet", "Actions taken in the portal will appear here automatically.")
        else:
            st.caption(f"Showing the latest **{len(logs)}** recorded event(s).")
            st.dataframe(
                [
                    {
                        "Timestamp (UTC)": _fmt_ts(row["created_at"]),
                        "Actor": f"{row['actor_name']} ({row['actor_role']})",
                        "Action": row["action"],
                        "Target": f"{row['target_type']} #{row['target_id']}",
                        "Reason": row["reason"],
                        "Details": row["details_json"],
                    }
                    for row in logs
                ],
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    user = _current_user()
    if user is None:
        render_auth_screen()
        return

    is_admin = user["role"] == "admin"

    with st.sidebar:
        st.markdown(
            f'<div class="sidebar-brand">'
            f'<div class="sidebar-logo">{BRAND_LOGO_SVG}</div>'
            f'<div><div class="sidebar-brand-title">Lost &amp; Found</div>'
            f'<div class="sidebar-brand-sub">AI Campus Portal</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        role_cls = "badge-admin" if is_admin else "badge-role"
        av_cls = "avatar-admin" if is_admin else "avatar-member"
        st.markdown(
            f'<div class="profile-card">'
            f'<div class="profile-row">'
            f'<div class="avatar {av_cls}">{_esc(_initials(user["full_name"]))}</div>'
            f'<div><div class="profile-name">{_esc(user["full_name"])}</div>'
            f'<div class="profile-email">{_esc(user["email"])}</div></div>'
            f'</div>'
            f'<div style="margin-top:0.65rem;">'
            f'<span class="badge {role_cls}">{_esc(user["role"].upper())}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        if is_admin:
            m = get_admin_metrics(user["id"])
            st.markdown(
                f'<div class="sidebar-stat-grid">'
                f'<div class="sidebar-stat"><div class="sidebar-stat-val">{m["pending_claims"]}</div>'
                f'<div class="sidebar-stat-lbl">Pending</div></div>'
                f'<div class="sidebar-stat"><div class="sidebar-stat-val">{m["returned_items"]}</div>'
                f'<div class="sidebar-stat-lbl">Returned</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="sidebar-stat-grid">'
                f'<div class="sidebar-stat"><div class="sidebar-stat-val">{len(list_my_lost_items(user["id"]))}</div>'
                f'<div class="sidebar-stat-lbl">My Lost</div></div>'
                f'<div class="sidebar-stat"><div class="sidebar-stat-val">{len(list_my_claims(user["id"]))}</div>'
                f'<div class="sidebar-stat-lbl">My Claims</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        local_status = get_local_ai_status()
        if local_status.available:
            st.markdown(
                f'<div class="engine-card engine-live">'
                f'<span class="pulse-dot pulse-live"></span><strong>Local SigLIP 2 AI</strong><br/>'
                f'Model: <code style="font-size:0.72rem;">{_esc(local_status.model_name.split("/")[-1])}</code><br/>'
                f'Device: <code>{_esc(local_status.device)}</code> (free, offline)'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif is_live_openai_configured():
            st.markdown(
                f'<div class="engine-card engine-live">'
                f'<span class="pulse-dot pulse-live"></span><strong>OpenAI Live Mode</strong><br/>'
                f'Model: <code style="font-size:0.74rem;">{_esc(get_openai_model())}</code>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="engine-card engine-offline">'
                '<span class="pulse-dot pulse-offline"></span><strong>Offline Fallback Mode</strong><br/>'
                'Local SigLIP 2 not installed. Heuristic matching active (never labeled as AI).'
                '</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Repeatable Demo Flow"):
            st.markdown(
                "1. **Lost report** (`student@campus.edu`): *Navy Blue Water Bottle* or submit a new one.\n"
                "2. **Found report** (`staff@campus.edu`): upload a matching photo.\n"
                "3. **AI Matches & Claims**: run text/photo search or matching and submit a pending claim.\n"
                "4. **Admin review** (`admin@campus.edu`): approve with pickup instructions or reject with reason."
            )

        if st.button("Sign Out", width="stretch"):
            st.session_state.clear()
            st.rerun()

    if is_admin:
        render_admin_dashboard(user)
    else:
        render_member_portal(user)


if __name__ == "__main__":
    main()
