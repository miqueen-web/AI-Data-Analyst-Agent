"""
app.py
AI Data Analyst Agent – Intelligent Data Analysis & Automated Insight Generation System.
Streamlit multi-page analytics dashboard integrating SQLite backend auth (Sign Up / Login),
per-user recent file & chat persistence, AI-first Dashboard, 1-Click Auto-Pilot automation,
Data Health Scoring, cleaning, Plotly studio, scikit-learn ML, and ReportLab PDF export.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from agent import (
    DataAnalystAgent,
    compute_data_health_score,
    compute_deterministic_insights,
    is_api_key_configured,
)
from auth_db import (
    authenticate_user,
    clear_user_chat_history,
    delete_user_file,
    init_db,
    list_user_files,
    load_user_chat_history,
    read_user_file_bytes,
    register_user,
    save_chat_message,
    save_user_file,
)
from data_analyzer import (
    DatasetValidationError,
    clean_dataset,
    detect_column_types,
    detect_outliers_iqr,
    get_dataset_profile,
    get_descriptive_statistics,
    load_dataset,
)
from ml_engine import (
    MLTrainingError,
    get_default_feature_columns,
    suggest_task_type,
    train_and_evaluate_models,
)
from report_generator import generate_pdf_report
from visualization import (
    CHART_LABELS,
    SUPPORTED_CHART_TYPES,
    apply_plotly_theme,
    create_plotly_chart,
    export_plotly_png_bytes,
    recommend_charts,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = BASE_DIR / "sample_data" / "retail_sales_sample.csv"

# ---------------------------------------------------------------------------
# Executive Dark-Slate & Indigo Design System
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    :root {
        --bg-base: #070B14;
        --bg-surface: rgba(14, 22, 41, 0.78);
        --bg-elevated: rgba(20, 31, 56, 0.85);
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-accent: rgba(99, 102, 241, 0.42);
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --accent-indigo: #6366F1;
        --accent-violet: #8B5CF6;
        --accent-cyan: #06B6D4;
        --accent-emerald: #10B981;
        --accent-amber: #F59E0B;
        --accent-rose: #F43F5E;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    h1, h2, h3, h4, .page-title, .hero-title {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        letter-spacing: -0.02em;
    }

    .stApp {
        background:
            radial-gradient(900px 500px at 88% -8%, rgba(99, 102, 241, 0.16) 0%, transparent 60%),
            radial-gradient(700px 420px at 12% 10%, rgba(6, 182, 212, 0.08) 0%, transparent 55%),
            linear-gradient(180deg, #070B14 0%, #090F1E 100%);
        color: var(--text-primary);
    }

    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 3rem !important;
        max-width: 1440px !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    ::-webkit-scrollbar {
        width: 7px;
        height: 7px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.4);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.25);
        border-radius: 999px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(99, 102, 241, 0.55);
    }

    /* Sidebar Workspace Rail */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1120 0%, #070B14 100%);
        border-right: 1px solid var(--border-subtle);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.15rem !important;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.75rem 0.85rem;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(6, 182, 212, 0.08));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 14px;
        margin-bottom: 0.65rem;
    }
    .brand-icon {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #6366F1, #8B5CF6);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
        flex-shrink: 0;
    }
    .brand-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .brand-tag {
        font-size: 0.72rem;
        color: #94A3B8;
        letter-spacing: 0.02em;
        margin-top: 0.1rem;
    }

    .user-profile-card {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.62rem 0.78rem;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        margin-bottom: 0.45rem;
    }
    .user-avatar {
        width: 34px;
        height: 34px;
        border-radius: 999px;
        background: linear-gradient(135deg, #06B6D4, #6366F1);
        color: #FFFFFF;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        font-size: 0.86rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 3px 10px rgba(6, 182, 212, 0.3);
    }
    .user-meta-name {
        font-size: 0.84rem;
        font-weight: 600;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .user-meta-handle {
        font-size: 0.72rem;
        color: #94A3B8;
    }

    .sidebar-section-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #64748B;
        margin: 0.72rem 0 0.35rem 0.2rem;
    }

    /* Attractive Workspace Navigation Buttons */
    .st-key-workspace_nav {
        gap: 0.32rem !important;
    }
    .st-key-workspace_nav .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.62rem 0.88rem !important;
        border-radius: 12px !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.86), rgba(19, 28, 50, 0.72)) !important;
        border: 1px solid rgba(148, 163, 184, 0.14) !important;
        color: #CBD5E1 !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
        transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }
    .st-key-workspace_nav .stButton > button:hover {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(6, 182, 212, 0.1)) !important;
        border-color: rgba(99, 102, 241, 0.55) !important;
        color: #F8FAFC !important;
        transform: translateX(4px) !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.2) !important;
    }
    .st-key-workspace_nav .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366F1 0%, #7C3AED 55%, #06B6D4 125%) !important;
        border: 1px solid rgba(165, 180, 252, 0.5) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        box-shadow: 0 8px 22px rgba(99, 102, 241, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
        transform: translateX(2px);
    }
    .st-key-workspace_nav .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #818CF8 0%, #8B5CF6 55%, #22D3EE 125%) !important;
        transform: translateX(4px) !important;
        box-shadow: 0 10px 26px rgba(99, 102, 241, 0.52) !important;
    }
    .st-key-workspace_nav .stButton > button p {
        margin: 0 !important;
    }

    /* Recent Uploaded Files Buttons */
    .st-key-recent_files_list .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.46rem 0.68rem !important;
        border-radius: 10px !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        background: rgba(15, 23, 42, 0.78) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        color: #CBD5E1 !important;
    }
    .st-key-recent_files_list .stButton > button:hover {
        border-color: rgba(6, 182, 212, 0.55) !important;
        color: #FFFFFF !important;
        background: rgba(6, 182, 212, 0.12) !important;
    }
    .st-key-recent_files_list .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.26), rgba(6, 182, 212, 0.2)) !important;
        border: 1px solid rgba(16, 185, 129, 0.55) !important;
        color: #ECFDF5 !important;
        font-weight: 600 !important;
    }

    /* Smart Prompt Pills */
    .st-key-smart_prompts_grid .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.56rem 0.8rem !important;
        border-radius: 11px !important;
        font-size: 0.82rem !important;
        background: linear-gradient(135deg, rgba(17, 25, 48, 0.9), rgba(15, 23, 42, 0.75)) !important;
        border: 1px solid rgba(99, 102, 241, 0.28) !important;
        color: #E2E8F0 !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }
    .st-key-smart_prompts_grid .stButton > button:hover {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.24), rgba(6, 182, 212, 0.14)) !important;
        border-color: rgba(129, 140, 248, 0.7) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.25) !important;
    }

    /* Sidebar Dataset & Status Cards */
    .sidebar-dataset-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        margin-top: 0.5rem;
        margin-bottom: 0.45rem;
    }
    .sidebar-dataset-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #E2E8F0;
        word-break: break-all;
        margin-bottom: 0.35rem;
    }
    .sidebar-dataset-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
    }
    .mini-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.7rem;
        font-weight: 500;
        padding: 0.18rem 0.5rem;
        border-radius: 999px;
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.18);
        color: #CBD5E1;
        font-variant-numeric: tabular-nums;
    }
    .mini-pill-indigo {
        background: rgba(99, 102, 241, 0.16);
        border-color: rgba(99, 102, 241, 0.38);
        color: #C7D2FE;
    }
    .mini-pill-cyan {
        background: rgba(6, 182, 212, 0.15);
        border-color: rgba(6, 182, 212, 0.38);
        color: #67E8F9;
    }
    .mini-pill-emerald {
        background: rgba(16, 185, 129, 0.14);
        border-color: rgba(16, 185, 129, 0.35);
        color: #6EE7B7;
    }
    .mini-pill-amber {
        background: rgba(245, 158, 11, 0.14);
        border-color: rgba(245, 158, 11, 0.35);
        color: #FCD34D;
    }

    .status-banner {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.62rem 0.78rem;
        border-radius: 10px;
        font-size: 0.8rem;
        font-weight: 500;
        border: 1px solid var(--border-subtle);
        background: rgba(15, 23, 42, 0.75);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .status-dot-ok {
        background: #10B981;
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.75);
    }
    .status-dot-warn {
        background: #F59E0B;
        box-shadow: 0 0 8px rgba(245, 158, 11, 0.65);
    }

    /* Auth Portal Card */
    .auth-hero-panel {
        background:
            radial-gradient(500px 260px at 90% 0%, rgba(99, 102, 241, 0.25), transparent 65%),
            linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(11, 17, 34, 0.94));
        border: 1px solid rgba(99, 102, 241, 0.32);
        border-radius: 18px;
        padding: 1.85rem 2rem;
        box-shadow: 0 18px 44px rgba(0, 0, 0, 0.38);
    }
    .auth-bullet {
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        padding: 0.65rem 0.85rem;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        margin-top: 0.55rem;
        font-size: 0.86rem;
        color: #CBD5E1;
    }

    /* Contextual Workspace Header */
    .workspace-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 1.05rem 1.35rem;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(22, 33, 62, 0.72) 100%);
        border: 1px solid var(--border-subtle);
        border-top: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
    }
    .page-eyebrow {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #818CF8;
        margin-bottom: 0.22rem;
    }
    .page-title {
        font-size: 1.48rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .page-subtitle {
        font-size: 0.87rem;
        color: #94A3B8;
        margin: 0.22rem 0 0 0;
    }
    .header-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }

    /* Hero Welcome Banner (Empty State) */
    .welcome-hero {
        background:
            radial-gradient(650px 260px at 95% 0%, rgba(99, 102, 241, 0.25), transparent 65%),
            linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(17, 24, 39, 0.88));
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 18px;
        padding: 1.85rem 2.05rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
    }
    .welcome-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.78rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.55rem 0;
    }
    .welcome-desc {
        font-size: 0.95rem;
        color: #CBD5E1;
        max-width: 820px;
        line-height: 1.6;
        margin: 0;
    }

    /* Speciality & Feature Cards */
    .speciality-card {
        background: linear-gradient(145deg, rgba(17, 24, 48, 0.88), rgba(11, 17, 34, 0.92));
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        height: 100%;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .speciality-card:hover {
        border-color: rgba(99, 102, 241, 0.58);
        transform: translateY(-2px);
    }
    .speciality-tag {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.32);
        border-radius: 999px;
        padding: 0.14rem 0.5rem;
        margin-bottom: 0.45rem;
    }
    .speciality-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.96rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.28rem;
    }
    .speciality-desc {
        font-size: 0.81rem;
        color: #94A3B8;
        line-height: 1.48;
    }

    /* Auto-Pilot Banner */
    .autopilot-banner {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.16) 0%, rgba(6, 182, 212, 0.1) 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.65rem;
    }
    .autopilot-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.2rem;
    }
    .autopilot-sub {
        font-size: 0.83rem;
        color: #CBD5E1;
    }

    /* Executive KPI Cards */
    .kpi-card {
        position: relative;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        overflow: hidden;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
        transition: border-color 0.2s ease, transform 0.18s ease;
    }
    .kpi-card:hover {
        border-color: rgba(148, 163, 184, 0.28);
        transform: translateY(-1px);
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--kpi-accent, #6366F1);
    }
    .kpi-label {
        font-size: 0.71rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.32rem;
        font-variant-numeric: tabular-nums;
    }

    /* Section Headings */
    .section-heading {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        margin: 1rem 0 0.6rem 0;
        padding-bottom: 0.38rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .section-heading-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.03rem;
        font-weight: 700;
        color: #F1F5F9;
    }
    .section-heading-meta {
        font-size: 0.77rem;
        color: #64748B;
    }

    /* Insight Cards */
    .insight-card {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid #6366F1;
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.55rem;
        color: #E2E8F0;
        font-size: 0.87rem;
        line-height: 1.48;
    }
    .insight-index {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.32);
        border-radius: 6px;
        padding: 0.14rem 0.42rem;
        flex-shrink: 0;
        margin-top: 0.08rem;
    }

    /* Recommendation & Spotlight Cards */
    .rec-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.9rem 1rem 0.75rem 1rem;
        margin-bottom: 0.5rem;
        min-height: 112px;
    }
    .rec-badge {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #38BDF8;
        background: rgba(6, 182, 212, 0.14);
        border: 1px solid rgba(6, 182, 212, 0.3);
        border-radius: 999px;
        padding: 0.14rem 0.5rem;
        margin-bottom: 0.45rem;
    }
    .rec-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.92rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 0.25rem;
    }
    .rec-reason {
        font-size: 0.8rem;
        color: #94A3B8;
        line-height: 1.4;
    }

    .spotlight-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(16, 185, 129, 0.38);
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1rem 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }
    .spotlight-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6EE7B7;
    }
    .spotlight-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
    }

    /* Native Streamlit Component Polish */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(14, 22, 41, 0.55);
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px !important;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 11px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: linear-gradient(145deg, rgba(17, 25, 48, 0.92), rgba(15, 23, 42, 0.82));
        color: #E2E8F0;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transition: all 0.18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(99, 102, 241, 0.65);
        color: #FFFFFF;
        transform: translateY(-1px);
        box-shadow: 0 5px 16px rgba(99, 102, 241, 0.22);
    }
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366F1 0%, #7C3AED 55%, #06B6D4 130%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(165, 180, 252, 0.45) !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
    }
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #818CF8 0%, #8B5CF6 55%, #22D3EE 130%) !important;
        box-shadow: 0 8px 26px rgba(99, 102, 241, 0.5) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: rgba(15, 23, 42, 0.65);
        padding: 0.3rem;
        border-radius: 12px;
        border: 1px solid var(--border-subtle);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.45rem 0.95rem;
        font-size: 0.86rem;
        font-weight: 500;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.22) !important;
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: rgba(14, 22, 41, 0.62);
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
    }

    [data-testid="stChatMessage"] {
        background: rgba(14, 22, 41, 0.68);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 0.85rem 1rem;
    }
</style>
"""


# ---------------------------------------------------------------------------
# Session State, Auth & Persistence Helpers
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "current_user": None,
        "active_page": "🤖 AI Analyst & Dashboard",
        "raw_df": None,
        "cleaned_df": None,
        "use_cleaned": False,
        "dataset_name": None,
        "active_file_id": None,
        "last_upload_sig": None,
        "cleaning_report": None,
        "chat_history": [],
        "ml_results": None,
        "pdf_report": None,
        "autopilot_summary": None,
        "autopilot_charts": [],
        "viz_selected_fig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_workspace_state() -> None:
    """Clear active dataset/chat state without logging out."""
    st.session_state["raw_df"] = None
    st.session_state["cleaned_df"] = None
    st.session_state["use_cleaned"] = False
    st.session_state["dataset_name"] = None
    st.session_state["active_file_id"] = None
    st.session_state["last_upload_sig"] = None
    st.session_state["cleaning_report"] = None
    st.session_state["chat_history"] = []
    st.session_state["ml_results"] = None
    st.session_state["pdf_report"] = None
    st.session_state["autopilot_summary"] = None
    st.session_state["autopilot_charts"] = []
    st.session_state["viz_selected_fig"] = None


def _logout_user() -> None:
    _reset_workspace_state()
    st.session_state["current_user"] = None
    st.session_state["active_page"] = "🤖 AI Analyst & Dashboard"


def get_active_df() -> pd.DataFrame | None:
    """Return the active DataFrame (cleaned if toggled and available, else original)."""
    if st.session_state["use_cleaned"] and st.session_state["cleaned_df"] is not None:
        return st.session_state["cleaned_df"]
    return st.session_state["raw_df"]


def _load_uploaded_bytes(
    file_bytes: bytes,
    filename: str,
    save_upload: bool = True,
    file_id: int | None = None,
) -> None:
    """Validate, load, store in per-user backend storage (if save_upload), and restore user chat."""
    df = load_dataset(file_bytes, filename)
    clean_name = Path(filename).name
    user = st.session_state.get("current_user")

    saved_file_id = file_id
    if save_upload and user is not None:
        meta = save_user_file(
            user_id=user["id"],
            filename=clean_name,
            file_bytes=file_bytes,
            rows_count=int(df.shape[0]),
            cols_count=int(df.shape[1]),
        )
        saved_file_id = meta["id"]

    st.session_state["raw_df"] = df
    st.session_state["cleaned_df"] = None
    st.session_state["use_cleaned"] = False
    st.session_state["dataset_name"] = clean_name
    st.session_state["active_file_id"] = saved_file_id
    st.session_state["cleaning_report"] = None
    st.session_state["ml_results"] = None
    st.session_state["pdf_report"] = None
    st.session_state["autopilot_summary"] = None
    st.session_state["autopilot_charts"] = []
    st.session_state["viz_selected_fig"] = None

    if user is not None:
        restored = load_user_chat_history(user["id"], dataset_name=clean_name)
        st.session_state["chat_history"] = restored
    else:
        st.session_state["chat_history"] = []


def _hydrate_user_workspace(user: Dict[str, Any]) -> None:
    """
    On successful login/signup, restore the user's most recently opened uploaded
    dataset and previous chat history from SQLite backend.
    """
    _reset_workspace_state()
    st.session_state["current_user"] = user
    user_id = int(user["id"])

    recent_files = list_user_files(user_id, limit=20)
    loaded_recent = False
    for rf in recent_files:
        file_res = read_user_file_bytes(user_id, rf["id"])
        if file_res is not None:
            fname, fbytes = file_res
            try:
                _load_uploaded_bytes(fbytes, fname, save_upload=False, file_id=rf["id"])
                loaded_recent = True
                break
            except Exception:
                continue

    if not loaded_recent or not st.session_state["chat_history"]:
        # Also restore any recent chat history across sessions if dataset-specific history was empty
        all_recent_chats = load_user_chat_history(user_id, dataset_name=None, limit=50)
        if all_recent_chats and not st.session_state["chat_history"]:
            st.session_state["chat_history"] = all_recent_chats


def _pick_best_ml_target(df: pd.DataFrame) -> str:
    """Choose the smartest default ML target column, avoiding IDs and datetimes."""
    col_types = detect_column_types(df)
    excluded = set(col_types["identifier"]) | set(col_types["datetime"])
    candidates = [c for c in df.columns if c not in excluded]
    if candidates:
        return candidates[-1]
    return str(df.columns[-1])


def _build_smart_prompts(df: pd.DataFrame) -> List[str]:
    """Generate dataset-aware analyst prompts to eliminate manual query typing."""
    col_types = detect_column_types(df)
    num_cols = [c for c in col_types["numerical"] if c not in col_types["identifier"]]
    cat_cols = [c for c in col_types["categorical"] if c not in col_types["identifier"]]
    dt_cols = col_types["datetime"]

    prompts: List[str] = ["Summarize this dataset and key insights."]
    if cat_cols and num_cols:
        prompts.append(f"Compare total {num_cols[0]} by {cat_cols[0]}.")
    else:
        prompts.append("Which columns contain missing values?")

    if len(num_cols) >= 2:
        prompts.append("Show the correlation between numerical columns.")
    else:
        prompts.append("Identify unusual values and outliers.")

    if dt_cols and num_cols:
        prompts.append(f"What trend is observed in {num_cols[0]} over {dt_cols[0]}?")
    elif num_cols:
        prompts.append(f"Identify outliers in {num_cols[0]}.")
    else:
        prompts.append("Identify unusual values.")

    prompts.append("Which columns contain missing values?")
    prompts.append("Identify unusual values and outliers.")

    unique_prompts: List[str] = []
    for p in prompts:
        if p not in unique_prompts:
            unique_prompts.append(p)
    return unique_prompts[:6]


def _run_autopilot_pipeline() -> None:
    """
    Execute the end-to-end Zero-Manual-Work Auto-Pilot:
    1) Non-destructive cleaning (dedup + median/mode imputation + IQR cap)
    2) Top 3 smart visualizations
    3) AutoML target/task detection + leakage-free benchmark
    4) Executive PDF report compilation
    """
    raw_df = st.session_state["raw_df"]
    if raw_df is None or raw_df.empty:
        return

    cleaned_df, clean_rep = clean_dataset(
        raw_df,
        remove_duplicates=True,
        numeric_missing_strategy="median",
        categorical_missing_strategy="mode",
        outlier_action="cap",
        iqr_multiplier=1.5,
    )
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["use_cleaned"] = True
    st.session_state["cleaning_report"] = clean_rep

    auto_charts = []
    for rec in recommend_charts(cleaned_df)[:3]:
        fig, _ = create_plotly_chart(
            cleaned_df,
            chart_type=rec["chart_type"],
            x=rec.get("x"),
            y=rec.get("y"),
            color=rec.get("color"),
            agg_func=rec.get("agg_func", "sum"),
            title=rec.get("title"),
        )
        if fig is not None:
            auto_charts.append((rec["title"], fig))
    st.session_state["autopilot_charts"] = auto_charts
    if auto_charts:
        st.session_state["viz_selected_fig"] = auto_charts[0][1]

    ml_res = None
    ml_note = "Skipped (dataset needs >= 20 rows and usable features)."
    try:
        target_col = _pick_best_ml_target(cleaned_df)
        task_type = suggest_task_type(cleaned_df, target_col)
        features, _ = get_default_feature_columns(cleaned_df, target_col)
        if features and len(cleaned_df) >= 20:
            ml_res = train_and_evaluate_models(
                df=cleaned_df,
                target_col=target_col,
                task_type=task_type,
                feature_cols=features,
                test_size=0.2,
            )
            st.session_state["ml_results"] = ml_res
            metric_col = "F1-Score" if task_type == "Classification" else "R2 Score"
            score = ml_res["best_metrics"][metric_col]
            ml_note = f"{ml_res['best_model_name']} on `{target_col}` ({metric_col}: {score:.4f})"
    except Exception as exc:
        ml_note = f"AutoML skipped: {exc}"

    insights_list = compute_deterministic_insights(cleaned_df)
    pdf_out = generate_pdf_report(
        df=cleaned_df,
        dataset_name=st.session_state.get("dataset_name") or "Uploaded Dataset",
        ml_results=ml_res,
        custom_insights=insights_list,
        save_to_disk=True,
    )
    st.session_state["pdf_report"] = pdf_out

    before, after = clean_rep["before"], clean_rep["after"]
    st.session_state["autopilot_summary"] = {
        "missing_fixed": max(0, before["missing_cells"] - after["missing_cells"]),
        "duplicates_removed": max(0, before["duplicate_rows"] - after["duplicate_rows"]),
        "charts_generated": len(auto_charts),
        "ml_note": ml_note,
        "pdf_path": pdf_out.get("saved_path"),
    }


# ---------------------------------------------------------------------------
# Reusable UI Components
# ---------------------------------------------------------------------------


def _render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#6366F1") -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent};">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_heading(title: str, meta: str = "") -> None:
    meta_html = f'<span class="section-heading-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-heading-title">{html.escape(title)}</span>
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    active_df = get_active_df()
    user = st.session_state.get("current_user")
    user_pill = (
        f'<span class="mini-pill mini-pill-indigo">@{html.escape(user["username"])}</span>'
        if user
        else ""
    )
    if active_df is not None:
        ds_name = html.escape(st.session_state.get("dataset_name") or "Dataset")
        is_cleaned = bool(st.session_state["use_cleaned"] and st.session_state["cleaned_df"] is not None)
        mode_label = "Cleaned Copy" if is_cleaned else "Original Data"
        mode_cls = "mini-pill-emerald" if is_cleaned else "mini-pill-indigo"
        health = compute_data_health_score(active_df)
        badges_html = (
            f"{user_pill}"
            f'<span class="mini-pill">{ds_name}</span>'
            f'<span class="mini-pill">{active_df.shape[0]:,} × {active_df.shape[1]}</span>'
            f'<span class="mini-pill mini-pill-cyan">Health: {health["score"]}/100 ({health["grade"]})</span>'
            f'<span class="mini-pill {mode_cls}">{mode_label}</span>'
        )
    else:
        badges_html = f'{user_pill}<span class="mini-pill mini-pill-amber">No Dataset Loaded</span>'

    st.markdown(
        f"""
        <div class="workspace-header">
            <div>
                <div class="page-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div class="header-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_specialities_grid() -> None:
    """Highlight the signature engineering specialities built into this platform."""
    specialities = [
        (
            "Zero Hallucination",
            "🛡️ Sandboxed Tool-Calling AI",
            "Every metric is computed by 9 schema-validated Pandas tools—never arbitrary exec() code—with an automatic local Pandas engine when offline.",
        ),
        (
            "Zero Manual Work",
            "⚡ 1-Click Full Auto-Pilot",
            "Automates deduplication, imputation, outlier capping, top-3 visual generation, AutoML benchmarking, and PDF compilation in one click.",
        ),
        (
            "Persistent Workspace",
            "🔐 Saved Files & Chat History",
            "SQLite-backed accounts automatically save your uploaded datasets, chat threads, and interactive Plotly charts across sessions.",
        ),
        (
            "Leakage-Free ML",
            "🧠 Pipeline-Isolated AutoML",
            "Automatically excludes IDs/datetimes and splits train/test before fitting imputers, scalers, and encoders, guarding against accuracy traps.",
        ),
    ]
    cols = st.columns(4)
    for idx, (tag, title, desc) in enumerate(specialities):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="speciality-card">
                    <span class="speciality-tag">{html.escape(tag)}</span>
                    <div class="speciality-title">{html.escape(title)}</div>
                    <div class="speciality-desc">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_recent_files_cards(user_id: int) -> None:
    """Render an interactive recent uploads panel inside the Dashboard."""
    recent_files = list_user_files(user_id, limit=8)
    if not recent_files:
        st.info("You haven't uploaded any custom files yet. Upload a CSV/Excel file in the sidebar and it will appear here automatically.")
        return

    _render_section_heading("Your Recent Uploaded Files", f"{len(recent_files)} saved dataset(s)")
    f_cols = st.columns(min(3, len(recent_files)))
    for idx, rf in enumerate(recent_files):
        with f_cols[idx % 3]:
            is_current = st.session_state.get("active_file_id") == rf["id"]
            size_kb = max(1, round(rf["file_size_bytes"] / 1024))
            badge_txt = "Active" if is_current else f"{rf['rows_count']:,}×{rf['cols_count']}"
            st.markdown(
                f"""
                <div class="rec-card" style="min-height: 92px;">
                    <span class="rec-badge">{badge_txt} · {size_kb} KB</span>
                    <div class="rec-title">{html.escape(rf['filename'])}</div>
                    <div class="rec-reason">Last opened: {html.escape(rf['last_opened_at'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "📂 Open Dataset & Chat" if not is_current else "✅ Currently Loaded",
                key=f"dash_open_file_{rf['id']}",
                type="primary" if is_current else "secondary",
                disabled=is_current,
                width="stretch",
            ):
                loaded = read_user_file_bytes(user_id, rf["id"])
                if loaded is not None:
                    fname, fbytes = loaded
                    _load_uploaded_bytes(fbytes, fname, save_upload=False, file_id=rf["id"])
                    st.rerun()
                else:
                    st.error("Stored file could not be found on disk.")


def _require_dataset_notice() -> bool:
    """Show a friendly callout if no dataset is loaded yet; returns True if dataset exists."""
    if get_active_df() is not None:
        return True
    st.info(
        "No dataset is loaded yet. Upload a CSV or Excel file in the sidebar, open one of your Recent Files, or load the sample dataset from the AI Analyst Dashboard."
    )
    return False


# ---------------------------------------------------------------------------
# Authentication Portal (Sign Up & Login)
# ---------------------------------------------------------------------------


def _render_auth_screen() -> None:
    """Render the Sign In / Sign Up portal backed by SQLite."""
    st.markdown(
        """
        <div style="max-width: 1120px; margin: 1.5rem auto 0 auto;">
            <div class="page-eyebrow">Secure Analytics Workspace</div>
            <h1 class="welcome-title" style="margin-bottom: 0.35rem;">📊 AI Data Analyst Agent</h1>
            <p class="page-subtitle" style="margin-bottom: 1.4rem;">
                Sign in or create an account to save your uploaded datasets, AI analyst conversations, and interactive charts in the backend.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.15, 1], gap="large")
    with left_col:
        st.markdown(
            """
            <div class="auth-hero-panel">
                <span class="speciality-tag">Zero-Manual-Work AI &amp; BI Suite</span>
                <h2 style="color: #F8FAFC; font-size: 1.45rem; margin: 0.3rem 0 0.5rem 0;">
                    Your Personal Data Workspace, Persisted Automatically
                </h2>
                <p style="color: #94A3B8; font-size: 0.9rem; line-height: 1.55; margin-bottom: 0.9rem;">
                    Pick up right where you left off. Every uploaded spreadsheet and AI analyst conversation is stored securely per user account.
                </p>
                <div class="auth-bullet">
                    <span>🤖</span>
                    <div><strong>AI Analyst on Screen #1:</strong> Chat directly with your data using 9 validated Pandas tools &amp; interactive Plotly charts.</div>
                </div>
                <div class="auth-bullet">
                    <span>📁</span>
                    <div><strong>Recent Uploaded Files:</strong> Switch seamlessly between your previously uploaded CSV &amp; Excel files in one click.</div>
                </div>
                <div class="auth-bullet">
                    <span>⚡</span>
                    <div><strong>1-Click Full Auto-Pilot:</strong> Clean data, render top visuals, benchmark AutoML models, and build PDF reports automatically.</div>
                </div>
                <div class="auth-bullet">
                    <span>💬</span>
                    <div><strong>Saved Chat Threads:</strong> Your questions, answers, tool traces, and charts are restored whenever you log back in.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["🔑 Sign In", "✨ Sign Up"])

            with tab_login:
                st.markdown("#### Welcome Back")
                with st.form("login_form", clear_on_submit=False):
                    login_id = st.text_input("Username or Email", placeholder="e.g., minu or minu@example.com")
                    login_pw = st.text_input("Password", type="password", placeholder="Enter your password")
                    login_submitted = st.form_submit_button("🔑 Sign In to Workspace", type="primary", width="stretch")

                if login_submitted:
                    ok, msg, user_dict = authenticate_user(login_id, login_pw)
                    if ok and user_dict is not None:
                        _hydrate_user_workspace(user_dict)
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            with tab_signup:
                st.markdown("#### Create Your Account")
                with st.form("signup_form", clear_on_submit=False):
                    su_name = st.text_input("Full Name", placeholder="e.g., Minu Nair")
                    su_username = st.text_input("Username", placeholder="3–32 chars (letters, numbers, _ . -)")
                    su_email = st.text_input("Email Address", placeholder="you@example.com")
                    su_pw = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                    su_pw2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    signup_submitted = st.form_submit_button("✨ Create Account & Enter", type="primary", width="stretch")

                if signup_submitted:
                    if su_pw != su_pw2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user_dict = register_user(su_username, su_email, su_name, su_pw)
                        if ok and user_dict is not None:
                            _hydrate_user_workspace(user_dict)
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


# ---------------------------------------------------------------------------
# Navigation Pages (AI Analyst & Dashboard is the #1 First Option)
# ---------------------------------------------------------------------------

PAGES = [
    ("🤖 AI Analyst & Dashboard", "AI Analyst & Dashboard"),
    ("🔎 Dataset Explorer", "Dataset Explorer"),
    ("🧹 Data Cleaning", "Data Cleaning"),
    ("📈 Visualization Studio", "Visualization Studio"),
    ("🧠 Machine Learning", "Machine Learning"),
    ("📄 Executive Reports", "Executive Reports"),
]

PAGE_META = {
    "🤖 AI Analyst & Dashboard": (
        "AI-First Workspace · Zero Manual Work",
        "AI Analyst Chat & Executive Dashboard",
        "Chat directly with your data, access saved files & previous chats, or run 1-Click Full Auto-Pilot.",
    ),
    "🔎 Dataset Explorer": (
        "Data Profiling",
        "Dataset Explorer & Schema Audit",
        "Inspect records, column data types, missingness patterns, duplicates, and distributions.",
    ),
    "🧹 Data Cleaning": (
        "Data Preparation",
        "Automated Cleaning Pipeline",
        "Non-destructive deduplication, imputation, column pruning, and IQR outlier handling.",
    ),
    "📈 Visualization Studio": (
        "Visual Analytics",
        "Interactive Chart Studio",
        "Smart chart recommendations and customizable multi-axis Plotly visualizations.",
    ),
    "🧠 Machine Learning": (
        "Predictive Modeling",
        "AutoML Benchmarking",
        "Leakage-free Scikit-learn pipelines with automated preprocessing and evaluation.",
    ),
    "📄 Executive Reports": (
        "Deliverables",
        "Automated PDF Report Builder",
        "Compile diagnostics, charts, statistical tables, and ML findings into a shareable PDF.",
    ),
}


# ---------------------------------------------------------------------------
# Reusable AI Chat Component (Embedded on Dashboard #1 & Persisted)
# ---------------------------------------------------------------------------


def _render_embedded_ai_chat(df: pd.DataFrame) -> None:
    """Render the interactive AI Analyst Chat directly on the Dashboard with SQLite persistence."""
    user = st.session_state.get("current_user")
    dataset_name = st.session_state.get("dataset_name")

    hdr_col, mode_col, clr_col = st.columns([2.2, 2.2, 0.9])
    with hdr_col:
        _render_section_heading("🤖 AI Data Analyst Chat", "Persisted to your account")
    with mode_col:
        if is_api_key_configured():
            st.caption("🟢 Live Groq LLM (`openai/gpt-oss-20b`) + 9 Validated Pandas Tools")
        else:
            st.caption("🟡 Instant Local Pandas Tool Engine active (add `GROQ_API_KEY` in `.env` for full LLM mode)")
    with clr_col:
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state["chat_history"] = []
            if user is not None:
                clear_user_chat_history(user["id"], dataset_name=dataset_name)
            st.rerun()

    smart_prompts = _build_smart_prompts(df)
    triggered_prompt: str | None = None
    with st.expander("💡 Smart Dataset-Aware Prompts (1-Click Analysis)", expanded=len(st.session_state["chat_history"]) == 0):
        with st.container(key="smart_prompts_grid"):
            q_cols = st.columns(3)
            for idx, q_text in enumerate(smart_prompts):
                with q_cols[idx % 3]:
                    if st.button(q_text, key=f"dash_suggest_q_{idx}", width="stretch"):
                        triggered_prompt = q_text

    for msg_idx, msg in enumerate(st.session_state["chat_history"]):
        with st.chat_message(msg["role"]):
            meta_parts = []
            if msg.get("dataset_name"):
                meta_parts.append(f"Dataset: `{msg['dataset_name']}`")
            if msg.get("created_at"):
                meta_parts.append(msg["created_at"])
            if meta_parts and msg["role"] == "user":
                st.caption(" · ".join(meta_parts))
            st.markdown(msg["content"])
            for c_idx, fig in enumerate(msg.get("charts", [])):
                st.plotly_chart(fig, width="stretch", key=f"dash_hist_chart_{msg_idx}_{c_idx}")
            if msg.get("tool_trace"):
                with st.expander("🛠️ Executed Analysis Tools"):
                    for step in msg["tool_trace"]:
                        st.markdown(
                            f"**Iteration {step['iteration']} — `{step['tool']}`** | Args: `{step['arguments']}`"
                        )

    user_input = st.chat_input("Ask your AI Data Analyst anything (e.g., 'Compare revenue by region' or 'Identify outliers')")
    prompt = triggered_prompt or user_input

    if prompt:
        user_msg = {
            "role": "user",
            "content": prompt,
            "dataset_name": dataset_name,
        }
        st.session_state["chat_history"].append(user_msg)
        if user is not None:
            save_chat_message(
                user_id=user["id"],
                role="user",
                content=prompt,
                dataset_name=dataset_name,
            )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running validated Pandas tools & generating insights..."):
                agent = DataAnalystAgent()
                history_for_llm = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state["chat_history"][:-1]
                ]
                result = agent.run_query(prompt, df, chat_history=history_for_llm)

            st.markdown(result["answer"])
            for c_idx, fig in enumerate(result["charts"]):
                st.plotly_chart(
                    fig,
                    width="stretch",
                    key=f"dash_new_chart_{len(st.session_state['chat_history'])}_{c_idx}",
                )

            if result["tool_trace"]:
                with st.expander("🛠️ Executed Analysis Tools"):
                    for step in result["tool_trace"]:
                        st.markdown(
                            f"**Iteration {step['iteration']} — `{step['tool']}`** | Args: `{step['arguments']}`"
                        )

        assistant_msg = {
            "role": "assistant",
            "content": result["answer"],
            "charts": result["charts"],
            "tool_trace": result["tool_trace"],
            "dataset_name": dataset_name,
        }
        st.session_state["chat_history"].append(assistant_msg)
        if user is not None:
            save_chat_message(
                user_id=user["id"],
                role="assistant",
                content=result["answer"],
                dataset_name=dataset_name,
                charts=result["charts"],
                tool_trace=result["tool_trace"],
            )


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------


def _render_dashboard_page() -> None:
    active_df = get_active_df()
    user = st.session_state.get("current_user")

    if active_df is None:
        st.markdown(
            """
            <div class="welcome-hero">
                <div class="page-eyebrow">Automated Analytics &amp; AI Engineering Platform</div>
                <h2 class="welcome-title">Zero-Manual-Work Data Analysis &amp; AI Analyst Workspace</h2>
                <p class="welcome-desc">
                    Upload any <code>.csv</code>, <code>.xlsx</code>, or <code>.xls</code> dataset in the sidebar—or launch
                    the sample dataset below—to chat immediately with your data, compute a 0–100 Data Health Score,
                    and execute end-to-end cleaning, visualizations, AutoML, and PDF reporting in a single click.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cta_col, _ = st.columns([1.3, 2.1])
        with cta_col:
            if SAMPLE_DATA_PATH.exists():
                if st.button("🚀 Load Sample Retail Sales Dataset", type="primary", width="stretch"):
                    try:
                        _load_uploaded_bytes(
                            SAMPLE_DATA_PATH.read_bytes(), SAMPLE_DATA_PATH.name, save_upload=False
                        )
                        st.session_state["last_upload_sig"] = "sample_loaded"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load sample dataset: {exc}")

        if user is not None:
            _render_recent_files_cards(user["id"])

            if st.session_state.get("chat_history"):
                with st.expander("💬 Previous Chat History from Your Account", expanded=True):
                    for msg_idx, msg in enumerate(st.session_state["chat_history"][-10:]):
                        with st.chat_message(msg["role"]):
                            if msg.get("dataset_name") or msg.get("created_at"):
                                st.caption(
                                    f"Dataset: `{msg.get('dataset_name') or 'Session'}` · {msg.get('created_at', '')}"
                                )
                            st.markdown(msg["content"])
                            for c_idx, fig in enumerate(msg.get("charts", [])):
                                st.plotly_chart(fig, width="stretch", key=f"empty_hist_chart_{msg_idx}_{c_idx}")

        _render_section_heading("What Makes This Project Special", "4 Core Engineering Pillars")
        _render_specialities_grid()
        return

    # Loaded State: 1) KPI Health Strip
    profile = get_dataset_profile(active_df)
    col_types = profile["column_types"]
    outliers_info = detect_outliers_iqr(active_df)
    health = compute_data_health_score(active_df)
    health_accent = "#10B981" if health["score"] >= 84 else ("#F59E0B" if health["score"] >= 65 else "#F43F5E")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi_card(
            "Data Health Score",
            f"{health['score']}/100",
            f"Grade {health['grade']} · {health['status']}",
            health_accent,
        )
    with c2:
        _render_kpi_card("Total Rows", f"{profile['rows']:,}", f"Memory: {profile['memory_mb']} MB", "#6366F1")
    with c3:
        _render_kpi_card(
            "Columns",
            f"{profile['columns']}",
            f"{len(col_types['numerical'])} Num · {len(col_types['categorical'])} Cat · {len(col_types['datetime'])} Date",
            "#06B6D4",
        )
    with c4:
        miss_accent = "#10B981" if profile["total_missing"] == 0 else "#F59E0B"
        _render_kpi_card(
            "Completeness",
            f"{health['completeness_pct']}%",
            f"{profile['total_missing']:,} missing cells",
            miss_accent,
        )
    with c5:
        dup_accent = "#10B981" if profile["duplicate_rows"] == 0 else "#F59E0B"
        _render_kpi_card(
            "Duplicates & Outliers",
            f"{profile['duplicate_rows']:,} / {outliers_info['total_outlier_rows']:,}",
            "Duplicate rows / IQR outlier rows",
            dup_accent,
        )

    # 2) 1-Click Zero-Manual-Work Auto-Pilot Bar
    ap_col1, ap_col2 = st.columns([2.4, 1.1], vertical_alignment="center")
    with ap_col1:
        st.markdown(
            """
            <div class="autopilot-banner">
                <div class="autopilot-title">⚡ 1-Click Full Auto-Pilot (Reduce Manual Work)</div>
                <div class="autopilot-sub">
                    Automatically cleans missing values, duplicates &amp; outliers, builds top 3 charts,
                    trains &amp; benchmarks AutoML models, and compiles a ready-to-download Executive PDF.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ap_col2:
        if st.button("⚡ Run 1-Click Auto-Pilot", type="primary", width="stretch"):
            with st.spinner("Running Auto-Clean, Auto-Visuals, AutoML & PDF Report..."):
                _run_autopilot_pipeline()
            st.rerun()

    ap_summary = st.session_state.get("autopilot_summary")
    if ap_summary is not None:
        pdf_out = st.session_state.get("pdf_report")
        s1, s2 = st.columns([2.6, 1], vertical_alignment="center")
        with s1:
            st.success(
                f"Auto-Pilot Complete: Fixed **{ap_summary['missing_fixed']:,}** missing cells, "
                f"removed **{ap_summary['duplicates_removed']:,}** duplicate(s), generated **{ap_summary['charts_generated']}** charts · "
                f"**AutoML:** {ap_summary['ml_note']}"
            )
        with s2:
            if pdf_out is not None:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_out["pdf_bytes"],
                    file_name=f"AI_Analyst_Report_{Path(st.session_state.get('dataset_name') or 'dataset').stem}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

    # 3) Collapsible Executive Overview, Recent Files & Specialities
    with st.expander(
        "📊 Insights, Visual Snapshot, Recent Uploaded Files & Specialities",
        expanded=len(st.session_state["chat_history"]) == 0,
    ):
        tab_ins, tab_vis, tab_prev, tab_files, tab_spec = st.tabs(
            ["💡 Insights & Health", "📈 Visual Snapshot", "📋 Data Preview", "📁 Recent Files", "🌟 Specialities"]
        )

        with tab_ins:
            insights = compute_deterministic_insights(active_df)
            in_cols = st.columns(2)
            for idx, ins in enumerate(insights):
                with in_cols[idx % 2]:
                    st.markdown(
                        f'<div class="insight-card"><span class="insight-index">0{idx + 1}</span><span>{html.escape(str(ins))}</span></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("**Health Recommendations:** " + " · ".join(health["recommendations"]))

        with tab_vis:
            auto_charts = st.session_state.get("autopilot_charts") or []
            if auto_charts:
                v_cols = st.columns(min(2, len(auto_charts)))
                for idx, (_, fig) in enumerate(auto_charts[:2]):
                    with v_cols[idx]:
                        st.plotly_chart(fig, width="stretch", key=f"dash_ap_chart_{idx}")
            else:
                recs = recommend_charts(active_df)
                if recs:
                    top_rec = recs[0]
                    fig, err = create_plotly_chart(
                        active_df,
                        chart_type=top_rec["chart_type"],
                        x=top_rec.get("x"),
                        y=top_rec.get("y"),
                        color=top_rec.get("color"),
                        agg_func=top_rec.get("agg_func", "sum"),
                        title=top_rec.get("title"),
                    )
                    if fig is not None:
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.warning(err or "No chart preview available.")
                else:
                    st.info("Upload a dataset with numeric or categorical columns to preview charts.")

        with tab_prev:
            st.dataframe(active_df.head(10), width="stretch", height=320)

        with tab_files:
            if user is not None:
                _render_recent_files_cards(user["id"])

        with tab_spec:
            _render_specialities_grid()

    # 4) Embedded AI Analyst Chat directly on the Dashboard
    _render_embedded_ai_chat(active_df)


def _render_explorer_page() -> None:
    if not _require_dataset_notice():
        return
    df = get_active_df()
    assert df is not None

    profile = get_dataset_profile(df)
    num_stats, cat_stats = get_descriptive_statistics(df)
    schema_df = pd.DataFrame(profile["column_details"])
    if "Sample Value" in schema_df.columns:
        schema_df["Sample Value"] = schema_df["Sample Value"].astype(str)

    tab_preview, tab_quality, tab_stats = st.tabs(
        ["🗂️ Data Preview & Schema", "⚠️ Missingness & Duplicates", "📊 Descriptive Statistics"]
    )

    with tab_preview:
        with st.container(border=True):
            ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.2, 1.8])
            with ctrl1:
                preview_mode = st.radio("View Mode", ["Top Rows", "Bottom Rows", "Random Sample"], horizontal=True)
            with ctrl2:
                n_rows = st.slider("Row count", min_value=5, max_value=min(100, len(df)), value=min(15, len(df)))
            with ctrl3:
                selected_cols = st.multiselect(
                    "Filter columns (leave empty for all)",
                    options=list(df.columns),
                    default=[],
                )

            display_df = df[selected_cols] if selected_cols else df
            if preview_mode == "Top Rows":
                st.dataframe(display_df.head(n_rows), width="stretch")
            elif preview_mode == "Bottom Rows":
                st.dataframe(display_df.tail(n_rows), width="stretch")
            else:
                st.dataframe(display_df.sample(n=n_rows, random_state=42), width="stretch")

        _render_section_heading("Column Schema & Inferred Types", f"{len(schema_df)} columns")
        st.dataframe(schema_df, width="stretch", hide_index=True)

    with tab_quality:
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            with st.container(border=True):
                _render_section_heading("Missing Values Audit", f"{profile['total_missing']:,} total cells")
                missing_df = schema_df[schema_df["Missing Count"] > 0][["Column", "Missing Count", "Missing %"]]
                if missing_df.empty:
                    st.success("Zero missing values found across all columns.")
                else:
                    st.dataframe(missing_df, width="stretch", hide_index=True)
                    fig_miss = px.bar(
                        missing_df,
                        x="Column",
                        y="Missing %",
                        color="Missing %",
                        color_continuous_scale="Purples",
                    )
                    apply_plotly_theme(fig_miss, "Missing Percentage by Column")
                    st.plotly_chart(fig_miss, width="stretch")

        with col_right:
            with st.container(border=True):
                _render_section_heading("Duplicate Records", f"{profile['duplicate_rows']:,} rows")
                dup_mask = df.duplicated(keep=False)
                if profile["duplicate_rows"] == 0:
                    st.success("No duplicate records detected.")
                else:
                    st.warning(
                        f"Detected **{profile['duplicate_rows']:,}** duplicate row(s) ({profile['duplicate_pct']}%)."
                    )
                    st.dataframe(df[dup_mask].head(25), width="stretch")

    with tab_stats:
        _render_section_heading("Numerical Summary Statistics", "Central tendency & dispersion")
        if num_stats.empty:
            st.info("No numerical columns found.")
        else:
            st.dataframe(num_stats, width="stretch")

        _render_section_heading("Categorical & Boolean Summary", "Cardinality & top values")
        if cat_stats.empty:
            st.info("No categorical or boolean columns found.")
        else:
            st.dataframe(cat_stats, width="stretch", hide_index=True)


def _render_cleaning_page() -> None:
    if not _require_dataset_notice():
        return
    raw_df = st.session_state["raw_df"]
    assert raw_df is not None

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            _render_section_heading("Duplicates & Missing Value Imputation", "Step 1")
            remove_dups = st.checkbox("Remove exact duplicate rows", value=True)
            num_strategy = st.selectbox(
                "Numerical missing value strategy",
                options=["median", "mean", "mode", "constant", "ffill", "bfill", "drop_rows", "none"],
                index=0,
            )
            const_num = 0.0
            if num_strategy == "constant":
                const_num = st.number_input("Constant fill value (numerical)", value=0.0)

            cat_strategy = st.selectbox(
                "Categorical missing value strategy",
                options=["mode", "constant", "ffill", "bfill", "drop_rows", "none"],
                index=0,
            )
            const_cat = "Unknown"
            if cat_strategy == "constant":
                const_cat = st.text_input("Constant fill value (categorical)", value="Unknown")

    with col2:
        with st.container(border=True):
            _render_section_heading("Column Pruning & Outlier Treatment", "Step 2")
            drop_missing_pct = st.slider(
                "Drop columns with missing % ≥ (0 = disabled)",
                min_value=0,
                max_value=95,
                value=0,
                step=5,
            )
            outlier_action = st.selectbox(
                "Outlier handling (IQR rule)",
                options=["none", "cap", "remove"],
                format_func=lambda v: {
                    "none": "Detect only (do not modify)",
                    "cap": "Cap / Winsorize to IQR bounds",
                    "remove": "Remove outlier rows",
                }[v],
            )
            iqr_mult = st.slider("IQR multiplier threshold", min_value=1.0, max_value=3.0, value=1.5, step=0.25)

    with st.expander("🔍 Preview Detected Outliers (IQR) on Original Dataset", expanded=False):
        outlier_preview = detect_outliers_iqr(raw_df, multiplier=iqr_mult)
        if not outlier_preview["columns"]:
            st.info("No numerical columns available for outlier detection.")
        else:
            out_rows = [
                {
                    "Column": col,
                    "Outlier Count": info["outlier_count"],
                    "Outlier %": info["outlier_pct"],
                    "Lower Bound": info["lower_bound"],
                    "Upper Bound": info["upper_bound"],
                }
                for col, info in outlier_preview["columns"].items()
            ]
            st.dataframe(pd.DataFrame(out_rows), width="stretch", hide_index=True)

    if st.button("✨ Apply Data Cleaning Pipeline", type="primary"):
        try:
            cleaned_df, report = clean_dataset(
                raw_df,
                remove_duplicates=remove_dups,
                numeric_missing_strategy=num_strategy,
                categorical_missing_strategy=cat_strategy,
                constant_numeric_fill=float(const_num),
                constant_categorical_fill=const_cat,
                drop_high_missing_cols_pct=float(drop_missing_pct) if drop_missing_pct > 0 else None,
                outlier_action=outlier_action,
                iqr_multiplier=float(iqr_mult),
            )
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["use_cleaned"] = True
            st.session_state["cleaning_report"] = report
            st.success("Cleaning completed! Active workspace dataset switched to the cleaned copy.")
        except DatasetValidationError as exc:
            st.error(str(exc))

    if st.session_state["cleaning_report"] is not None and st.session_state["cleaned_df"] is not None:
        report = st.session_state["cleaning_report"]
        cleaned_df = st.session_state["cleaned_df"]
        before, after = report["before"], report["after"]

        _render_section_heading("Before vs. After Impact", "Non-destructive comparison")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            diff_r = after["rows"] - before["rows"]
            _render_kpi_card("Rows", f"{after['rows']:,}", f"Before: {before['rows']:,} ({diff_r:+,})", "#6366F1")
        with m2:
            diff_c = after["columns"] - before["columns"]
            _render_kpi_card("Columns", f"{after['columns']}", f"Before: {before['columns']} ({diff_c:+d})", "#06B6D4")
        with m3:
            diff_m = after["missing_cells"] - before["missing_cells"]
            _render_kpi_card("Missing Cells", f"{after['missing_cells']:,}", f"Before: {before['missing_cells']:,} ({diff_m:+,})", "#10B981")
        with m4:
            diff_d = after["duplicate_rows"] - before["duplicate_rows"]
            _render_kpi_card("Duplicates", f"{after['duplicate_rows']:,}", f"Before: {before['duplicate_rows']:,} ({diff_d:+,})", "#10B981")
        with m5:
            diff_o = after["outlier_rows"] - before["outlier_rows"]
            _render_kpi_card("Outlier Rows", f"{after['outlier_rows']:,}", f"Before: {before['outlier_rows']:,} ({diff_o:+,})", "#8B5CF6")

        col_log, col_export = st.columns([1.4, 1], gap="medium")
        with col_log:
            with st.container(border=True):
                _render_section_heading("Execution Log", f"{len(report['actions'])} step(s)")
                for idx, act in enumerate(report["actions"], start=1):
                    st.markdown(f"**{idx}.** {act}")
        with col_export:
            with st.container(border=True):
                _render_section_heading("Export Cleaned Dataset", "UTF-8 CSV")
                st.write(f"Ready to download **{len(cleaned_df):,} rows × {cleaned_df.shape[1]} columns**.")
                csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Cleaned CSV",
                    data=csv_bytes,
                    file_name=f"cleaned_{Path(st.session_state['dataset_name'] or 'dataset').stem}.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )


def _render_visualization_page() -> None:
    if not _require_dataset_notice():
        return
    df = get_active_df()
    assert df is not None

    _render_section_heading("Smart Chart Recommendations", "Tailored to detected column types")
    recs = recommend_charts(df)
    if recs:
        if st.session_state.get("viz_selected_fig") is None:
            top = recs[0]
            auto_fig, _ = create_plotly_chart(
                df,
                chart_type=top["chart_type"],
                x=top.get("x"),
                y=top.get("y"),
                color=top.get("color"),
                agg_func=top.get("agg_func", "sum"),
                title=top.get("title"),
            )
            if auto_fig is not None:
                st.session_state["viz_selected_fig"] = auto_fig

        rec_cols = st.columns(min(3, len(recs)))
        for idx, rec in enumerate(recs[:3]):
            with rec_cols[idx]:
                chart_label = html.escape(CHART_LABELS.get(rec["chart_type"], rec["chart_type"]))
                rec_title = html.escape(rec["title"])
                rec_reason = html.escape(rec["reason"])
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <span class="rec-badge">{chart_label}</span>
                        <div class="rec-title">{rec_title}</div>
                        <div class="rec-reason">{rec_reason}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Render Chart", key=f"rec_btn_{idx}", width="stretch"):
                    fig_rec, err_rec = create_plotly_chart(
                        df,
                        chart_type=rec["chart_type"],
                        x=rec.get("x"),
                        y=rec.get("y"),
                        color=rec.get("color"),
                        agg_func=rec.get("agg_func", "sum"),
                        title=rec.get("title"),
                    )
                    if fig_rec:
                        st.session_state["viz_selected_fig"] = fig_rec
                    else:
                        st.error(err_rec)

    _render_section_heading("Custom Chart Builder", "Configure axes, grouping & aggregation")
    all_cols = list(df.columns)
    col_types = detect_column_types(df)
    num_cols = col_types["numerical"]

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            chart_type = st.selectbox(
                "Chart Type",
                options=SUPPORTED_CHART_TYPES,
                format_func=lambda t: CHART_LABELS.get(t, t.title()),
            )
        with c2:
            x_col = st.selectbox("X-Axis / Category", options=["(None)"] + all_cols, index=1 if all_cols else 0)
        with c3:
            default_y_idx = (all_cols.index(num_cols[0]) + 1) if num_cols else 0
            y_col = st.selectbox("Y-Axis (Numerical)", options=["(None)"] + all_cols, index=default_y_idx)
        with c4:
            color_col = st.selectbox("Color / Group (Optional)", options=["(None)"] + all_cols, index=0)

        c5, c6, c7 = st.columns([1, 1, 2])
        with c5:
            agg_func = st.selectbox("Aggregation (Bar/Line/Pie)", options=["sum", "mean", "median", "count", "max", "min"])
        with c6:
            top_n = st.slider("Max Categories (Top N)", min_value=5, max_value=30, value=15)
        with c7:
            custom_title = st.text_input("Custom Chart Title (optional)", value="")

        if st.button("📊 Generate Interactive Chart", type="primary"):
            fig, err = create_plotly_chart(
                df,
                chart_type=chart_type,
                x=None if x_col == "(None)" else x_col,
                y=None if y_col == "(None)" else y_col,
                color=None if color_col == "(None)" else color_col,
                agg_func=agg_func,
                title=custom_title.strip() or None,
                top_n=top_n,
            )
            if err:
                st.error(err)
            elif fig is not None:
                st.session_state["viz_selected_fig"] = fig

    active_fig = st.session_state.get("viz_selected_fig")
    if active_fig is not None:
        with st.container(border=True):
            st.plotly_chart(active_fig, width="stretch")
            dl1, dl2, _ = st.columns([1.2, 1.4, 2])
            with dl1:
                png_bytes = export_plotly_png_bytes(active_fig)
                if png_bytes:
                    st.download_button(
                        "⬇️ Export PNG",
                        data=png_bytes,
                        file_name="chart.png",
                        mime="image/png",
                        width="stretch",
                    )
                else:
                    st.caption("Use the camera icon in the chart toolbar above to save a PNG.")
            with dl2:
                html_bytes = active_fig.to_html(include_plotlyjs="cdn").encode("utf-8")
                st.download_button(
                    "⬇️ Export Interactive HTML",
                    data=html_bytes,
                    file_name="interactive_chart.html",
                    mime="text/html",
                    width="stretch",
                )


def _render_ml_page() -> None:
    if not _require_dataset_notice():
        return
    df = get_active_df()
    assert df is not None

    with st.container(border=True):
        _render_section_heading(
            "Pipeline Configuration",
            "Train/test split before fitting imputers, scalers & encoders",
        )
        default_target = _pick_best_ml_target(df)
        default_target_idx = list(df.columns).index(default_target)

        col1, col2, col3 = st.columns([1.4, 1, 1])
        with col1:
            target_col = st.selectbox("Target Column", options=list(df.columns), index=default_target_idx)
        suggested_task = suggest_task_type(df, target_col)
        with col2:
            task_type = st.radio(
                "Task Type",
                options=["Classification", "Regression"],
                index=0 if suggested_task == "Classification" else 1,
                horizontal=True,
                help=f"Auto-suggested based on '{target_col}': {suggested_task}",
            )
        with col3:
            test_size = st.slider("Test Split Size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

        default_features, excluded_notes = get_default_feature_columns(df, target_col)
        available_features = [c for c in df.columns if c != target_col]
        selected_features = st.multiselect(
            "Feature Columns (Identifier & high-cardinality columns auto-excluded)",
            options=available_features,
            default=default_features,
        )
        if excluded_notes:
            st.caption(f"Auto-excluded columns: {', '.join(excluded_notes)}")

        if st.button("🚀 Train & Compare Models", type="primary"):
            with st.spinner("Training models inside leakage-free Scikit-learn pipelines..."):
                try:
                    ml_res = train_and_evaluate_models(
                        df=df,
                        target_col=target_col,
                        task_type=task_type,
                        feature_cols=selected_features,
                        test_size=test_size,
                    )
                    st.session_state["ml_results"] = ml_res
                except MLTrainingError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Model training failed: {exc}")

    ml_res = st.session_state.get("ml_results")
    if ml_res is not None:
        best_name = ml_res["best_model_name"]
        metric_col = "F1-Score" if ml_res["task_type"] == "Classification" else "R2 Score"
        results_df = ml_res["results_df"]
        best_score = results_df.loc[results_df["Model"] == best_name, metric_col].values[0]

        st.markdown(
            f"""
            <div class="spotlight-card">
                <div>
                    <div class="spotlight-label">Best Performing Pipeline · {html.escape(ml_res['task_type'])}</div>
                    <div class="spotlight-value">{html.escape(best_name)}</div>
                </div>
                <div class="header-badges">
                    <span class="mini-pill">Target: {html.escape(ml_res['target_column'])}</span>
                    <span class="mini-pill mini-pill-emerald">{metric_col}: {best_score:.4f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _render_section_heading("Model Benchmark Leaderboard", f"{len(results_df)} models evaluated")
        st.dataframe(results_df, width="stretch", hide_index=True)

        fig_ml = px.bar(
            results_df,
            x="Model",
            y=metric_col,
            color="Model",
            text_auto=".4f",
            color_discrete_sequence=["#6366F1", "#06B6D4", "#8B5CF6", "#10B981"],
        )
        fig_ml.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
        apply_plotly_theme(fig_ml, f"Model Benchmark Comparison ({metric_col})")

        if ml_res["task_type"] == "Classification" and ml_res["confusion_matrices"]:
            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                st.plotly_chart(fig_ml, width="stretch")
            with c_right:
                cm = ml_res["confusion_matrices"][best_name]
                labels = ml_res["class_names"]
                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    text_auto=True,
                    color_continuous_scale="Purples",
                    labels=dict(x="Predicted Label", y="True Label", color="Count"),
                )
                apply_plotly_theme(fig_cm, f"Confusion Matrix — {best_name}")
                st.plotly_chart(fig_cm, width="stretch")
        else:
            st.plotly_chart(fig_ml, width="stretch")

        _render_section_heading("Evaluation & Reliability Notes")
        st.info(ml_res["explanation"])

        if ml_res.get("saved_model_path"):
            st.caption(f"Best fitted pipeline serialized to `{ml_res['saved_model_path']}`")


def _render_reports_page() -> None:
    if not _require_dataset_notice():
        return
    df = get_active_df()
    assert df is not None

    ml_res = st.session_state.get("ml_results")

    with st.container(border=True):
        _render_section_heading("Report Contents & Configuration", "ReportLab PDF Export")
        col_info, col_opts = st.columns([1.3, 1], gap="medium")
        with col_info:
            st.markdown(
                """
                **Included Sections:**
                - Dataset dimensions, memory footprint & column schema
                - Data quality diagnostics (missing cells, duplicates, outliers)
                - Descriptive statistics & deterministic analytical insights
                - Embedded high-DPI Matplotlib / Seaborn visualizations
                """
            )
            if ml_res:
                st.success(
                    f"ML benchmarks for `{ml_res['target_column']}` ({ml_res['task_type']}) will be included."
                )
            else:
                st.info("Optional: Train models on Machine Learning or run 1-Click Auto-Pilot to include ML benchmarks.")

        with col_opts:
            include_ai_summary = st.checkbox(
                "Enrich insights with Groq AI Agent",
                value=is_api_key_configured(),
                disabled=not is_api_key_configured(),
                help="Requires GROQ_API_KEY configured in AI_Data_Analyst_Agent/.env",
            )

            if st.button("📑 Generate PDF Report", type="primary", width="stretch"):
                insights_list: List[str] = compute_deterministic_insights(df)
                if include_ai_summary and is_api_key_configured():
                    with st.spinner("Generating AI analyst insights and compiling PDF..."):
                        agent = DataAnalystAgent()
                        ai_resp = agent.run_query(
                            "Provide 4 concise, data-backed executive bullet insights summarizing this dataset.",
                            df,
                        )
                        if not ai_resp.get("error") and ai_resp.get("answer"):
                            insights_list.append(f"AI Analyst Summary: {ai_resp['answer']}")

                with st.spinner("Rendering charts and building PDF report..."):
                    report_out = generate_pdf_report(
                        df=df,
                        dataset_name=st.session_state.get("dataset_name") or "Uploaded Dataset",
                        ml_results=ml_res,
                        custom_insights=insights_list,
                        save_to_disk=True,
                    )
                    st.session_state["pdf_report"] = report_out
                    st.success(f"PDF Report saved to `{report_out['saved_path']}`")

            pdf_out = st.session_state.get("pdf_report")
            if pdf_out is not None:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_out["pdf_bytes"],
                    file_name=f"AI_Analyst_Report_{Path(st.session_state.get('dataset_name') or 'dataset').stem}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="AI Data Analyst Agent",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_db()
    _init_session_state()

    current_user = st.session_state.get("current_user")
    if current_user is None:
        _render_auth_screen()
        return

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-icon">🤖</div>
                <div>
                    <div class="brand-name">AI Data Analyst</div>
                    <div class="brand-tag">Zero-Manual-Work BI &amp; ML</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        initials = "".join(part[0].upper() for part in (current_user["full_name"] or current_user["username"]).split()[:2]) or "U"
        st.markdown(
            f"""
            <div class="user-profile-card">
                <div class="user-avatar">{html.escape(initials)}</div>
                <div>
                    <div class="user-meta-name">{html.escape(current_user['full_name'])}</div>
                    <div class="user-meta-handle">@{html.escape(current_user['username'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚪 Sign Out", key="logout_btn", width="stretch"):
            _logout_user()
            st.rerun()

        st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
        with st.container(key="workspace_nav"):
            for page_key, page_label in PAGES:
                is_active = st.session_state["active_page"] == page_key
                if st.button(
                    page_key,
                    key=f"nav_btn_{page_label}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = page_key
                    st.rerun()

        st.markdown('<div class="sidebar-section-label">Upload Dataset</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx", "xls"],
            help="Maximum file size: 50 MB",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            upload_sig = f"{current_user['id']}:{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state["last_upload_sig"] != upload_sig:
                try:
                    _load_uploaded_bytes(uploaded_file.getvalue(), uploaded_file.name, save_upload=True)
                    st.session_state["last_upload_sig"] = upload_sig
                    st.success(f"Saved & loaded `{uploaded_file.name}`")
                except DatasetValidationError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error loading file: {exc}")

        recent_files = list_user_files(current_user["id"], limit=6)
        if recent_files:
            st.markdown('<div class="sidebar-section-label">Recent Uploaded Files</div>', unsafe_allow_html=True)
            with st.container(key="recent_files_list"):
                for rf in recent_files:
                    is_curr = st.session_state.get("active_file_id") == rf["id"]
                    f_col, del_col = st.columns([4.2, 1])
                    with f_col:
                        short_name = rf["filename"] if len(rf["filename"]) <= 20 else rf["filename"][:17] + "..."
                        if st.button(
                            f"{'🟢' if is_curr else '📄'} {short_name}",
                            key=f"sb_file_{rf['id']}",
                            type="primary" if is_curr else "secondary",
                            help=f"{rf['filename']} ({rf['rows_count']:,} rows × {rf['cols_count']} cols)",
                            width="stretch",
                        ):
                            loaded = read_user_file_bytes(current_user["id"], rf["id"])
                            if loaded is not None:
                                fname, fbytes = loaded
                                _load_uploaded_bytes(fbytes, fname, save_upload=False, file_id=rf["id"])
                                st.rerun()
                            else:
                                st.error("File missing on disk.")
                    with del_col:
                        if st.button("✕", key=f"sb_del_{rf['id']}", help="Remove saved file"):
                            delete_user_file(current_user["id"], rf["id"])
                            if st.session_state.get("active_file_id") == rf["id"]:
                                st.session_state["active_file_id"] = None
                            st.rerun()

        if st.session_state["raw_df"] is not None:
            active_df = get_active_df()
            assert active_df is not None
            ds_name = html.escape(st.session_state["dataset_name"] or "Dataset")
            is_cleaned = bool(st.session_state["use_cleaned"] and st.session_state["cleaned_df"] is not None)
            mode_pill = (
                '<span class="mini-pill mini-pill-emerald">Cleaned</span>'
                if is_cleaned
                else '<span class="mini-pill mini-pill-indigo">Original</span>'
            )
            st.markdown(
                f"""
                <div class="sidebar-dataset-card">
                    <div class="sidebar-dataset-title">{ds_name}</div>
                    <div class="sidebar-dataset-meta">
                        <span class="mini-pill">{active_df.shape[0]:,} rows</span>
                        <span class="mini-pill">{active_df.shape[1]} cols</span>
                        {mode_pill}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.session_state["cleaned_df"] is not None:
                use_cleaned = st.toggle(
                    "Use Cleaned Dataset",
                    value=st.session_state["use_cleaned"],
                    help="Switch between the original dataset and your cleaned copy.",
                )
                st.session_state["use_cleaned"] = use_cleaned

        st.markdown('<div class="sidebar-section-label">Engine Status</div>', unsafe_allow_html=True)
        if is_api_key_configured():
            st.markdown(
                '<div class="status-banner"><span class="status-dot status-dot-ok"></span><span>Groq LLM + Pandas Tools</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-banner"><span class="status-dot status-dot-warn"></span><span>Local Pandas Engine (Add key in .env)</span></div>',
                unsafe_allow_html=True,
            )

    selected_page = st.session_state["active_page"]
    eyebrow, page_title, page_sub = PAGE_META[selected_page]
    _render_page_header(eyebrow, page_title, page_sub)

    if selected_page == "🤖 AI Analyst & Dashboard":
        _render_dashboard_page()
    elif selected_page == "🔎 Dataset Explorer":
        _render_explorer_page()
    elif selected_page == "🧹 Data Cleaning":
        _render_cleaning_page()
    elif selected_page == "📈 Visualization Studio":
        _render_visualization_page()
    elif selected_page == "🧠 Machine Learning":
        _render_ml_page()
    elif selected_page == "📄 Executive Reports":
        _render_reports_page()


if __name__ == "__main__":
    main()
