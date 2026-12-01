"""Global CSS, typography, and layout primitives for the PCOS INSIGHT dark healthcare SaaS UI."""

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

HERO_VISUAL_SVG = """
<svg viewBox="0 0 360 250" fill="none" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;">
  <defs>
    <radialGradient id="glowA" cx="50%" cy="45%" r="55%">
      <stop offset="0%" stop-color="#8B7CFF" stop-opacity="0.30"/>
      <stop offset="65%" stop-color="#D99ACB" stop-opacity="0.08"/>
      <stop offset="100%" stop-color="#101116" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#B8A8FF" stop-opacity="0.75"/>
      <stop offset="55%" stop-color="#8B7CFF" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#D99ACB" stop-opacity="0.65"/>
    </linearGradient>
    <linearGradient id="waveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#8B7CFF" stop-opacity="0.2"/>
      <stop offset="50%" stop-color="#B8A8FF" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#D99ACB" stop-opacity="0.85"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="344" height="234" rx="18" fill="#141620" stroke="rgba(184,168,255,0.16)" stroke-width="1"/>
  <circle cx="180" cy="122" r="102" fill="url(#glowA)"/>
  <circle cx="180" cy="122" r="82" stroke="url(#ringGrad)" stroke-width="1" stroke-dasharray="4 6"/>
  <circle cx="180" cy="122" r="56" stroke="rgba(217,154,203,0.32)" stroke-width="1"/>
  <circle cx="180" cy="122" r="30" fill="rgba(139,124,255,0.12)" stroke="#8B7CFF" stroke-width="1.2"/>
  <path d="M46 154 C 92 154, 108 102, 140 108 C 166 113, 174 146, 198 122 C 220 99, 244 76, 274 96 C 296 110, 304 88, 322 86"
        stroke="url(#waveGrad)" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M46 174 C 102 168, 126 142, 166 144 C 204 146, 224 114, 260 124 C 288 132, 304 118, 322 114"
        stroke="rgba(217,154,203,0.45)" stroke-width="1.4" stroke-dasharray="3 4" stroke-linecap="round"/>
  <circle cx="140" cy="108" r="4" fill="#B8A8FF"/>
  <circle cx="198" cy="122" r="4.5" fill="#8B7CFF"/>
  <circle cx="274" cy="96" r="4" fill="#D99ACB"/>
  <rect x="26" y="24" width="118" height="24" rx="12" fill="rgba(29,32,43,0.88)" stroke="rgba(184,168,255,0.22)"/>
  <circle cx="39" cy="36" r="3.5" fill="#8B7CFF"/>
  <text x="49" y="40" fill="#E5E4F0" font-family="Inter, sans-serif" font-size="10" font-weight="600">XAI + ML ENGINE</text>
  <rect x="214" y="198" width="122" height="24" rx="12" fill="rgba(29,32,43,0.88)" stroke="rgba(217,154,203,0.25)"/>
  <text x="228" y="214" fill="#D99ACB" font-family="Inter, sans-serif" font-size="10" font-weight="600">SHAP DIAGNOSTICS</text>
</svg>
"""


def inject_custom_css() -> None:
    """Inject premium dark healthcare analytics SaaS CSS across all pages."""
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        :root {
            --bg-main: #101116;
            --bg-secondary: #171923;
            --bg-card: #1D202B;
            --bg-glass: rgba(29, 32, 43, 0.72);
            --accent-violet: #8B7CFF;
            --accent-lavender: #B8A8FF;
            --accent-pink: #D99ACB;
            --text-main: #F4F3F8;
            --text-muted: #A5A6B5;
            --border-subtle: rgba(184, 168, 255, 0.13);
            --border-strong: rgba(139, 124, 255, 0.32);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-main);
        }

        /* Main app background */
        .stApp {
            background:
                radial-gradient(900px 420px at 82% -8%, rgba(139, 124, 255, 0.09), transparent 60%),
                radial-gradient(700px 360px at 14% 12%, rgba(217, 154, 203, 0.05), transparent 60%),
                #101116;
        }

        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }

        /* Hide default Streamlit multipage sidebar list and header chrome */
        [data-testid="stSidebarNav"] {
            display: none !important;
        }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #13151E 0%, #101116 100%);
            border-right: 1px solid rgba(184, 168, 255, 0.10);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        /* Brand block in sidebar */
        .brand-box {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.75rem 0.75rem 0.95rem 0.75rem;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid rgba(184, 168, 255, 0.11);
        }
        .brand-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            color: #F4F3F8;
            line-height: 1.1;
        }
        .brand-tagline {
            font-size: 0.72rem;
            color: #B8A8FF;
            letter-spacing: 0.04em;
            margin-top: 0.18rem;
        }
        .nav-section-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #7D7F91;
            font-weight: 600;
            padding: 0.45rem 0.6rem 0.3rem 0.6rem;
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] .stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.48rem 0.78rem !important;
            margin-bottom: 0.12rem !important;
            font-size: 0.88rem !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background: transparent !important;
            border: 1px solid transparent !important;
            color: #A5A6B5 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background: rgba(139, 124, 255, 0.09) !important;
            border-color: rgba(184, 168, 255, 0.18) !important;
            color: #F4F3F8 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(139, 124, 255, 0.24), rgba(139, 124, 255, 0.08)) !important;
            border: 1px solid rgba(139, 124, 255, 0.40) !important;
            color: #F4F3F8 !important;
            font-weight: 600 !important;
        }

        /* Hero panel */
        .hero-panel {
            background: linear-gradient(135deg, rgba(29, 32, 43, 0.92) 0%, rgba(23, 25, 35, 0.96) 100%);
            border: 1px solid rgba(184, 168, 255, 0.16);
            border-radius: 16px;
            padding: 1.75rem 2rem;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.36);
            margin-bottom: 1.25rem;
            backdrop-filter: blur(12px);
        }
        .hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.73rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #B8A8FF;
            background: rgba(139, 124, 255, 0.12);
            border: 1px solid rgba(139, 124, 255, 0.26);
            border-radius: 999px;
            padding: 0.28rem 0.75rem;
            margin-bottom: 0.85rem;
        }
        .hero-headline {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.05rem;
            font-weight: 700;
            line-height: 1.18;
            color: #F4F3F8;
            margin: 0 0 0.65rem 0;
            letter-spacing: -0.02em;
        }
        .hero-desc {
            font-size: 0.95rem;
            line-height: 1.58;
            color: #A5A6B5;
            margin: 0 0 1rem 0;
            max-width: 680px;
        }

        /* Page header */
        .page-header {
            background: linear-gradient(180deg, rgba(29, 32, 43, 0.80) 0%, rgba(23, 25, 35, 0.65) 100%);
            border: 1px solid rgba(184, 168, 255, 0.13);
            border-radius: 14px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1.15rem;
        }
        .page-header h1 {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: #F4F3F8;
        }
        .page-header p {
            margin: 0;
            font-size: 0.88rem;
            color: #A5A6B5;
        }

        /* KPI cards */
        .kpi-card {
            background: linear-gradient(180deg, #1D202B 0%, #171923 100%);
            border: 1px solid rgba(184, 168, 255, 0.13);
            border-radius: 13px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
            height: 100%;
        }
        .kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #A5A6B5;
        }
        .kpi-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .kpi-value {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.72rem;
            font-weight: 700;
            color: #F4F3F8;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .kpi-value-sm {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.18rem;
            font-weight: 700;
            color: #F4F3F8;
            line-height: 1.25;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #A5A6B5;
        }

        /* Surface containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(29, 32, 43, 0.68);
            border: 1px solid rgba(184, 168, 255, 0.13) !important;
            border-radius: 14px !important;
            padding: 0.35rem 0.5rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.20);
        }

        .section-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.02rem;
            font-weight: 600;
            color: #F4F3F8;
            margin-bottom: 0.55rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        .insight-box {
            background: rgba(23, 25, 35, 0.85);
            border: 1px solid rgba(184, 168, 255, 0.12);
            border-left: 3px solid #8B7CFF;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .insight-box strong {
            color: #F4F3F8;
            font-size: 0.86rem;
            display: block;
            margin-bottom: 0.22rem;
        }
        .insight-box span {
            color: #A5A6B5;
            font-size: 0.81rem;
            line-height: 1.45;
        }

        /* Disclaimer banner */
        .disclaimer-banner {
            background: rgba(217, 154, 203, 0.08);
            border: 1px solid rgba(217, 154, 203, 0.26);
            border-radius: 11px;
            padding: 0.72rem 1rem;
            font-size: 0.80rem;
            line-height: 1.48;
            color: #E5DDE8;
            margin: 0.55rem 0 1rem 0;
        }
        .disclaimer-banner strong {
            color: #D99ACB;
        }

        /* Prediction result card */
        .result-card-pos {
            background: linear-gradient(135deg, rgba(217, 154, 203, 0.14) 0%, rgba(29, 32, 43, 0.96) 100%);
            border: 1px solid rgba(217, 154, 203, 0.36);
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
        }
        .result-card-neg {
            background: linear-gradient(135deg, rgba(139, 124, 255, 0.13) 0%, rgba(29, 32, 43, 0.96) 100%);
            border: 1px solid rgba(139, 124, 255, 0.34);
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #8B7CFF 0%, #7364EB 100%);
            border: 1px solid rgba(184, 168, 255, 0.35);
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.52rem 1.1rem;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #9B8EFF 0%, #8072F2 100%);
            border-color: rgba(184, 168, 255, 0.55);
        }
        .stButton > button[kind="secondary"] {
            background: #1D202B;
            border: 1px solid rgba(184, 168, 255, 0.22);
            color: #F4F3F8;
            border-radius: 10px;
            font-weight: 500;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            color: #A5A6B5 !important;
            font-weight: 500;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #B8A8FF !important;
            border-bottom-color: #8B7CFF !important;
        }
        </style>
        """,
    )


def load_json_report(path: Path) -> Optional[Any]:
    """Safely load a JSON report file if present."""
    if not Path(path).is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_report(path: Path) -> Optional[pd.DataFrame]:
    """Safely load a CSV report file if present."""
    if not Path(path).is_file():
        return None
    return pd.read_csv(path)


def render_page_header(title: str, subtitle: str) -> None:
    """Render consistent top page header across subpages."""
    st.html(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
    )
