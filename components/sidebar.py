"""Custom PCOS INSIGHT dark SaaS sidebar with brand logo, active highlight, and navigation."""

import re

import streamlit as st

NAV_ITEMS = [
    ("home", "Home", ":material/space_dashboard:", "app.py"),
    ("explorer", "Dataset Explorer", ":material/table_view:", "pages/1_Dataset_Explorer.py"),
    ("analysis", "Data Analysis", ":material/monitoring:", "pages/2_Data_Analysis.py"),
    ("models", "Model Comparison", ":material/compare_arrows:", "pages/3_Model_Comparison.py"),
    ("screening", "Risk Screening", ":material/clinical_notes:", "pages/4_Risk_Screening.py"),
    ("symptoms", "Symptom Analysis", ":material/hub:", "pages/5_Symptom_Analysis.py"),
    ("xai", "Explainable AI", ":material/psychology:", "pages/6_Explainable_AI.py"),
    ("about", "About", ":material/info:", "pages/7_About.py"),
]


def _clean_html(markup: str) -> str:
    """Remove leading indentation so HTML is never parsed as a Markdown code block."""
    return re.sub(r"^[ \t]+", "", markup, flags=re.MULTILINE).strip()


_BRAND_HTML = _clean_html(
    """
    <div style="display:flex;align-items:center;gap:0.75rem;padding:0.75rem 0.75rem 0.95rem 0.75rem;margin-bottom:0.65rem;border-bottom:1px solid rgba(184,168,255,0.11);">
      <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect width="36" height="36" rx="10" fill="rgba(139,124,255,0.16)" stroke="rgba(184,168,255,0.35)" stroke-width="1"/>
        <circle cx="18" cy="18" r="9.5" stroke="#B8A8FF" stroke-width="1.5"/>
        <circle cx="18" cy="18" r="4" fill="#8B7CFF"/>
        <circle cx="25.5" cy="11.5" r="2.3" fill="#D99ACB"/>
      </svg>
      <div>
        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.05rem;font-weight:700;letter-spacing:0.03em;color:#F4F3F8;line-height:1.1;">PCOS INSIGHT</div>
        <div style="font-size:0.72rem;color:#B8A8FF;letter-spacing:0.04em;margin-top:0.18rem;">Analyze. Predict. Understand.</div>
      </div>
    </div>
    <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.09em;color:#7D7F91;font-weight:600;padding:0.45rem 0.6rem 0.3rem 0.6rem;">Platform Navigation</div>
    """
)

_NOTICE_HTML = _clean_html(
    """
    <div style="margin-top:1.05rem;padding:0.75rem 0.8rem;border-radius:10px;background:rgba(217,154,203,0.07);border:1px solid rgba(217,154,203,0.22);font-size:0.74rem;line-height:1.45;color:#CFCAD6;">
      <strong style="color:#D99ACB;display:block;margin-bottom:0.2rem;">Research Notice</strong>
      Experimental academic screening tool only. Not a validated medical diagnosis.
    </div>
    """
)


def render_sidebar(active_key: str = "home") -> None:
    """Render PCOS INSIGHT branding, active navigation buttons, and visible research notice."""
    with st.sidebar:
        st.html(_BRAND_HTML)

        for key, label, icon, target_page in NAV_ITEMS:
            is_active = key == active_key
            if st.button(
                label,
                icon=icon,
                key=f"nav_{active_key}_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.switch_page(target_page)

        st.html(_NOTICE_HTML)