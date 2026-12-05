"""Shared Streamlit theme and reusable RoadGuard UI components."""

from __future__ import annotations

import streamlit as st

THEME_COLORS = {
    "background": "#101820",
    "sidebar": "#141F29",
    "card": "#1C2935",
    "elevated": "#253442",
    "accent": "#FFB020",
    "accent_hover": "#E99A00",
    "text": "#F5F7FA",
    "muted": "#AAB4BE",
    "border": "#344454",
    "success": "#22C55E",
    "danger": "#EF4444",
    "information": "#38BDF8",
    "analytics": "#A78BFA",
}

DAMAGE_CLASS_COLORS = {
    "Longitudinal Crack": "#38BDF8",
    "Transverse Crack": "#A78BFA",
    "Alligator Crack": "#FFB020",
    "Pothole": "#EF4444",
}

_ICON_PATHS = {
    "road": '<path d="M5 22 9 2m10 20L15 2M12 5v2m0 4v2m0 4v2"/>',
    "dashboard": '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="5" rx="1"/><rect x="13" y="10" width="8" height="11" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
    "reports": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8m-8 4h8"/>',
    "map": '<path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3z"/><path d="M9 3v15m6-12v15"/>',
    "analytics": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-5 5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4m0-4h.01"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 1v4m6-4v4M9 19v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 14v4m5-8v8m5-12v12"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5m-5 5V3"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "pin": '<path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2"/>',
    "settings": '<path d="M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z"/><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.7a8 8 0 0 1-1.6.9l-.3 1.8h-2.8l-.3-1.8a8 8 0 0 1-1.6-.9l-1.7.7-1.4-2.4 1.4-1.1a8 8 0 0 1 0-1.9l-1.4-1.1 1.4-2.4 1.7.7a8 8 0 0 1 1.6-.9l.3-1.8h2.8l.3 1.8a8 8 0 0 1 1.6.9l1.7-.7 1.4 2.4-1.4 1.1a8 8 0 0 1 0 1.9Z"/>',
}

DARK_CSS = """
<style>
:root {
  color-scheme: dark;
  --rg-bg: #101820;
  --rg-sidebar: #141F29;
  --rg-card: #1C2935;
  --rg-elevated: #253442;
  --rg-accent: #FFB020;
  --rg-accent-hover: #E99A00;
  --rg-text: #F5F7FA;
  --rg-muted: #AAB4BE;
  --rg-border: #344454;
  --rg-success: #22C55E;
  --rg-danger: #EF4444;
  --rg-info: #38BDF8;
  --rg-analytics: #A78BFA;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--rg-bg) !important;
  color: var(--rg-text);
}
[data-testid="stHeader"] { background: rgba(16, 24, 32, .94); }
section[data-testid="stSidebar"] {
  background: var(--rg-sidebar) !important;
  border-right: 1px solid var(--rg-border);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label { color: var(--rg-muted); }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
  border-radius: 9px;
  margin: 2px 8px;
  transition: background-color .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
  background: rgba(255, 176, 32, .08);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
  background: rgba(255, 176, 32, .13);
  border-left: 3px solid var(--rg-accent);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span {
  color: var(--rg-accent);
}

section.main > div.block-container {
  max-width: 1500px;
  padding: 2rem clamp(1rem, 3vw, 2.75rem) 3rem;
}
h1, h2, h3, h4, h5, h6 { color: var(--rg-text) !important; letter-spacing: -.015em; }
p, li, label, [data-testid="stMarkdownContainer"] { color: var(--rg-text); }
small, .stCaption, [data-testid="stCaption"] { color: var(--rg-muted) !important; }
hr { border-color: var(--rg-border); }

.rg-brand { display:flex; align-items:center; gap: .7rem; margin:.1rem 0 .25rem; }
.rg-brand-mark, .rg-hero-icon, .rg-section-icon {
  display:inline-flex; align-items:center; justify-content:center; flex:0 0 auto;
  color:var(--rg-accent);
}
.rg-brand-mark { width:2.25rem; height:2.25rem; border-radius:10px; background:rgba(255,176,32,.12); }
.rg-brand-mark svg { width:1.35rem; height:1.35rem; }
.rg-brand-name { color:var(--rg-text); font-size:1.08rem; line-height:1.25; font-weight:750; }
.rg-hero {
  display:flex; align-items:center; gap:1rem;
  background:var(--rg-card); border:1px solid var(--rg-border); border-radius:14px;
  padding:1.35rem 1.5rem; margin:0 0 1.25rem;
  box-shadow:0 8px 22px rgba(0,0,0,.12);
}
.rg-hero-icon { width:2.8rem; height:2.8rem; border-radius:12px; background:rgba(255,176,32,.12); }
.rg-hero-icon svg { width:1.5rem; height:1.5rem; }
.rg-hero h1 { margin:0 0 .25rem; font-size:clamp(1.45rem, 2.3vw, 2rem); }
.rg-hero p { margin:0; color:var(--rg-muted); }
.rg-section-heading { display:flex; align-items:center; gap:.55rem; margin:.9rem 0 .65rem; }
.rg-section-heading h3 { margin:0; font-size:1.08rem; }
.rg-section-icon svg { width:1.1rem; height:1.1rem; }

.rg-card, .rg-metric {
  background:var(--rg-card); border:1px solid var(--rg-border); border-radius:12px;
  padding:1rem 1.1rem; margin-bottom:.8rem;
}
.rg-card { box-shadow:0 5px 16px rgba(0,0,0,.1); }
.rg-metric { min-height:108px; border-top:2px solid rgba(255,176,32,.52); }
.rg-metric-label {
  color:var(--rg-muted); font-size:.75rem; line-height:1.35;
  letter-spacing:.025em; font-weight:650;
}
.rg-metric-value { color:var(--rg-accent); font-size:1.85rem; line-height:1.25; font-weight:750; margin-top:.4rem; }
.rg-metric-delta { color:var(--rg-muted); font-size:.78rem; margin-top:.25rem; }

.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
  min-height:2.55rem; border-radius:9px !important; font-weight:650 !important;
  transition:background-color .15s ease, border-color .15s ease;
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"],
.stDownloadButton > button {
  background:var(--rg-accent) !important; color:#101820 !important;
  border:1px solid var(--rg-accent) !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
.stDownloadButton > button:hover { background:var(--rg-accent-hover) !important; border-color:var(--rg-accent-hover) !important; }
.stButton > button[kind="secondary"] {
  background:var(--rg-elevated) !important; color:var(--rg-text) !important;
  border:1px solid var(--rg-border) !important;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
  outline:3px solid rgba(255,176,32,.55) !important; outline-offset:2px;
}

.stTextInput input, .stNumberInput input, .stTextArea textarea, .stDateInput input,
.stTimeInput input {
  background:var(--rg-elevated) !important; color:var(--rg-text) !important;
  border:1px solid var(--rg-border) !important; border-radius:9px !important;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
  background:var(--rg-elevated) !important; border-color:var(--rg-border) !important;
  border-radius:9px !important; color:var(--rg-text) !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
  background:var(--rg-elevated) !important; border-color:var(--rg-border) !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"] { background:var(--rg-card) !important; }
[data-testid="stFileUploader"] section {
  background:var(--rg-card); border:1px dashed #526577; border-radius:12px;
  padding:1rem; transition:border-color .15s ease, background-color .15s ease;
}
[data-testid="stFileUploader"] section:hover { border-color:var(--rg-accent); background:#202E3A; }
[data-testid="stFileUploader"] button { border-radius:8px; }

[data-testid="stMetric"] {
  background:var(--rg-card); border:1px solid var(--rg-border); border-radius:12px; padding:14px 16px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"] { color:var(--rg-muted) !important; }
[data-testid="stMetricValue"] { color:var(--rg-accent) !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--rg-border); border-radius:10px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:10px; border:1px solid var(--rg-border); }
.rg-badge { display:inline-block; padding:.28rem .65rem; border-radius:999px; font-size:.78rem; font-weight:650; }
.rg-badge-green { background:rgba(34,197,94,.14); color:#69df8d; }
.rg-badge-amber { background:rgba(255,176,32,.14); color:#ffc45d; }
.rg-badge-red { background:rgba(239,68,68,.14); color:#ff8585; }
.rg-badge-blue { background:rgba(56,189,248,.14); color:#70d4ff; }
.rg-class-label { display:inline-flex; align-items:center; gap:.42rem; padding:.3rem .6rem; margin:.15rem .2rem .15rem 0;
  border:1px solid var(--rg-border); border-radius:7px; background:var(--rg-card); font-size:.82rem; }
.rg-class-dot { width:.55rem; height:.55rem; display:inline-block; border-radius:50%; }
footer, #MainMenu { visibility:hidden; }

@media (max-width: 700px) {
  section.main > div.block-container { padding:1rem .85rem 2rem; }
  .rg-hero { padding:1rem; align-items:flex-start; }
  .rg-hero-icon { width:2.35rem; height:2.35rem; }
  .rg-metric { min-height:92px; padding:.85rem; }
  .rg-metric-value { font-size:1.5rem; }
}
</style>
"""

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=THEME_COLORS["text"], family="Inter, sans-serif"),
    margin=dict(l=12, r=12, t=42, b=12),
    colorway=[
        THEME_COLORS["accent"],
        THEME_COLORS["information"],
        THEME_COLORS["success"],
        THEME_COLORS["danger"],
        THEME_COLORS["analytics"],
    ],
    xaxis=dict(gridcolor="rgba(170,180,190,.12)", zerolinecolor="rgba(170,180,190,.18)"),
    yaxis=dict(gridcolor="rgba(170,180,190,.12)", zerolinecolor="rgba(170,180,190,.18)"),
)


def icon_svg(name: str, *, size: int = 20) -> str:
    """Render a small inline, decorative SVG icon."""
    path = _ICON_PATHS.get(name, _ICON_PATHS["road"])
    return (
        f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{path}</svg>'
    )


def apply_theme() -> None:
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str = "", *, icon: str = "road") -> None:
    st.markdown(
        f'<div class="rg-hero"><span class="rg-hero-icon">{icon_svg(icon, size=24)}</span>'
        f'<div><h1>{title}</h1><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title: str, icon: str = "chart") -> None:
    st.markdown(
        f'<div class="rg-section-heading"><span class="rg-section-icon">{icon_svg(icon)}</span>'
        f'<h3>{title}</h3></div>',
        unsafe_allow_html=True,
    )


def class_label(name: str) -> str:
    """Return a class label chip using its canonical damage color."""
    color = DAMAGE_CLASS_COLORS.get(name, THEME_COLORS["muted"])
    return (
        f'<span class="rg-class-label"><span class="rg-class-dot" '
        f'style="background:{color}"></span>{name}</span>'
    )


def metric_card(label: str, value: str, delta: str | None = None, col=None) -> None:
    target = col or st
    html = (
        f'<div class="rg-metric"><div class="rg-metric-label">{label}</div>'
        f'<div class="rg-metric-value">{value}</div>'
        + (f'<div class="rg-metric-delta">{delta}</div>' if delta else "")
        + "</div>"
    )
    target.markdown(html, unsafe_allow_html=True)
