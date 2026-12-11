"""Minimal styling: centralized lavender CSS variables and typography/color overrides."""
import streamlit as st

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #E5EAF5;
    --surface: #FFFFFF;
    --primary: #8458B3;
    --primary-hover: #6F46A0;
    --secondary: #D0BDF4;
    --info: #A0D2EB;
    --text: #494D5F;
    --text-on-primary: #FFFFFF;
    --border: rgba(208, 189, 244, 0.50);
    --hero-gradient: linear-gradient(180deg, #A0D2EB 0%, #D0BDF4 50%, #8458B3 100%);

    --text-muted: rgba(73, 77, 95, 0.78);
    --dark-section: #494D5F;
    --text-on-dark: #E5EAF5;
    --surface-hover: rgba(208, 189, 244, 0.22);
    --secondary-tint: rgba(208, 189, 244, 0.35);
    --info-tint: rgba(160, 210, 235, 0.28);
    --primary-tint: rgba(132, 88, 179, 0.14);
    --focus-ring: 0 0 0 3px rgba(132, 88, 179, 0.28);
    --shadow-sm: 0 2px 10px rgba(132, 88, 179, 0.10);
    --shadow-md: 0 6px 20px -4px rgba(132, 88, 179, 0.16);
    --shadow-primary: 0 4px 14px rgba(132, 88, 179, 0.28);
    --shadow-primary-hover: 0 6px 20px rgba(111, 70, 160, 0.38);
    --disabled-bg: rgba(208, 189, 244, 0.35);
    --disabled-text: rgba(73, 77, 95, 0.45);
}

[data-theme="dark"],
.stApp[data-theme="dark"],
.dark-mode {
    --bg: #494D5F;
    --surface: #555A6E;
    --primary: #D0BDF4;
    --primary-hover: #A0D2EB;
    --secondary: #D0BDF4;
    --info: #A0D2EB;
    --text: #FFFFFF;
    --text-on-primary: #494D5F;
    --border: rgba(208, 189, 244, 0.50);
    --text-muted: rgba(229, 234, 245, 0.85);
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

h1, h2, h3, h4, h5, h6 {
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--text);
}

p, label, .stCaption, [data-testid="stCaptionContainer"] p {
    color: var(--text-muted);
}

a {
    color: var(--primary);
}
a:hover, a:active {
    color: var(--primary-hover);
}

[data-testid="stMetricValue"], [data-testid="stDataFrame"], code, pre {
    font-family: 'JetBrains Mono', monospace !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Surfaces: cards, expanders, metrics */
[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
[data-testid="stExpander"] {
    background-color: var(--surface) !important;
    border-color: var(--border) !important;
    box-shadow: var(--shadow-sm) !important;
}

[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important;
}

/* Inputs, selectboxes, file uploaders */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background-color: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}

.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: var(--focus-ring) !important;
}

.stMultiSelect [data-baseweb="tag"] {
    background-color: var(--secondary) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}

[data-testid="stFileUploader"] section {
    background-color: var(--surface) !important;
    border-color: var(--border) !important;
}

/* Buttons */
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: var(--primary) !important;
    border-color: var(--primary) !important;
    color: var(--text-on-primary) !important;
    box-shadow: var(--shadow-primary) !important;
}
.stButton > button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] * {
    color: var(--text-on-primary) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:active,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primary"]:active {
    background-color: var(--primary-hover) !important;
    border-color: var(--primary-hover) !important;
    color: var(--text-on-primary) !important;
    box-shadow: var(--shadow-primary-hover) !important;
}

.stButton > button:not([kind="primary"]),
.stDownloadButton > button,
button[data-testid="stBaseButton-secondary"] {
    background-color: var(--info) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    box-shadow: var(--shadow-sm) !important;
}
.stButton > button:not([kind="primary"]) *,
.stDownloadButton > button *,
button[data-testid="stBaseButton-secondary"] * {
    color: var(--text) !important;
}
.stButton > button:not([kind="primary"]):hover,
.stDownloadButton > button:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: var(--secondary) !important;
    border-color: var(--primary) !important;
    color: var(--text) !important;
    box-shadow: var(--shadow-md) !important;
}

button:focus-visible {
    outline: none !important;
    box-shadow: var(--focus-ring) !important;
}

button:disabled {
    background-color: var(--disabled-bg) !important;
    color: var(--disabled-text) !important;
    border-color: var(--border) !important;
    box-shadow: none !important;
}

/* Tabs & selected items */
.stTabs [data-baseweb="tab-list"] {
    background-color: var(--surface) !important;
    border-color: var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text) !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: var(--surface-hover) !important;
    color: var(--primary) !important;
}
.stTabs [aria-selected="true"] {
    background-color: var(--secondary) !important;
    color: var(--text) !important;
    border-bottom-color: var(--primary) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--primary) !important;
}

/* Alerts & highlights */
[data-testid="stAlert"] {
    background-color: var(--info-tint) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stAlert"] * {
    color: var(--text) !important;
}

code {
    background-color: var(--bg) !important;
    color: var(--primary-hover) !important;
    border-color: var(--border) !important;
}

/* Dark Sidebar (navbar section) */
section[data-testid="stSidebar"] {
    background-color: var(--dark-section) !important;
    border-right: 1px solid var(--border) !important;
    color: var(--text-on-dark) !important;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: var(--text-on-dark) !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: rgba(255, 255, 255, 0.08) !important;
    border-color: var(--border) !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background-color: var(--primary) !important;
    color: var(--text-on-primary) !important;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}
"""

def apply() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
