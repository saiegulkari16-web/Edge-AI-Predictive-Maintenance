import json
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Edge AI Control Center",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://127.0.0.1:8000"

# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "active_page": "Dashboard",
    "selected_unit_id": 1,
    "selected_cycle": 50,
    "analysis_requested": False,
    "last_machine_data": None,
    "last_trend_data": None,
    "chat_machine_id": 1,
    "chat_messages": [],
    "auto_alert_enabled": True,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# LIGHT INDUSTRIAL THEME
# No large HTML architecture blocks are used. This avoids the
# literal <div> problem seen in the previous dashboard.
# ============================================================

st.markdown(
    """
    <style>
        :root {
            --navy: #123b5d;
            --navy-dark: #0b2d4d;
            --blue: #126fa4;
            --blue-soft: #eaf3fb;
            --text: #172033;
            --muted: #667789;
            --border: #d9e3ed;
            --bg: #f4f7fb;
            --white: #ffffff;
            --green: #18794e;
            --green-soft: #e8f7ef;
            --amber: #a56600;
            --amber-soft: #fff6df;
            --red: #c92a2a;
            --red-soft: #fff0f0;
        }

        .stApp {
            background: var(--bg);
            color: var(--text);
        }

        .main .block-container {
            max-width: 1500px;
            padding-top: 1rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--border);
        }

        .brand-title {
            color: var(--navy-dark);
            font-size: 24px;
            font-weight: 800;
            line-height: 1.1;
        }

        .brand-subtitle {
            color: var(--muted);
            font-size: 12px;
            margin-top: 4px;
            margin-bottom: 16px;
        }

        .top-header {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 3px 16px rgba(15, 45, 75, 0.05);
        }

        .top-title {
            color: var(--navy-dark);
            font-size: 29px;
            font-weight: 800;
            line-height: 1.1;
        }

        .top-subtitle {
            color: var(--muted);
            font-size: 14px;
            margin-top: 6px;
        }

        .online-pill {
            display: inline-block;
            background: var(--green-soft);
            color: var(--green);
            border: 1px solid #b7e4c7;
            border-radius: 999px;
            padding: 6px 12px;
            font-size: 12px;
            font-weight: 800;
            margin-top: 12px;
        }

        .section-title {
            color: var(--navy);
            font-size: 20px;
            font-weight: 800;
            margin: 20px 0 4px 0;
        }

        .section-caption {
            color: var(--muted);
            font-size: 13px;
            margin-bottom: 12px;
        }

        .simple-divider {
            height: 1px;
            background: var(--border);
            margin: 20px 0;
        }

        .kpi-card {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 14px;
            min-height: 126px;
            padding: 16px 18px;
            box-shadow: 0 2px 10px rgba(15, 45, 75, 0.04);
        }

        .kpi-blue { border-top: 4px solid #126fa4; }
        .kpi-green { border-top: 4px solid #20a566; }
        .kpi-amber { border-top: 4px solid #e3a11a; }
        .kpi-red { border-top: 4px solid #e34b4b; }
        .kpi-purple { border-top: 4px solid #8064d6; }

        .kpi-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 750;
            margin-bottom: 8px;
        }

        .kpi-value {
            color: var(--navy-dark);
            font-size: 24px;
            font-weight: 850;
            line-height: 1.15;
            word-break: break-word;
        }

        .kpi-unit {
            color: var(--muted);
            font-size: 11px;
            margin-top: 5px;
        }

        .status-normal {
            background: var(--green-soft);
            border: 1px solid #b7e4c7;
            color: var(--green);
        }

        .status-warning {
            background: var(--amber-soft);
            border: 1px solid #f0d79a;
            color: var(--amber);
        }

        .status-critical {
            background: var(--red-soft);
            border: 1px solid #f0b8b8;
            color: var(--red);
        }

        .status-banner {
            border-radius: 12px;
            padding: 12px 14px;
            margin: 12px 0;
            font-size: 13px;
            font-weight: 700;
        }

        .info-card {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 2px 10px rgba(15, 45, 75, 0.04);
            margin-bottom: 14px;
        }

        .card-title {
            color: var(--navy);
            font-size: 16px;
            font-weight: 800;
            margin-bottom: 4px;
        }

        .card-subtitle {
            color: var(--muted);
            font-size: 12px;
            margin-bottom: 12px;
        }

        .decision-box {
            background: var(--blue-soft);
            border: 1px solid #c8ddec;
            border-radius: 10px;
            padding: 12px;
            margin: 8px 0;
        }

        .decision-label {
            color: var(--muted);
            font-size: 10px;
            font-weight: 850;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }

        .decision-value {
            color: var(--navy-dark);
            font-size: 14px;
            font-weight: 700;
            line-height: 1.45;
        }

        .knowledge-card {
            background: #fbfdff;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px;
            margin: 8px 0;
        }

        .knowledge-source {
            color: var(--blue);
            font-size: 12px;
            font-weight: 800;
            margin-bottom: 4px;
        }

        .knowledge-score {
            color: var(--muted);
            font-size: 11px;
            margin-bottom: 8px;
        }

        .architecture-step {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px;
            min-height: 82px;
            box-shadow: 0 2px 8px rgba(15, 45, 75, 0.03);
        }

        .architecture-number {
            color: var(--blue);
            font-size: 11px;
            font-weight: 850;
        }

        .architecture-name {
            color: var(--navy-dark);
            font-size: 14px;
            font-weight: 800;
            margin-top: 3px;
        }

        .architecture-detail {
            color: var(--muted);
            font-size: 11px;
            margin-top: 3px;
        }

        .footer-note {
            color: var(--muted);
            text-align: center;
            font-size: 11px;
            margin-top: 30px;
        }

        /* =========================================================
           SIDEBAR NAVIGATION — FORCE DARK TEXT
           ========================================================= */

        [data-testid="stSidebar"] [data-testid="stRadio"] > div {
            gap: 3px;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            min-height: 42px !important;
            padding: 8px 11px !important;
            margin: 2px 0 !important;
            border: 1px solid transparent !important;
            border-radius: 9px !important;
            background: transparent !important;
            color: #26384a !important;
            font-weight: 650 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: #eef5fb !important;
            color: #0b4f78 !important;
            border-color: #d8e7f3 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: #dcecf8 !important;
            color: #0b4f78 !important;
            border-color: #b9d8ed !important;
            font-weight: 800 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label p,
        [data-testid="stSidebar"] [data-testid="stRadio"] label span,
        [data-testid="stSidebar"] [data-testid="stRadio"] label div {
            color: inherit !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label input {
            accent-color: #126fa4 !important;
        }

        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] small {
            color: #667789 !important;
        }

        /* =========================================================
           ALL BUTTONS — NO SAME-COLOR TEXT/BACKGROUND
           ========================================================= */

        .stButton > button {
            border-radius: 9px !important;
            font-weight: 750 !important;
            min-height: 40px !important;
        }

        .stButton > button[kind="primary"] {
            background: #126fa4 !important;
            color: #ffffff !important;
            border: 1px solid #126fa4 !important;
        }

        .stButton > button[kind="primary"]:hover {
            background: #0d5c8b !important;
            color: #ffffff !important;
            border-color: #0d5c8b !important;
        }

        .stButton > button[kind="secondary"] {
            background: #ffffff !important;
            color: #173b5c !important;
            border: 1px solid #b9cbd9 !important;
        }

        .stButton > button[kind="secondary"]:hover {
            background: #eef5fb !important;
            color: #0b4f78 !important;
            border-color: #8fb8d4 !important;
        }

        .stButton > button p,
        .stButton > button span,
        .stButton > button div {
            color: inherit !important;
        }

        /* =========================================================
           CHAT INPUT — LIGHT BACKGROUND + DARK TEXT
           ========================================================= */

        [data-testid="stChatInput"] {
            background: #ffffff !important;
            border: 1px solid #b9cbd9 !important;
            border-radius: 11px !important;
            box-shadow: 0 2px 8px rgba(15, 45, 75, 0.04) !important;
        }

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] textarea:focus {
            background: #ffffff !important;
            color: #172033 !important;
            caret-color: #126fa4 !important;
        }

        [data-testid="stChatInput"] textarea::placeholder {
            color: #7b8794 !important;
            opacity: 1 !important;
        }

        [data-testid="stChatInput"] div[data-baseweb="textarea"] {
            background: #ffffff !important;
        }

        [data-testid="stChatInput"] button {
            background: #126fa4 !important;
            color: #ffffff !important;
        }

        [data-testid="stChatInput"] button svg {
            color: #ffffff !important;
            fill: currentColor !important;
        }

        [data-testid="stChatInput"] button svg {
    color: #ffffff !important;
    fill: currentColor !important;
}


        /* =========================================================
        CHATBOT MESSAGE TEXT — FIX VISIBILITY
        ========================================================= */

        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] div {
            color: #172033 !important;
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            color: #172033 !important;
        }


        .footer-note {
            border-top: 1px solid var(--border);
            padding-top: 15px;
        }


        /* =========================================================
           METRIC TEXT — DARK TEXT FOR LIGHT THEME
           ========================================================= */

        [data-testid="stMetric"] label {
            color: #667789 !important;
        }

        [data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0b2d4d !important;
        }

        [data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: #667789 !important;
        }

        /* =========================================================
           RAG KNOWLEDGE EXPANDER
           ========================================================= */

        [data-testid="stExpander"] {
            background: #ffffff !important;
            border: 1px solid #d9e3ed !important;
            border-radius: 10px !important;
        }

        [data-testid="stExpander"] details {
            background: #ffffff !important;
        }

        [data-testid="stExpander"] details summary {
            background: #ffffff !important;
            color: #172033 !important;
            border-radius: 10px !important;
        }

        [data-testid="stExpander"] details summary p {
            color: #172033 !important;
        }

        [data-testid="stExpander"] details summary:hover {
            background: #eef5fb !important;
        }

        [data-testid="stExpander"] details[open] summary {
            background: #eef5fb !important;
            color: #0b2d4d !important;
        }

        .footer-note {
            border-top: 1px solid var(--border);
            padding-top: 15px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# API HELPERS
# ============================================================


def api_get(path, timeout=30):
    return requests.get(f"{API_BASE}{path}", timeout=timeout)


def api_post(path, payload=None, timeout=30):
    return requests.post(
        f"{API_BASE}{path}",
        json=payload or {},
        timeout=timeout,
    )


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def risk_class(risk):
    risk = str(risk).upper()
    if risk == "CRITICAL":
        return "status-critical", "kpi-red"
    if risk == "WARNING":
        return "status-warning", "kpi-amber"
    return "status-normal", "kpi-green"


def action_class(action):
    text = str(action).upper()
    if "EMERGENCY" in text or "SHUTDOWN" in text:
        return "kpi-red"
    if "MAINTENANCE" in text or "MONITORING" in text:
        return "kpi-amber"
    return "kpi-green"


def extract_alerts(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("alerts", "history", "alert_history", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def extract_sensor_map(payload):
    """Return all numeric sensor fields from common backend shapes."""
    result = {}

    if not isinstance(payload, dict):
        return result

    sensors = payload.get("sensors")

    if isinstance(sensors, dict):
        for name, value in sensors.items():
            try:
                result[str(name)] = float(value)
            except (TypeError, ValueError):
                pass

    elif isinstance(sensors, list):
        for item in sensors:
            if isinstance(item, dict):
                name = item.get("name", item.get("sensor"))
                value = item.get("value")
                if name is not None:
                    try:
                        result[str(name)] = float(value)
                    except (TypeError, ValueError):
                        pass

    for key, value in payload.items():
        key_text = str(key).lower()
        if key_text.startswith("sensor_"):
            try:
                result[str(key)] = float(value)
            except (TypeError, ValueError):
                pass

    return dict(sorted(result.items(), key=lambda item: item[0]))


def load_local_sensor_row(unit_id, cycle):
    """Optional frontend fallback for the project's processed sensor CSV.

    This is only used when the FastAPI machine endpoint does not expose raw
    sensor fields. It never changes the prediction/safety backend.
    """
    candidates = [
        Path("data/processed/new_machine_test.csv"),
        Path("data/processed/test_FD001.csv"),
        Path("data/processed/train_FD001.csv"),
    ]

    for csv_path in candidates:
        if not csv_path.exists():
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue

        required = {"unit_id", "cycle"}
        if not required.issubset(df.columns):
            continue

        work = df.copy()
        work["unit_id"] = pd.to_numeric(work["unit_id"], errors="coerce")
        work["cycle"] = pd.to_numeric(work["cycle"], errors="coerce")

        matches = work[
            (work["unit_id"] == int(unit_id))
            & (work["cycle"] == int(cycle))
        ]

        if matches.empty:
            matches = work[work["unit_id"] == int(unit_id)].sort_values("cycle").tail(1)

        if matches.empty:
            continue

        row = matches.iloc[0]
        result = {}
        for column in work.columns:
            if str(column).lower().startswith("sensor_"):
                try:
                    value = float(row[column])
                    if pd.notna(value):
                        result[str(column)] = value
                except (TypeError, ValueError):
                    pass

        if result:
            return result, str(csv_path), int(row["cycle"])

    return {}, None, None


def find_list(payload, keys):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def clean_text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)
    return str(value)


def normalize_knowledge(payload):
    """Convert different maintenance endpoint response shapes to clean cards."""
    items = []

    if isinstance(payload, dict):
        raw = None
        for key in (
            "maintenance_knowledge",
            "knowledge",
            "results",
            "retrieved_documents",
            "documents",
            "data",
        ):
            if isinstance(payload.get(key), list):
                raw = payload[key]
                break
        if raw is None:
            raw = []
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []

    for item in raw:
        if isinstance(item, str):
            items.append({
                "source": "Knowledge Base",
                "score": "-",
                "text": item,
            })
            continue

        if not isinstance(item, dict):
            continue

        source = (
            item.get("source")
            or item.get("filename")
            or item.get("file")
            or item.get("document")
            or item.get("title")
            or "Knowledge Base"
        )
        score = item.get("score", item.get("relevance", "-"))
        text = (
            item.get("text")
            or item.get("content")
            or item.get("chunk")
            or item.get("description")
            or item.get("message")
            or "No content available."
        )

        items.append({
            "source": clean_text(source),
            "score": clean_text(score),
            "text": clean_text(text),
        })

    return items


def render_header():
    st.markdown(
        """
        <div class="top-header">
            <div class="top-title">⚙️ Edge AI Control Center</div>
            <div class="top-subtitle">
                Predictive Maintenance • Safety Monitoring • AI Decision Support
            </div>
            <div class="online-pill">● SYSTEM ONLINE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-title">⚙️ Edge AI</div>
            <div class="brand-subtitle">Predictive Maintenance Control Center</div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = [
            "🏠  Dashboard",
            "⚙️  Machines",
            "📊  Sensor Data",
            "🔔  Alerts & History",
            "📚  Knowledge Base",
            "💬  Chatbot",
            "🛠️  Settings",
        ]

        current_label = next(
            (
                item
                for item in nav_items
                if item.endswith(st.session_state.active_page)
            ),
            nav_items[0],
        )

        selected = st.radio(
            "Navigation",
            nav_items,
            index=nav_items.index(current_label),
            label_visibility="collapsed",
            key="navigation_radio",
        )

        selected_page = selected.split("  ", 1)[-1].strip()
        if selected_page != st.session_state.active_page:
            st.session_state.active_page = selected_page
            st.rerun()

        st.markdown("---")

        st.markdown("**Monitoring Context**")
        st.session_state.selected_unit_id = st.number_input(
            "Machine / Engine ID",
            min_value=1,
            max_value=100,
            value=int(st.session_state.selected_unit_id),
            step=1,
            key="sidebar_unit_id",
        )

        st.session_state.selected_cycle = st.number_input(
            "Cycle",
            min_value=1,
            max_value=400,
            value=int(st.session_state.selected_cycle),
            step=1,
            key="sidebar_cycle",
        )

        st.session_state.auto_alert_enabled = st.checkbox(
            "Automatic critical alert",
            value=st.session_state.auto_alert_enabled,
            help=(
                "Uses the existing /send-alert endpoint automatically "
                "when the loaded machine is CRITICAL."
            ),
        )

        st.caption("FastAPI: 127.0.0.1:8000")
        st.caption("Local inference • Safety constrained")


def render_page_title(title, subtitle=None):
    st.markdown(
        f'<div class="section-title">{escape(title)}</div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.markdown(
            f'<div class="section-caption">{escape(subtitle)}</div>',
            unsafe_allow_html=True,
        )


def render_kpi(label, value, unit, css_class="kpi-blue"):
    st.markdown(
        f"""
        <div class="kpi-card {css_class}">
            <div class="kpi-label">{escape(str(label))}</div>
            <div class="kpi-value">{escape(str(value))}</div>
            <div class="kpi-unit">{escape(str(unit))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card_title(title, subtitle=None):
    st.markdown(
        '<div class="info-card">'
        f'<div class="card-title">{escape(title)}</div>'
        + (
            f'<div class="card-subtitle">{escape(subtitle)}</div>'
            if subtitle
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def get_machine(unit_id):
    response = api_get(f"/machine/{int(unit_id)}")
    if response.status_code != 200:
        raise RuntimeError(
            f"Machine endpoint returned HTTP {response.status_code}."
        )
    return response.json()


def get_trend(unit_id):
    response = api_get(f"/machine/{int(unit_id)}/trend")
    if response.status_code != 200:
        return {}
    return response.json()


def render_machine_summary(data, unit_id):
    predicted_rul = safe_float(data.get("predicted_rul"))
    risk_level = str(data.get("risk_level", "UNKNOWN")).upper()
    safety_action = str(data.get("safety_action", "UNKNOWN"))
    critical_streak = data.get("critical_streak", 0)
    current_cycle = data.get("cycle", "-")

    _, risk_kpi = risk_class(risk_level)

    cols = st.columns(4)
    with cols[0]:
        render_kpi("Predicted RUL", f"{predicted_rul:.2f}", "remaining cycles")
    with cols[1]:
        render_kpi("Risk Level", risk_level, "deterministic safety engine", risk_kpi)
    with cols[2]:
        render_kpi("Safety Action", safety_action, "safety engine decision", action_class(safety_action))
    with cols[3]:
        streak_css = "kpi-red" if safe_float(critical_streak) >= 3 else "kpi-purple"
        render_kpi("Critical Streak", critical_streak, "consecutive critical observations", streak_css)

    if risk_level == "CRITICAL":
        message = (
            f"CRITICAL CONDITION — predicted RUL is {predicted_rul:.2f} cycles. "
            f"Safety action: {safety_action}. Follow the deterministic safety procedure."
        )
    elif risk_level == "WARNING":
        message = (
            f"WARNING CONDITION — predicted RUL is {predicted_rul:.2f} cycles. "
            "Maintenance inspection should be planned."
        )
    else:
        message = (
            f"NORMAL CONDITION — predicted RUL is {predicted_rul:.2f} cycles. "
            "Continue monitoring."
        )

    banner_class, _ = risk_class(risk_level)
    st.markdown(
        f'<div class="status-banner {banner_class}">{escape(message)}</div>',
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    with a:
        st.caption(f"Machine ID: **{data.get('unit_id', unit_id)}**")
    with b:
        st.caption(f"Current cycle: **{current_cycle}**")
    with c:
        st.caption("Critical threshold: **RUL ≤ 20 cycles**")


def maybe_send_automatic_alert(unit_id, data):
    """Automatically call the existing notification endpoint for CRITICAL state.

    The backend already performs deduplication. This makes the UI trigger the
    existing alert mechanism without requiring the user to click Send Alert.
    A true background monitor independent of the dashboard would still require
    a backend scheduler/service.
    """
    if not st.session_state.auto_alert_enabled:
        return

    risk = str(data.get("risk_level", "")).upper()
    if risk != "CRITICAL":
        return

    try:
        response = api_post(
            f"/machine/{int(unit_id)}/send-alert",
            timeout=30,
        )
        if response.status_code == 200:
            result = response.json()
            if result.get("notification_sent"):
                st.success("Critical condition detected. Alert notification sent automatically.")
            elif result.get("success"):
                st.info("Critical condition detected. No duplicate notification was sent.")
        else:
            st.warning("Critical condition detected, but automatic alert delivery failed.")
    except requests.exceptions.RequestException:
        st.warning("Critical condition detected, but the notification service could not be reached.")


def render_architecture():
    """Native Streamlit architecture. No raw HTML block can leak into the UI."""
    render_page_title(
        "System Architecture",
        "Decision flow used by the Edge AI maintenance prototype.",
    )

    steps = [
        ("01", "Prediction", "Random Forest RUL model"),
        ("02", "Safety", "Deterministic threshold + persistence engine"),
        ("03", "Knowledge", "Keyword-based RAG knowledge base"),
        ("04", "AI Decision Support", "Local Llama 3.2 via Ollama"),
        ("05", "Notification", "Alert history + email notification engine"),
    ]

    cols = st.columns(5)
    for col, (number, name, detail) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="architecture-step">
                    <div class="architecture-number">STEP {number}</div>
                    <div class="architecture-name">{escape(name)}</div>
                    <div class="architecture-detail">{escape(detail)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_dashboard():
    render_page_title(
        "Dashboard Overview",
        "Monitor RUL, risk, safety action, maintenance intelligence, and notifications in one view.",
    )

    control_cols = st.columns([1, 1, 1.2])
    with control_cols[0]:
        unit_id = st.number_input(
            "Machine / Engine ID",
            min_value=1,
            max_value=100,
            value=int(st.session_state.selected_unit_id),
            step=1,
            key="dashboard_unit",
        )
        st.session_state.selected_unit_id = unit_id

    with control_cols[1]:
        cycle = st.number_input(
            "Cycle to Analyze",
            min_value=1,
            max_value=400,
            value=int(st.session_state.selected_cycle),
            step=1,
            key="dashboard_cycle",
        )
        st.session_state.selected_cycle = cycle

    with control_cols[2]:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        analyze = st.button("🔍 Analyze Machine", use_container_width=True, type="primary")

    if analyze:
        st.session_state.analysis_requested = True
        st.session_state.last_machine_data = None
        st.session_state.last_trend_data = None

    st.markdown(
        '<div class="simple-divider"></div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.analysis_requested:
        st.info("Select a machine and cycle, then click Analyze Machine.")
        render_architecture()
        return

    try:
        with st.spinner("Loading selected cycle prediction..."):

            # Get latest machine data for machine/sensor information
            latest_data = get_machine(unit_id)

            # IMPORTANT:
            # Get the RUL prediction for the cycle selected by the user.
            cycle_response = api_get(
                f"/machine/{int(unit_id)}/cycle/{int(cycle)}"
            )

            if cycle_response.status_code != 200:
                st.error(
                    f"Unable to analyze cycle {int(cycle)}. "
                    f"Backend returned HTTP {cycle_response.status_code}."
                )
                return

            cycle_data = cycle_response.json()

        # Keep the latest machine information
        data = dict(latest_data)

        # -------------------------------------------------
        # USE SELECTED CYCLE FOR DASHBOARD PREDICTION
        # -------------------------------------------------

        selected_rul = safe_float(
            cycle_data.get("predicted_rul")
        )

        # Deterministic RUL thresholds
        if selected_rul > 50:
            selected_risk = "NORMAL"
            selected_action = "CONTINUE_OPERATION"

        elif selected_rul > 20:
            selected_risk = "WARNING"
            selected_action = "MAINTENANCE_ALERT"

        else:
            selected_risk = "CRITICAL"
            selected_action = "CRITICAL_MONITORING"

        # Replace the latest prediction with the
        # prediction for the selected cycle.
        data["cycle"] = cycle_data.get(
            "cycle",
            cycle
        )

        data["predicted_rul"] = selected_rul

        data["risk_level"] = selected_risk

        data["safety_action"] = selected_action

        # A historical selected cycle should not inherit
        # the latest machine's critical streak.
        if int(cycle) != int(
            latest_data.get("cycle", cycle)
        ):
            data["critical_streak"] = 0

        st.session_state.last_machine_data = data

        # Display the selected-cycle result
        render_machine_summary(
            data,
            unit_id
        )

        # -------------------------------------------------
        # AUTOMATIC ALERT
        # -------------------------------------------------
        # Only send automatic notification when the user
        # is viewing the actual latest machine cycle.
        if int(cycle) == int(
            latest_data.get("cycle", cycle)
        ):
            maybe_send_automatic_alert(
                unit_id,
                latest_data
            )

        st.markdown(
            '<div class="simple-divider"></div>',
            unsafe_allow_html=True,
        )

        trend_col, condition_col = st.columns([2.1, 1])

        with trend_col:
            render_page_title("RUL / Degradation Trend")
            trend_payload = get_trend(unit_id)
            st.session_state.last_trend_data = trend_payload
            trend_rows = find_list(trend_payload, ["trend", "data", "history"])
            trend_df = pd.DataFrame(trend_rows)

            if not trend_df.empty and {"cycle", "predicted_rul"}.issubset(trend_df.columns):
                trend_df["cycle"] = pd.to_numeric(trend_df["cycle"], errors="coerce")
                trend_df["predicted_rul"] = pd.to_numeric(
                    trend_df["predicted_rul"], errors="coerce"
                )
                trend_df = trend_df.dropna(subset=["cycle", "predicted_rul"]).sort_values("cycle")
                chart_df = trend_df.set_index("cycle")[["predicted_rul"]]
                st.line_chart(chart_df, height=340)
                st.caption("CRITICAL threshold: predicted RUL ≤ 20 cycles.")
            else:
                st.info("No RUL trend data is available from the backend.")

        with condition_col:
            render_page_title("Machine Condition")
            sensor_map = extract_sensor_map(data)
            if sensor_map:
                selected_sensor = st.selectbox(
                    "Sensor",
                    list(sensor_map.keys()),
                    key="dashboard_sensor_select",
                )
                st.metric("Observed value", f"{sensor_map[selected_sensor]:.4f}")
                st.caption("Use Sensor Data for the full sensor table and state inspection.")
            else:
                st.info("Sensor values are not included in the machine-status response.")

        decision_col, safety_col = st.columns(2)

        with decision_col:
            render_page_title("Decision Engine")
            try:
                response = api_get(f"/machine/{unit_id}/decision")
                if response.status_code == 200:
                    decision = response.json()
                    st.markdown(
                        f"<div class='decision-box'><div class='decision-label'>Decision</div>"
                        f"<div class='decision-value'>{escape(clean_text(decision.get('decision', '-')))}</div></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div class='decision-box'><div class='decision-label'>Reason</div>"
                        f"<div class='decision-value'>{escape(clean_text(decision.get('reason', '-')))}</div></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div class='info-card'><div class='card-title'>Maintenance Recommendation</div>"
                        f"<div>{escape(clean_text(decision.get('recommendation', '-')))}</div></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Decision engine response is unavailable.")
            except requests.RequestException:
                st.warning("Unable to reach the decision engine.")

        with safety_col:
            render_page_title("Safety Engine")
            risk = str(data.get("risk_level", "UNKNOWN")).upper()
            action = str(data.get("safety_action", "UNKNOWN"))
            streak = data.get("critical_streak", 0)
            s1, s2 = st.columns(2)
            with s1:
                st.metric("Risk", risk)
            with s2:
                st.metric("Critical streak", streak)
            st.markdown(
                f"<div class='decision-box'><div class='decision-label'>Safety Action</div>"
                f"<div class='decision-value'>{escape(action)}</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div style="
                    background:#eef5ff;
                    color:#174a7e;
                    border:1px solid #b8d2ee;
                    border-radius:8px;
                    padding:12px 16px;
                    font-size:14px;
                    font-weight:500;
                ">
                    Safety priority: the deterministic safety engine has priority.
                    Local AI recommendations cannot override its action.
                </div>
                """,
                unsafe_allow_html=True,
            )

        rag_col, ai_col = st.columns([1.25, 1])

        with rag_col:
            render_page_title("RAG Maintenance Knowledge")
            try:
                response = api_get(f"/machine/{unit_id}/maintenance")
                if response.status_code == 200:
                    knowledge = normalize_knowledge(response.json())
                    if knowledge:
                        for index, item in enumerate(knowledge, 1):
                            with st.expander(
                                f"{index}. {item['source']}  •  score {item['score']}",
                                expanded=index == 1,
                            ):
                                st.write(item["text"])
                    else:
                        st.info("No relevant maintenance knowledge was returned.")
                else:
                    st.warning("Maintenance knowledge endpoint is unavailable.")
            except requests.RequestException:
                st.warning("Unable to reach the knowledge base.")

        with ai_col:
            render_page_title("Local Llama AI")
            try:
                response = api_get(f"/machine/{unit_id}/agent", timeout=60)
                if response.status_code == 200:
                    agent = response.json()
                    answer = agent.get("agent_response", agent.get("answer", "No response generated."))
                    st.info(clean_text(answer))
                    st.caption("Llama provides decision support only; it cannot override the safety engine.")
                else:
                    st.warning("Local AI response is unavailable.")
            except requests.RequestException:
                st.warning("Unable to reach the local AI service.")

        render_page_title("Alerts / Notifications")
        try:
            response = api_get("/alerts")
            alerts = extract_alerts(response.json()) if response.status_code == 200 else []
            if alerts:
                rows = []
                for alert in alerts[:10]:
                    rows.append({
                        "Time": alert.get("timestamp", alert.get("created_at", alert.get("time", "-"))),
                        "Machine": alert.get("unit_id", alert.get("machine_id", "-")),
                        "Risk": str(alert.get("risk_level", alert.get("condition", "-"))).upper(),
                        "Action": alert.get("safety_action", alert.get("action", "-")),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No alert history is recorded yet.")
        except requests.RequestException:
            st.warning("Unable to retrieve alert history.")

        render_architecture()

    except requests.exceptions.ConnectionError:
        st.error("Backend API is not running. Start FastAPI/Uvicorn first.")
    except Exception as exc:
        st.error(f"Dashboard error: {exc}")


def render_machines():
    render_page_title("Machines", "Inspect machine-level RUL and safety status.")

    unit_id = st.number_input(
        "Machine / Engine ID",
        min_value=1,
        max_value=100,
        value=int(st.session_state.selected_unit_id),
        step=1,
        key="machines_unit",
    )
    st.session_state.selected_unit_id = unit_id

    if st.button("Load Machine", type="primary"):
        try:
            data = get_machine(unit_id)
            st.session_state.last_machine_data = data
        except Exception as exc:
            st.error(str(exc))

    data = st.session_state.last_machine_data
    if isinstance(data, dict):
        render_machine_summary(data, unit_id)
        st.markdown("### Machine data")
        st.json(data)
    else:
        st.info("Load a machine to view its current state.")


def render_sensor_data():
    render_page_title(
        "Sensor Data",
        "Inspect all available machine sensors and check an individual sensor observation.",
    )

    c1, c2, c3 = st.columns([1, 1, 1])

    with c1:
        unit_id = st.number_input(
            "Machine / Engine ID",
            min_value=1,
            max_value=100,
            value=int(st.session_state.selected_unit_id),
            step=1,
            key="sensor_unit",
        )
        st.session_state.selected_unit_id = unit_id

    with c2:
        cycle = st.number_input(
            "Cycle",
            min_value=1,
            max_value=400,
            value=int(st.session_state.selected_cycle),
            step=1,
            key="sensor_cycle",
        )
        st.session_state.selected_cycle = cycle

    with c3:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        load_sensors = st.button(
            "📊 Load Sensor Data",
            use_container_width=True,
            type="primary",
        )

    if load_sensors:
        try:
            # First use the backend machine endpoint.
            machine_data = get_machine(unit_id)
            st.session_state.last_machine_data = machine_data

            sensors = extract_sensor_map(machine_data)

            # If the backend does not expose raw sensors, use the project's
            # processed CSV as a frontend display fallback.
            if not sensors:
                sensors, source, loaded_cycle = load_local_sensor_row(
                    unit_id,
                    cycle,
                )
                if sensors:
                    st.session_state.sensor_source = source
                    st.session_state.sensor_loaded_cycle = loaded_cycle
                else:
                    st.session_state.sensor_source = None
                    st.session_state.sensor_loaded_cycle = None
            else:
                st.session_state.sensor_source = "FastAPI /machine endpoint"
                st.session_state.sensor_loaded_cycle = machine_data.get(
                    "cycle",
                    cycle,
                )

            st.session_state.sensor_values = sensors

        except requests.RequestException as exc:
            st.error(f"Unable to load sensor data: {exc}")
            st.session_state.sensor_values = {}
        except Exception as exc:
            st.error(str(exc))
            st.session_state.sensor_values = {}

    sensors = st.session_state.get("sensor_values", {})

    if not sensors:
        st.info(
            "Select a machine and cycle, then click **Load Sensor Data**."
        )
        st.caption(
            "The page first checks the FastAPI machine response. If raw sensor "
            "fields are not exposed there, it uses the project's processed sensor CSV "
            "when available."
        )
        return

    source = st.session_state.get("sensor_source")
    loaded_cycle = st.session_state.get(
        "sensor_loaded_cycle",
        cycle,
    )

    source_col, count_col = st.columns([3, 1])
    with source_col:
        st.success(
            f"Sensor data loaded • Machine {int(unit_id)} • Cycle {loaded_cycle}"
        )
        if source:
            st.caption(f"Source: {source}")
    with count_col:
        st.metric("Sensors", len(sensors))

    sensor_df = pd.DataFrame(
        [
            {
                "Sensor": name,
                "Observed Value": value,
                "State": "AVAILABLE",
            }
            for name, value in sensors.items()
        ]
    )

    st.markdown("### Sensor Overview")
    st.dataframe(
        sensor_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Observed Value": st.column_config.NumberColumn(
                "Observed Value",
                format="%.6f",
            ),
            "State": st.column_config.TextColumn(
                "State",
            ),
        },
    )

    st.markdown("### Check Individual Sensor")

    selected = st.selectbox(
        "Select sensor",
        list(sensors.keys()),
        key="sensor_detail_select",
    )

    value = safe_float(sensors[selected])

    detail1, detail2, detail3 = st.columns(3)

    with detail1:
        st.metric("Sensor", selected)

    with detail2:
        st.metric("Observed Value", f"{value:.6f}")

    with detail3:
        st.metric("Observation State", "AVAILABLE")

    st.success(
        f"{selected}: sensor value received successfully for cycle {loaded_cycle}."
    )

    st.info(
        "Sensor state here means data availability. Engineering NORMAL/WARNING/"
        "CRITICAL limits are sensor-specific and are not invented by the dashboard."
    )


def render_alert_history():
    render_page_title(
        "Alerts & History",
        "Review recorded notifications and manually trigger an alert when required.",
    )

    unit_id = st.number_input(
        "Machine / Engine ID",
        min_value=1,
        max_value=100,
        value=int(st.session_state.selected_unit_id),
        step=1,
        key="alert_unit",
    )
    st.session_state.selected_unit_id = unit_id

    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "🔄 Refresh History",
            use_container_width=True,
            type="secondary",
            key="refresh_alert_history",
        ):
            st.rerun()
    with c2:
        if st.button(
            "📧 Send Alert Now",
            use_container_width=True,
            type="primary",
            key="send_alert_now",
        ):
            try:
                response = api_post(f"/machine/{unit_id}/send-alert", timeout=30)
                if response.status_code == 200:
                    result = response.json()
                    if result.get("notification_sent"):
                        st.success("Notification sent successfully.")
                    else:
                        st.info(result.get("message", "No new notification was required."))
                else:
                    st.error(f"Send alert failed: HTTP {response.status_code}")
            except requests.RequestException as exc:
                st.error(f"Notification service error: {exc}")

    try:
        response = api_get("/alerts")
        if response.status_code != 200:
            st.warning("Alert history endpoint is unavailable.")
            return

        alerts = extract_alerts(response.json())
        if not alerts:
            st.info("No alert history is recorded yet.")
            return

        rows = []
        for alert in alerts:
            rows.append({
                "Time": alert.get("timestamp", alert.get("created_at", alert.get("time", "-"))),
                "Machine": alert.get("unit_id", alert.get("machine_id", "-")),
                "Cycle": alert.get("cycle", "-"),
                "Predicted RUL": alert.get("predicted_rul", "-"),
                "Risk": str(alert.get("risk_level", alert.get("condition", "-"))).upper(),
                "Safety Action": alert.get("safety_action", alert.get("action", "-")),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    except requests.RequestException as exc:
        st.error(f"Unable to load alert history: {exc}")

    st.markdown("### Automatic notification behavior")
    st.info(
        "When the dashboard loads a machine whose deterministic safety state is CRITICAL, "
        "the app automatically calls the existing /send-alert endpoint. Your backend "
        "deduplication prevents repeated emails for the same alert. For notification "
        "while the dashboard is completely closed, use a backend scheduler/service."
    )


def render_knowledge_base():
    render_page_title(
        "Knowledge Base",
        "Clean view of maintenance guidance returned by the RAG endpoint.",
    )

    unit_id = st.number_input(
        "Machine / Engine ID",
        min_value=1,
        max_value=100,
        value=int(st.session_state.selected_unit_id),
        step=1,
        key="knowledge_unit",
    )
    st.session_state.selected_unit_id = unit_id

    question = st.text_input(
        "Knowledge query",
        value="maintenance failure safety RUL",
        help="Used only for display context if the backend endpoint supports query-based retrieval.",
    )

    if st.button("Retrieve Knowledge", type="primary"):
        try:
            response = api_get(f"/machine/{unit_id}/maintenance")
            if response.status_code != 200:
                st.error(f"Knowledge endpoint returned HTTP {response.status_code}.")
                return

            payload = response.json()
            items = normalize_knowledge(payload)

            if not items:
                st.info("No relevant knowledge was returned.")
                return

            st.success(f"Retrieved {len(items)} knowledge item(s).")
            for index, item in enumerate(items, 1):
                with st.expander(
                    f"{index}. {item['source']}  •  relevance {item['score']}",
                    expanded=index == 1,
                ):
                    st.write(item["text"])

        except requests.RequestException as exc:
            st.error(f"Knowledge service error: {exc}")

    st.caption(f"Query context: {question}")
    st.caption("Implementation note: the current RAG uses keyword matching, not embeddings/vector search.")


def render_chatbot():
    render_page_title(
        "Edge AI Assistant",
        "Conversational maintenance decision support with deterministic safety priority.",
    )

    unit_id = st.number_input(
        "Machine / Engine ID",
        min_value=1,
        max_value=100,
        value=int(st.session_state.selected_unit_id),
        step=1,
        key="chat_unit",
    )
    st.session_state.selected_unit_id = unit_id

    if st.session_state.chat_machine_id != unit_id:
        st.session_state.chat_machine_id = unit_id
        st.session_state.chat_messages = []

    c1, c2 = st.columns([1, 1])
    with c1:
        st.success("● Local Llama 3.2 • Ollama")
    with c2:
        if st.button(
            "Clear Conversation",
            use_container_width=True,
            type="secondary",
            key="clear_chat",
        ):
            st.session_state.chat_messages = []
            st.rerun()

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask Edge AI about this machine...")

    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Edge AI is analyzing..."):
                try:
                    response = api_post(
                        f"/machine/{unit_id}/chat",
                        {
                            "question": question,
                            "conversation_history": st.session_state.chat_messages,
                        },
                        timeout=90,
                    )
                    if response.status_code == 200:
                        payload = response.json()
                        answer = payload.get("answer", "No response generated.")
                        st.write(answer)
                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": answer,
                        })
                    else:
                        st.error(f"Chat endpoint returned HTTP {response.status_code}.")
                except requests.exceptions.ConnectionError:
                    st.error("Backend API is not running.")
                except requests.RequestException as exc:
                    st.error(f"Chat service error: {exc}")

    st.markdown(
        """
        <div style="
            background:#eef5ff;
            color:#174a7e;
            border:1px solid #b8d2ee;
            border-radius:8px;
            padding:12px 16px;
            font-size:14px;
            font-weight:500;
        ">
            Safety priority: the deterministic safety engine has priority.
            The AI assistant cannot override its safety action.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_settings():
    render_page_title(
        "Settings",
        "System configuration and implementation details.",
    )

    st.markdown("### Edge AI Architecture")
    st.caption("This section intentionally uses native Streamlit components, not raw HTML markup.")

    architecture = [
        ("1. Prediction", "Random Forest RUL model", "48 engineered features"),
        ("2. Safety", "Deterministic safety engine", "RUL thresholds + critical persistence"),
        ("3. Knowledge", "Keyword-based RAG", "Maintenance knowledge files"),
        ("4. AI", "Local Llama 3.2 3B", "Ollama decision support"),
        ("5. Notification", "Email + alert history", "Existing FastAPI notification endpoint"),
        ("6. Dashboard", "Streamlit control center", "Machine, sensor, alerts and chat views"),
    ]

    for title, value, detail in architecture:
        with st.container(border=True):
            c1, c2 = st.columns([1.3, 3])
            with c1:
                st.markdown(f"**{title}**")
            with c2:
                st.markdown(f"**{value}**")
                st.caption(detail)

    st.markdown("### Model & System Information")
    info = pd.DataFrame([
        ["Prediction model", "Random Forest Regression"],
        ["AI model", "Llama 3.2 3B via Ollama"],
        ["RAG implementation", "Keyword matching over project knowledge base"],
        ["Backend", "FastAPI"],
        ["Frontend", "Streamlit"],
        ["Safety priority", "Deterministic engine overrides AI recommendation"],
        ["Dataset", "NASA C-MAPSS FD001"],
        ["Feature set", "48 engineered model features; 20-feature edge experiment"],
    ], columns=["Component", "Implementation"])
    st.dataframe(info, use_container_width=True, hide_index=True)

    st.markdown("### Notification Configuration")
    st.info(
        "SMTP credentials remain in the backend .env file. Do not place passwords "
        "or API secrets inside this dashboard code."
    )

    st.markdown("### Backend Health")
    try:
        response = api_get("/health", timeout=5)
        if response.status_code == 200:
            st.success(f"Backend healthy: {response.json()}")
        else:
            st.error(f"Backend returned HTTP {response.status_code}.")
    except requests.RequestException:
        st.error("Backend API is not reachable.")


# ============================================================
# ROUTER
# ============================================================

render_sidebar()
render_header()

page = st.session_state.active_page

if page == "Dashboard":
    render_dashboard()
elif page == "Machines":
    render_machines()
elif page == "Sensor Data":
    render_sensor_data()
elif page == "Alerts & History":
    render_alert_history()
elif page == "Knowledge Base":
    render_knowledge_base()
elif page == "Chatbot":
    render_chatbot()
elif page == "Settings":
    render_settings()
else:
    st.session_state.active_page = "Dashboard"
    st.rerun()


st.markdown(
    """
    <div class="footer-note">
        Edge AI • Predictive Maintenance • Safety-Constrained Decision Support
    </div>
    """,
    unsafe_allow_html=True,
)
