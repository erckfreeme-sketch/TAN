"""
EE 322L Capsule Project: Transformer & Protection Advisor (Streamlit / web version)
Course: EE 322L - Electrical Apparatus and Devices (Lab), Bicol University

Web port of the Tkinter "Neon Violet" desktop app.
  Module 1: Equivalent circuit parameter extraction + live schematic (Lab 2)
  Module 2: Efficiency & %VR simulator (Lab 3)
  Module 3: Protection sizing & log-log TCC plot (Lab 8)
  Module 4: 3-dataset validation suite & robustness test log
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Transformer & Protection Advisor",
    page_icon="⚡",
    layout="wide",
)

# ------------------------------------------------------------------------------
# Palette (same colors as the Tkinter dark theme)
# ------------------------------------------------------------------------------
C = {
    "bg_root": "#140e29",
    "bg_card": "#1e163b",
    "bg_sub": "#281e4d",
    "track": "#31255c",
    "border": "#3e2f73",
    "text": "#f8fafc",
    "muted": "#a59ec9",
    "magenta": "#ec1d7e",
    "violet": "#8b5cf6",
    "gold": "#eab308",
    "cyan": "#22d3ee",
}

STANDARD_FUSE_RATINGS = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150,
                         175, 200, 225, 250, 300, 400]
STANDARD_CB_RATINGS = [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175,
                       200, 225, 250, 300, 350, 400, 500, 600]

REAL_DATASETS = {
    "1": {
        "name": "10 kVA, 2400/240 V Distribution Transformer (BU EE 322L Baseline)",
        "kVA": 10.0, "V1": 2400.0, "V2": 240.0,
        "V_oc": 240.0, "I_oc": 3.2, "P_oc": 180.0,
        "V_sc": 96.0, "I_sc": 4.17, "P_sc": 240.0,
    },
    "2": {
        "name": "100 kVA, 11000/415 V Industrial Step-Down Transformer",
        "kVA": 100.0, "V1": 11000.0, "V2": 415.0,
        "V_oc": 415.0, "I_oc": 8.5, "P_oc": 650.0,
        "V_sc": 440.0, "I_sc": 9.09, "P_sc": 1250.0,
    },
    "3": {
        "name": "25 kVA, 2400/240 V Rural Feeder Transformer",
        "kVA": 25.0, "V1": 2400.0, "V2": 240.0,
        "V_oc": 240.0, "I_oc": 4.8, "P_oc": 220.0,
        "V_sc": 105.0, "I_sc": 10.42, "P_sc": 380.0,
    },
}

PRESET_LABELS = {
    "1 - 10 kVA, 2400/240V (Lab 2 Baseline)": "1",
    "2 - 100 kVA, 11000/415V (Industrial Substation)": "2",
    "3 - 25 kVA, 2400/240V (Rural Feeder)": "3",
    "Manual Input": None,
}

INPUT_FIELDS = [
    ("kVA", "Rating (kVA)"), ("V1", "V1 Primary (V)"), ("V2", "V2 Secondary (V)"),
    ("V_oc", "Voc (V)"), ("I_oc", "Ioc (A)"), ("P_oc", "Poc (W)"),
    ("V_sc", "Vsc (V)"), ("I_sc", "Isc (A)"), ("P_sc", "Psc (W)"),
]

# ------------------------------------------------------------------------------
# Custom CSS: neon cards, tabs, metrics
# ------------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    .block-container, .stMainBlockContainer {{ padding-top: 6rem !important; max-width: 1400px; }}
    h1.neon-title {{ color: {C['magenta']}; font-size: 2rem; margin: 0; padding: .25rem 0 .1rem 0; line-height: 1.35; overflow: visible; }}
    p.neon-sub {{ opacity: .7; margin: 0 0 .6rem 0; font-size: .9rem; }}
    .neon-card {{
        background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.35);
        border-radius: 14px; padding: 12px 16px; margin-bottom: 10px;
    }}
    .neon-card h4 {{ color: {C['magenta']}; margin: 0 0 6px 0; font-size: .95rem; }}
    .pill-row {{ display: flex; justify-content: space-between;
        font-size: .8rem; font-weight: 700; margin-bottom: 3px; }}
    .pill-val {{ color: var(--accent); }}
    .pill-track {{ background: rgba(128,128,128,.25); border-radius: 999px; height: 20px; width: 100%; }}
    .pill-fill {{ background: var(--accent); border-radius: 999px; height: 20px;
        min-width: 40px; color: #fff; font-size: .72rem; font-weight: 700;
        display: flex; align-items: center; padding-left: 10px; box-sizing: border-box; }}
    .console {{
        background: rgba(128,128,128,.14); color: color-mix(in srgb, #eab308 65%, currentColor); border-radius: 10px;
        padding: 10px 12px; font-family: Consolas, 'DejaVu Sans Mono', monospace;
        font-size: .8rem; white-space: pre-wrap; min-height: 190px;
    }}
    button[data-baseweb="tab"] {{ font-weight: 700; }}
    [class*="st-key-card_"] {{
        background: rgba(128,128,128,.10); border-radius: 14px;
    }}
    .card-h {{ color: {C['magenta']}; margin: 0 0 6px 0; font-size: .95rem; font-weight: 700; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CORE CALCULATIONS (same math as the Tkinter calculate_module1/2/3)
# ==============================================================================
def safe_float(text):
    """Return a float, or None if text is not a finite number."""
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def extract_params(kVA, V1, V2, V_oc, I_oc, P_oc, V_sc, I_sc, P_sc):
    """Open/short-circuit parameter extraction. Raises ValueError on bad input."""
    vals = (kVA, V1, V2, V_oc, I_oc, P_oc, V_sc, I_sc, P_sc)
    if any(v is None or not math.isfinite(v) for v in vals):
        raise ValueError("All fields must be valid numbers.")
    if min(vals) <= 0:
        raise ValueError("All values must be strictly positive (> 0).")

    log = []
    a = V1 / V2
    S_oc = V_oc * I_oc
    if P_oc > S_oc:
        log.append(f"[!] PHYSICAL GUARD (TC-05): Poc ({P_oc:.1f}W) > Soc ({S_oc:.1f}VA). "
                   f"Clamped to 0.95 * Soc.")
        P_oc = S_oc * 0.95

    pf0 = P_oc / S_oc
    I_c = I_oc * pf0
    I_m = math.sqrt(max(0.0, I_oc ** 2 - I_c ** 2))
    Rc_LV = V_oc / (I_c if I_c > 0 else 1e-6)
    Xm_LV = V_oc / (I_m if I_m > 0 else 1e-6)

    Zeq_HV = V_sc / I_sc
    Req_HV = P_sc / (I_sc ** 2)
    if Req_HV > Zeq_HV:
        log.append("[!] PHYSICAL GUARD: Req_HV > Zeq_HV. Clamped to 0.9 * Zeq_HV.")
        Req_HV = 0.9 * Zeq_HV
    Xeq_HV = math.sqrt(max(0.0, Zeq_HV ** 2 - Req_HV ** 2))

    return {
        "kVA": kVA, "V1": V1, "V2": V2, "a": a, "S_oc": S_oc, "P_oc": P_oc, "P_sc": P_sc,
        "pf0": pf0, "I_c": I_c, "I_m": I_m, "I_oc": I_oc,
        "Rc_LV": Rc_LV, "Xm_LV": Xm_LV,
        "Zeq_HV": Zeq_HV, "Req_HV": Req_HV, "Xeq_HV": Xeq_HV,
        "Zeq_LV": Zeq_HV / a ** 2, "Req_LV": Req_HV / a ** 2, "Xeq_LV": Xeq_HV / a ** 2,
        "log": log,
    }


def calc_eff(x, pf, S_rated, P_core, P_cu_fl):
    P_out = x * S_rated * pf
    total_loss = P_core + (x ** 2) * P_cu_fl
    return (P_out / (P_out + total_loss)) * 100.0 if (P_out + total_loss) > 0 else 0.0


def calc_vr(x, pf, lead, I2_rated, Req_LV, Xeq_LV, V2_rated):
    rad = math.acos(min(1.0, max(-1.0, pf)))
    if lead:
        rad = -rad
    delta_v = x * I2_rated * (Req_LV * math.cos(rad) + Xeq_LV * math.sin(rad))
    return (delta_v / V2_rated) * 100.0


def trip_time(I, I_pickup, k):
    ratio = I / I_pickup
    return k / (ratio - 1.0) if ratio > 1.0 else float("inf")


# ==============================================================================
# UI HELPERS
# ==============================================================================
def donut(pct, center_text, title, accent):
    pct = max(0.0, min(100.0, pct))
    fig = go.Figure(go.Pie(
        values=[max(pct, 0.001), max(100 - pct, 0.001)], hole=0.74, sort=False,
        direction="clockwise", rotation=0, textinfo="none", hoverinfo="skip",
        marker=dict(colors=[accent, "rgba(128,128,128,0.25)"], line=dict(width=0)),
    ))
    fig.update_layout(
        showlegend=False, height=190, margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(text=f"<b>{center_text}</b>", x=0.5, y=0.54, showarrow=False,
                 font=dict(size=20, color=accent)),
            dict(text=f"<b>{title}</b>", x=0.5, y=0.38, showarrow=False,
                 font=dict(size=9, color="rgba(128,128,128,1)")),
        ],
    )
    return fig


def gauge_block(col, pct, center_text, title, caption, accent, key):
    with col:
        st.plotly_chart(donut(pct, center_text, title, accent), key=key,
                        config={"displayModeBar": False})
        st.markdown(
            f"<div style='text-align:center;font-weight:700;font-size:.8rem;"
            f"margin-top:-12px'>{caption}</div>",
            unsafe_allow_html=True,
        )


def pill_bar(title, pct, value_text, accent):
    pct = max(0.0, min(100.0, pct))
    st.markdown(
        f"<div style='--accent:{accent};margin-bottom:14px'>"
        f"<div class='pill-row'><span>{title}</span><span class='pill-val'>{value_text}</span></div>"
        f"<div class='pill-track'><div class='pill-fill' style='width:{pct:.1f}%'>"
        f"{pct:.0f}%</div></div></div>",
        unsafe_allow_html=True,
    )


def plotly_dark(fig, title, xtitle, ytitle, height=430):
    grid = "rgba(128,128,128,0.25)"
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=C["magenta"], size=14)),
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=50, r=20, t=50, b=45),
        xaxis=dict(title=xtitle, gridcolor=grid, griddash="dot", zerolinecolor=grid),
        yaxis=dict(title=ytitle, gridcolor=grid, griddash="dot", zerolinecolor=grid),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=grid, borderwidth=1),
        hovermode="closest",
    )
    return fig


def schematic_svg(rc, xm, req, xeq, v2, a):
    w, h = 900, 190
    yt, yb = 50, 150
    ym = (yt + yb) // 2
    x_in, x_rc, x_xm, x_ser, x_req, x_xeq, x_out = 70, 250, 340, 440, 540, 680, 800
    wire, mag, gold, vio, txt = "currentColor", C["magenta"], C["gold"], C["violet"], "currentColor"

    def line(x1, y1, x2, y2):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{wire}" stroke-width="2"/>'

    def dot(x, y):
        return f'<circle cx="{x}" cy="{y}" r="5" fill="{mag}"/>'

    def label(x, y, s, color, anchor="middle", size=12):
        parts = s.split("\n")
        out = f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="700" text-anchor="{anchor}" font-family="Segoe UI, sans-serif">'
        for i, p in enumerate(parts):
            out += f'<tspan x="{x}" dy="{0 if i == 0 else 14}">{p}</tspan>'
        return out + "</text>"

    coil_xm = "".join(
        f'<path d="M {x_xm} {ym - 18 + i * 9} a 8 4.5 0 0 1 0 9" fill="none" stroke="{vio}" stroke-width="2.2"/>'
        for i in range(4))
    coil_xeq = "".join(
        f'<path d="M {x_xeq - 24 + i * 12} {yt} a 6 8 0 0 1 12 0" fill="none" stroke="{vio}" stroke-width="2.2"/>'
        for i in range(4))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;color:inherit">',
        line(x_in, yt, x_ser, yt), line(x_in, yb, x_out, yb),
        dot(x_in, yt), dot(x_in, yb),
        label(x_in - 12, ym - 6, f"V1'\n({v2})\na={a}", mag, "end"),
        line(x_rc, yt, x_xm, yt),
        line(x_rc, yb, x_xm, yb),
        line(x_rc, yt, x_rc, ym - 18),
        f'<rect x="{x_rc - 10}" y="{ym - 18}" width="20" height="36" fill="none" stroke="{gold}" stroke-width="2.2"/>',
        line(x_rc, ym + 18, x_rc, yb),
        label(x_rc - 16, ym - 4, f"Rc\n{rc}", gold, "end"),
        line(x_xm, yt, x_xm, ym - 18),
        coil_xm,
        line(x_xm, ym + 18, x_xm, yb),
        label(x_xm + 16, ym - 4, f"jXm\n{xm}", vio, "start"),
        line(x_ser, yt, x_req - 24, yt),
        f'<rect x="{x_req - 24}" y="{yt - 10}" width="48" height="20" fill="none" stroke="{gold}" stroke-width="2.2"/>',
        label(x_req, yt - 18, f"Req = {req}", gold),
        line(x_req + 24, yt, x_xeq - 24, yt),
        coil_xeq,
        label(x_xeq, yt - 18, f"jXeq = {xeq}", vio),
        line(x_xeq + 24, yt, x_out, yt),
        dot(x_out, yt), dot(x_out, yb),
        label(x_out + 12, ym - 4, f"V2 Load\n({v2})", txt, "start"),
        "</svg>",
    ]
    return "".join(parts)


# ==============================================================================
# SESSION STATE (replaces the Tkinter shared_* DoubleVars)
# ==============================================================================
def load_preset_into_state(ds):
    for key, _ in INPUT_FIELDS:
        st.session_state[f"in_{key}"] = float(ds[key])


def on_preset_change():
    ds_key = PRESET_LABELS.get(st.session_state["preset"])
    if ds_key in REAL_DATASETS:
        load_preset_into_state(REAL_DATASETS[ds_key])


def on_manual_edit():
    st.session_state["preset"] = "Manual Input"


if "preset" not in st.session_state:
    st.session_state["preset"] = "1 - 10 kVA, 2400/240V (Lab 2 Baseline)"
    load_preset_into_state(REAL_DATASETS["1"])

M2_DEFAULTS = {"m2_kVA": 10.0, "m2_Pcore": 180.0, "m2_Pcu": 240.0,
               "m2_Req": 0.13802, "m2_Xeq": 0.18426, "m2_V2": 240.0}
for k, v in M2_DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown("<h1 class='neon-title'>⚡ TRANSFORMER & PROTECTION ADVISOR</h1>"
            "<p class='neon-sub'>EE 322L Capsule Project • Department of Electrical Engineering • "
            "Bicol University</p>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📐 Module 1: Parameters (Lab 2)",
    "📈 Module 2: Efficiency & %VR (Lab 3)",
    "🛡️ Module 3: Protection (Lab 8)",
    "🧪 Module 4: 3-Dataset Validation",
])

# ==============================================================================
# MODULE 1
# ==============================================================================
with tab1:
    left, right = st.columns([1, 3], gap="medium")

    with left:
        st.markdown("<div class='neon-card'><div class='card-h'>⚙️ Test & Nameplate Inputs</div></div>",
                    unsafe_allow_html=True)
        st.selectbox("Benchmark Preset", list(PRESET_LABELS.keys()), key="preset",
                     on_change=on_preset_change)
        groups = [("1. Nameplate Ratings", 0, 3), ("2. Open-Circuit Test (LV Side)", 3, 6),
                  ("3. Short-Circuit Test (HV Side)", 6, 9)]
        for gtitle, s, e in groups:
            st.markdown(f"**{gtitle}**")
            for key, lbl in INPUT_FIELDS[s:e]:
                st.number_input(lbl, key=f"in_{key}", min_value=0.0, format="%.2f",
                                step=None, on_change=on_manual_edit)

    p = None
    try:
        p = extract_params(*[safe_float(st.session_state[f"in_{k}"]) for k, _ in INPUT_FIELDS])
    except ValueError as err:
        right.error(f"⚠ INPUT WARNING: {err}")

    if p is not None:
        # Sync to Module 2 only when Module 1's results change (so Module 2 stays editable)
        sig = (p["kVA"], p["P_oc"], p["P_sc"], round(p["Req_LV"], 5), round(p["Xeq_LV"], 5), p["V2"])
        if st.session_state.get("m2_sig") != sig:
            st.session_state.update({
                "m2_kVA": p["kVA"], "m2_Pcore": p["P_oc"], "m2_Pcu": p["P_sc"],
                "m2_Req": round(p["Req_LV"], 5), "m2_Xeq": round(p["Xeq_LV"], 5),
                "m2_V2": p["V2"], "m2_sig": sig,
            })

        with right:
            with st.container(border=True, key="card_m1_gauges"):
                g1, g2, g3, pills = st.columns([1, 1, 1, 2.4], gap="small")
                gauge_block(g1, p["pf0"] * 100, f"{p['pf0']:.2f}", "NO-LOAD PF",
                            "Excitation PF", C["magenta"], "g_pf0")
                gauge_block(g2, p["I_c"] / p["I_oc"] * 100, f"{p['I_c'] / p['I_oc'] * 100:.0f}%",
                            "CORE CURRENT", "Ic / Ioc Ratio", C["violet"], "g_ic")
                gauge_block(g3, p["I_m"] / p["I_oc"] * 100, f"{p['I_m'] / p['I_oc'] * 100:.0f}%",
                            "MAG CURRENT", "Im / Ioc Ratio", C["gold"], "g_im")
                with pills:
                    tot = p["P_oc"] + p["P_sc"]
                    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
                    pill_bar("Core Loss Share (P_core / Total Loss)", p["P_oc"] / tot * 100,
                             f"{p['P_oc']:.1f} W", C["magenta"])
                    pill_bar("FL Copper Loss Share (P_cu / Total Loss)", p["P_sc"] / tot * 100,
                             f"{p['P_sc']:.1f} W", C["gold"])

            with st.container(border=True, key="card_m1_schem"):
                st.markdown("<div class='card-h'>🔌 Live Referred Equivalent Circuit Schematic (LV Side Reference)</div>", unsafe_allow_html=True)
                st.markdown(schematic_svg(
                    f"{p['Rc_LV']:.1f} Ω", f"{p['Xm_LV']:.1f} Ω", f"{p['Req_LV']:.4f} Ω",
                    f"{p['Xeq_LV']:.4f} Ω", f"{p['V2']:.0f}V", f"{p['a']:.1f}"),
                    unsafe_allow_html=True)

            tcol, lcol = st.columns([3, 2], gap="small")
            a2 = p["a"] ** 2
            table = pd.DataFrame([
                ("Turns Ratio (a = V1/V2)", f"{p['a']:.4f}", f"{p['a']:.4f}"),
                ("Core Resistance (Rc)", f"{p['Rc_LV'] * a2:.2f} Ω", f"{p['Rc_LV']:.2f} Ω"),
                ("Magnetizing Reactance (Xm)", f"{p['Xm_LV'] * a2:.2f} Ω", f"{p['Xm_LV']:.2f} Ω"),
                ("Equivalent Resistance (Req)", f"{p['Req_HV']:.4f} Ω", f"{p['Req_LV']:.5f} Ω"),
                ("Equivalent Reactance (Xeq)", f"{p['Xeq_HV']:.4f} Ω", f"{p['Xeq_LV']:.5f} Ω"),
                ("Total Impedance (Zeq)", f"{p['Zeq_HV']:.4f} Ω", f"{p['Zeq_LV']:.5f} Ω"),
            ], columns=["Circuit Parameter", "HV Side", "LV Side"])
            with tcol:
                st.dataframe(table, hide_index=True)
                st.download_button("📥 Export Table to CSV", table.to_csv(index=False),
                                   file_name="transformer_equivalent_circuit.csv",
                                   mime="text/csv")
            with lcol:
                log_lines = ["=== LAB 2 TELEMETRY LOG ===", *p["log"],
                             f"> Turns Ratio (a) : {p['a']:.2f}",
                             f"> Soc (No-Load)   : {p['S_oc']:.2f} VA",
                             f"> Ic / Im         : {p['I_c']:.3f} A / {p['I_m']:.3f} A",
                             f"> I2 Rated        : {p['kVA'] * 1000 / p['V2']:.2f} A",
                             "[✓] Live-synced to Module 2."]
                st.markdown(f"<div class='console'>{chr(10).join(log_lines)}</div>",
                            unsafe_allow_html=True)

# ==============================================================================
# MODULE 2
# ==============================================================================
with tab2:
    left, right = st.columns([1, 3], gap="medium")
    with left:
        st.markdown("<div class='neon-card'><div class='card-h'>🎛️ Interactive Load Controls</div></div>",
                    unsafe_allow_html=True)
        st.number_input("Rating (kVA)", key="m2_kVA", min_value=0.0, format="%.2f", step=None)
        st.number_input("Core Loss P_core (W)", key="m2_Pcore", min_value=0.0, format="%.2f", step=None)
        st.number_input("FL Copper P_cu (W)", key="m2_Pcu", min_value=0.0, format="%.2f", step=None)
        st.number_input("Req (LV, Ω)", key="m2_Req", min_value=0.0, format="%.5f", step=None)
        st.number_input("Xeq (LV, Ω)", key="m2_Xeq", min_value=0.0, format="%.5f", step=None)
        st.number_input("Rated V2 (V)", key="m2_V2", min_value=0.0, format="%.2f", step=None)
        sim_x = st.slider("Load Fraction (x), p.u.", 0.05, 1.50, 1.00, 0.01)
        sim_pf = st.slider("Power Factor (PF)", 0.50, 1.00, 0.80, 0.01)
        pf_type = st.radio("Load Reactive Characteristic", ["Lagging", "Leading"], horizontal=True)

    S_rated = st.session_state["m2_kVA"] * 1000.0
    P_core, P_cu_fl = st.session_state["m2_Pcore"], st.session_state["m2_Pcu"]
    Req2, Xeq2, V2r = st.session_state["m2_Req"], st.session_state["m2_Xeq"], st.session_state["m2_V2"]

    with right:
        if min(S_rated, P_core, P_cu_fl, Req2, Xeq2, V2r) <= 0:
            st.warning("⚠ All Module 2 parameters must be strictly positive (> 0).")
        else:
            is_lead = pf_type == "Leading"
            I2_rated = S_rated / V2r
            x_peak = math.sqrt(P_core / P_cu_fl)
            eff_f = lambda x, pf: calc_eff(x, pf, S_rated, P_core, P_cu_fl)
            vr_f = lambda x, pf, ld: calc_vr(x, pf, ld, I2_rated, Req2, Xeq2, V2r)

            live_eff = eff_f(sim_x, sim_pf)
            live_vr = vr_f(sim_x, sim_pf, is_lead)
            v2_term = V2r * (1.0 - live_vr / 100.0)

            with st.container(border=True, key="card_m2_gauges"):
                g1, g2, pills = st.columns([1, 1, 2.6], gap="small")
                gauge_block(g1, live_eff, f"{live_eff:.1f}%", "EFFICIENCY",
                            f"Peak @ x={x_peak:.2f}", C["magenta"], "g_eff")
                gauge_block(g2, sim_x / 1.5 * 100, f"{sim_x * 100:.0f}%", "LOAD %",
                            f"PF {sim_pf:.2f} {pf_type[:3]}", C["violet"], "g_load")
                with pills:
                    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
                    pill_bar("Voltage Regulation Magnitude (|%VR|)", min(100.0, abs(live_vr) * 10),
                             f"{live_vr:+.2f}%", C["gold"])
                    pill_bar("Secondary Terminal Voltage (V2)", min(100.0, v2_term / (V2r * 1.1) * 100),
                             f"{v2_term:.1f} V", C["magenta"])

            xs = np.linspace(0.02, 1.50, 250)
            e1 = [eff_f(x, 1.0) for x in xs]
            ec = [eff_f(x, sim_pf) for x in xs]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=xs, y=e1, name="Unity PF (1.0)", mode="lines",
                                     line=dict(color=C["violet"], width=2.4),
                                     fill="tozeroy", fillcolor="rgba(139,92,246,0.12)",
                                     hovertemplate="Load %{x:.2f} p.u.<br>Eff %{y:.2f}%<extra></extra>"))
            fig.add_trace(go.Scatter(x=xs, y=ec, name=f"Selected PF ({sim_pf:.2f})", mode="lines",
                                     line=dict(color=C["magenta"], width=2.6),
                                     fill="tozeroy", fillcolor="rgba(236,29,126,0.22)",
                                     hovertemplate="Load %{x:.2f} p.u.<br>Eff %{y:.2f}%<extra></extra>"))
            fig.add_vline(x=x_peak, line=dict(color=C["gold"], dash="dot", width=1.6),
                          annotation_text=f"Peak Eff (x={x_peak:.2f})",
                          annotation_font_color=C["gold"])
            fig.add_trace(go.Scatter(x=[sim_x], y=[live_eff], mode="markers",
                                     name=f"Live Pt ({sim_x:.2f}x, {live_eff:.1f}%)",
                                     marker=dict(size=13, color=C["gold"],
                                                 line=dict(color=C["magenta"], width=2.5))))
            plotly_dark(fig, "Transformer Efficiency Curve (Hover Over Curve to Inspect)",
                        "Load Fraction (x)", "Efficiency (%)")
            fig.update_yaxes(range=[max(0, min(ec) - 8), 101])
            st.plotly_chart(fig, key="eff_plot")

            cases = [("▶ Selected Point", sim_x, sim_pf, is_lead),
                     ("FL, Unity PF", 1.0, 1.0, False), ("FL, 0.8 Lagging", 1.0, 0.8, False),
                     ("FL, 0.8 Leading", 1.0, 0.8, True), ("Peak Eff, 0.8 Lag", x_peak, 0.8, False)]
            st.dataframe(pd.DataFrame(
                [(n, f"{x:.2f}", f"{eff_f(x, pf):.2f}%", f"{vr_f(x, pf, ld):.2f}%")
                 for n, x, pf, ld in cases],
                columns=["Scenario", "Load (x)", "Efficiency (%)", "%VR"]), hide_index=True)

# ==============================================================================
# MODULE 3
# ==============================================================================
with tab3:
    left, right = st.columns([1, 3], gap="medium")
    with left:
        st.markdown("<div class='neon-card'><div class='card-h'>🛡️ Overcurrent Protection Sizing</div></div>",
                    unsafe_allow_html=True)
        I_load = st.slider("Peak Continuous Load (A)", 10.0, 250.0, 85.0, 1.0)
        sf = st.slider("Safety Factor (SF)", 1.00, 2.00, 1.25, 0.01)

    required_min = I_load * sf
    fuse_c = [r for r in STANDARD_FUSE_RATINGS if r >= required_min]
    fuse_rating = min(fuse_c) if fuse_c else STANDARD_FUSE_RATINGS[-1]
    cb_c = [cb for cb in STANDARD_CB_RATINGS if cb >= fuse_rating * 1.25]
    cb_rating = min(cb_c) if cb_c else STANDARD_CB_RATINGS[-1]
    k_fuse, k_cb = 8.0, 20.0
    fault_levels = [100.0, 250.0, 500.0, 1000.0, 2000.0]

    with right:
        with st.container(border=True, key="card_m3_gauges"):
            g1, g2, g3 = st.columns(3)
            gauge_block(g1, required_min / 600 * 100, f"{required_min:.0f}A", "MIN AMPACITY",
                        "Required Rating", C["gold"], "g_req")
            gauge_block(g2, fuse_rating / 400 * 100, f"{fuse_rating}A", "FUSE RATING",
                        "Downstream Fuse", C["magenta"], "g_fuse")
            gauge_block(g3, cb_rating / 600 * 100, f"{cb_rating}A", "BREAKER RATING",
                        "Upstream CB", C["violet"], "g_cb")

        if fuse_c == []:
            st.warning("Required rating exceeds the largest standard fuse (400 A); showing 400 A.")

        rows = []
        for I_f in fault_levels:
            t_f, t_b = trip_time(I_f, fuse_rating, k_fuse), trip_time(I_f, cb_rating, k_cb)
            ok = t_f < t_b and t_f != float("inf")
            rows.append((f"{I_f:.0f} A",
                         f"{t_f:.3f}" if t_f != float("inf") else "No Trip",
                         f"{t_b:.3f}" if t_b != float("inf") else "No Trip",
                         f"{t_b - t_f:.3f}" if t_f != float("inf") and t_b != float("inf") else "-",
                         "✓ PASSED" if ok else "✕ NO TRIP"))
        st.dataframe(pd.DataFrame(rows, columns=["Fault (A)", "Fuse (s)", "Breaker (s)",
                                                 "Margin (s)", "Status"]), hide_index=True)

        I_range = np.linspace(fuse_rating * 1.05, max(fault_levels) * 1.25, 400)
        tf = [trip_time(I, fuse_rating, k_fuse) for I in I_range]
        tb = [trip_time(I, cb_rating, k_cb) for I in I_range]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=I_range, y=tf, name=f"Downstream Fuse ({fuse_rating}A)",
                                 line=dict(color=C["magenta"], width=2.5)))
        fig.add_trace(go.Scatter(x=I_range, y=tb, name=f"Upstream Breaker ({cb_rating}A)",
                                 line=dict(color=C["violet"], width=2.5, dash="dash"),
                                 fill="tonexty", fillcolor="rgba(139,92,246,0.12)"))
        px_, py_ = [], []
        for f_pt in fault_levels:
            a_, b_ = trip_time(f_pt, fuse_rating, k_fuse), trip_time(f_pt, cb_rating, k_cb)
            if a_ != float("inf") and b_ != float("inf"):
                px_ += [f_pt, f_pt]
                py_ += [a_, b_]
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="markers", name="Fault points",
                                 marker=dict(size=9, color=C["gold"],
                                             line=dict(color=C["magenta"], width=1.8))))
        plotly_dark(fig, "Log-Log Time-Current Coordination Curve (Lab 8)",
                    "Fault Current (A)", "Operating Trip Time (seconds)")
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
        st.plotly_chart(fig, key="tcc_plot")

# ==============================================================================
# MODULE 4
# ==============================================================================
def run_robustness_tests():
    base = REAL_DATASETS["1"]
    args = [base[k] for k, _ in INPUT_FIELDS]

    def with_value(idx, val):
        a = list(args)
        a[idx] = val
        return a

    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    idx = {k: i for i, (k, _) in enumerate(INPUT_FIELDS)}
    tests = []
    tests.append(("TC-01", "'abc' / text string in a numeric field",
                  "safe_float returns None; extraction rejects it without crashing",
                  safe_float("abc") is None and raises(lambda: extract_params(*with_value(idx["I_oc"], safe_float("abc"))))))
    tests.append(("TC-02", "-50.0 (negative current/voltage)",
                  "Reject negative values; require strictly positive inputs (> 0)",
                  raises(lambda: extract_params(*with_value(idx["V_oc"], -50.0)))))
    tests.append(("TC-03", "0.0 V (zero secondary voltage)",
                  "Reject division by zero; require positive voltage entry",
                  raises(lambda: extract_params(*with_value(idx["V2"], 0.0)))))
    tests.append(("TC-04", "Unknown preset key / NaN input",
                  "Unknown preset resolves to None (manual); NaN is rejected",
                  PRESET_LABELS.get("XYZ") is None
                  and raises(lambda: extract_params(*with_value(idx["P_sc"], float("nan"))))))
    res = extract_params(*with_value(idx["P_oc"], 5000.0))
    tests.append(("TC-05", "Poc > Voc * Ioc (unphysical power)",
                  "Auto-adjust Poc = 0.95 * Soc and log a physical guard warning",
                  abs(res["P_oc"] - 0.95 * res["S_oc"]) < 1e-9 and len(res["log"]) > 0))
    return tests


with tab4:
    if st.button("🧪 Re-Run Automated 3-Dataset Validation Suite & Test Log"):
        st.toast("Validation suite re-run")

    st.markdown("<div class='neon-card'><div class='card-h'>1. Real Transformer Benchmark Validation Summary</div></div>",
                unsafe_allow_html=True)
    ds_rows = []
    for ds in REAL_DATASETS.values():
        r = extract_params(ds["kVA"], ds["V1"], ds["V2"], ds["V_oc"], ds["I_oc"], ds["P_oc"],
                           ds["V_sc"], ds["I_sc"], ds["P_sc"])
        x_max = math.sqrt(ds["P_oc"] / ds["P_sc"])
        eff_max = (x_max * ds["kVA"] * 1000) / (x_max * ds["kVA"] * 1000 + 2 * ds["P_oc"]) * 100
        ds_rows.append((ds["name"], f"{r['a']:.2f}", f"{r['Rc_LV']:.2f}", f"{r['Xm_LV']:.2f}",
                        f"{r['Req_HV']:.2f}", f"{r['Xeq_HV']:.2f}", f"{eff_max:.2f}%"))
    st.dataframe(pd.DataFrame(ds_rows, columns=[
        "Dataset", "Turns Ratio (a)", "Rc (LV, Ω)", "Xm (LV, Ω)", "Req (HV, Ω)",
        "Xeq (HV, Ω)", "Peak Eff (%)"]), hide_index=True)

    st.markdown("<div class='neon-card'><div class='card-h'>2. Robustness Test Log (TC-01 to TC-05 Crash-Proofing "
                "Matrix)</div></div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(
        [(t, i, e, "✓ PASSED" if ok else "✕ FAILED") for t, i, e, ok in run_robustness_tests()],
        columns=["Test ID", "Input Attempted", "Expected Crash-Proof Behavior", "Status"]),
        hide_index=True)
