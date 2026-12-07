"""Presentation layer for the CausalTwin Cloud control panel.

This module contains ONLY visual helpers (CSS + small HTML/SVG builders). It does
not touch any simulation, model, causal or optimisation code.

Visual direction: light industrial control panel — #d4d4d4 page, #e3e3e3 cards,
near-black ink, 1 px hard borders, square corners, mono telemetry numbers and a
single red accent reserved for alerts / highlighted causal paths.
"""
from __future__ import annotations

import html
from typing import Iterable, Sequence


# --------------------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------------------
PALETTE = dict(
    page="#d4d4d4",
    card="#e3e3e3",
    card_2="#dedede",
    card_3="#d8d8d8",
    ink="#1a1a1a",
    ink_2="#2f2f2f",
    muted="#5c5c5c",
    faint="#636363",
    border="#bcbcbc",
    border_soft="#cccccc",
    border_strong="#1a1a1a",
    bar="#b7b7b7",
    red="#fd3736",
    red_soft="#ffd1d0",
    amber="#a86a12",
    white="#ffffff",
)

TONES = dict(
    good=PALETTE["ink"],
    warn=PALETTE["amber"],
    bad=PALETTE["red"],
    neutral=PALETTE["ink"],
    accent=PALETTE["ink"],
)


# --------------------------------------------------------------------------------------
# Inline icons (16px, stroke = currentColor)
# --------------------------------------------------------------------------------------
_ICON_PATHS = {
    "shield": '<path d="M12 3l7 3v5c0 4.6-3.1 7.6-7 9-3.9-1.4-7-4.4-7-9V6l7-3z"/><path d="M9 12l2 2 4-4"/>',
    "activity": '<path d="M3 12h4l2.5-7 4 14 2.5-7h5"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="7" ry="3"/><path d="M5 5.5v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/><path d="M5 11.5v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6"/>',
    "cpu": '<rect x="7" y="7" width="10" height="10" rx="1.6"/><path d="M10 3v2M14 3v2M10 19v2M14 19v2M3 10h2M3 14h2M19 10h2M19 14h2"/>',
    "alert": '<path d="M12 3l9 16H3L12 3z"/><path d="M12 9v5M12 17h.01"/>',
    "route": '<circle cx="6" cy="6" r="2"/><circle cx="18" cy="18" r="2"/><path d="M8 6h5a4 4 0 014 4v4a4 4 0 004 4h-3"/><path d="M6 8v8h8"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2"/>',
    "gauge": '<path d="M4 18a8 8 0 1116 0"/><path d="M12 14l4-4"/><circle cx="12" cy="14" r="1.4"/>',
    "beaker": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 001.7 3h10.6a2 2 0 001.7-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "arrow_up": '<path d="M12 19V5M5 12l7-7 7 7"/>',
    "arrow_down": '<path d="M12 5v14M5 12l7 7 7-7"/>',
    "minus": '<path d="M5 12h14"/>',
    "menu": '<path d="M4 7h16M4 12h16M4 17h16"/>',
    "grid": '<rect x="4" y="4" width="7" height="7"/><rect x="13" y="4" width="7" height="7"/><rect x="4" y="13" width="7" height="7"/><rect x="13" y="13" width="7" height="7"/>',
}


def icon(name: str, size: int = 16, cls: str = "ico") -> str:
    paths = _ICON_PATHS.get(name, _ICON_PATHS["activity"])
    return (
        f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{paths}</svg>'
    )


# --------------------------------------------------------------------------------------
# Small formatting helpers
# --------------------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape(str(value), quote=True)


def fmt_pct(value, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def fmt_num(value, digits: int = 0) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def tone_for(value: float, good: float, warn: float, reverse: bool = False) -> str:
    """Return a tone name for a metric. `reverse` means lower is better."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "neutral"
    if reverse:
        if v <= good:
            return "good"
        if v <= warn:
            return "warn"
        return "bad"
    if v >= good:
        return "good"
    if v >= warn:
        return "warn"
    return "bad"


# --------------------------------------------------------------------------------------
# Sparkline (pure inline SVG – no data leaves the page)
# --------------------------------------------------------------------------------------
def sparkline(values: Iterable[float], color: str, width: int = 118, height: int = 28) -> str:
    vals: list[float] = []
    for v in values or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f == f:  # skip NaN
            vals.append(f)
    if len(vals) < 2:
        return '<span class="spark-empty"></span>'

    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span == 0:
        span = 1.0
    pad = 3
    usable = height - pad * 2
    n = len(vals)
    pts = []
    for i, v in enumerate(vals):
        x = (i / (n - 1)) * width
        y = pad + (1 - (v - lo) / span) * usable
        pts.append(f"{x:.1f},{y:.1f}")
    line = " ".join(pts)
    area = f"0,{height} {line} {width},{height}"
    return (
        f'<svg class="spark" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" aria-hidden="true">'
        f'<polygon points="{area}" fill="{color}" opacity="0.08"></polygon>'
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.5" '
        f'stroke-linecap="square" stroke-linejoin="miter"></polyline>'
        f"</svg>"
    )


# --------------------------------------------------------------------------------------
# Reusable HTML builders
# --------------------------------------------------------------------------------------
def chip(text: str, tone: str = "neutral", icon_name: str | None = None) -> str:
    color = TONES.get(tone, PALETTE["ink"])
    glyph = icon(icon_name, 11) if icon_name else ""
    return (
        f'<span class="chip" style="--chip:{color}">{glyph}'
        f'<span>{esc(text)}</span></span>'
    )


def stat_card(label: str, value: str, sub: str = "", tone: str = "neutral",
              icon_name: str = "activity", mono: bool = True, dark: bool = False) -> str:
    color = TONES.get(tone, PALETTE["ink"])
    sub_html = f'<div class="stat-sub">{esc(sub)}</div>' if sub else ""
    value_cls = "stat-value mono" if mono else "stat-value"
    dark_cls = " dark" if dark else ""
    return (
        f'<div class="stat-card{dark_cls}" style="--tone:{color}">'
        f'<div class="stat-top"><span class="stat-icon">{icon(icon_name, 14)}</span>'
        f'<span class="stat-label">{esc(label)}</span></div>'
        f'<div class="{value_cls}">{esc(value)}</div>'
        f"{sub_html}</div>"
    )


def kpi_card(label: str, value: str, unit: str = "", delta: str = "", delta_dir: str = "flat",
             delta_tone: str | None = None, tone: str = "neutral", icon_name: str = "activity",
             spark_values: Sequence[float] | None = None, footnote: str = "",
             dark: bool = False) -> str:
    color = TONES.get(tone, PALETTE["ink"])
    arrow = {"up": "↑", "down": "↓", "flat": "→"}.get(delta_dir, "→")
    delta_cls = delta_tone if delta_tone in ("good", "bad", "warn", "neutral") else delta_dir
    if delta_cls not in ("up", "down", "flat", "good", "bad", "warn", "neutral"):
        delta_cls = "flat"
    spark = sparkline(spark_values or [], color) if spark_values is not None else ""
    unit_html = f'<span class="kpi-unit">{esc(unit)}</span>' if unit else ""
    foot = ""
    if delta or footnote:
        foot = (
            f'<div class="kpi-foot"><span class="delta {delta_cls}">{arrow} {esc(delta)}</span>'
            f'<span class="kpi-note">{esc(footnote)}</span></div>'
        )
    dark_cls = " dark" if dark else ""
    return (
        f'<div class="kpi-card{dark_cls}" style="--tone:{color}">'
        f'<div class="kpi-top"><span class="kpi-icon">{icon(icon_name, 14)}</span>'
        f'<span class="kpi-label">{esc(label)}</span><span class="kpi-status"></span></div>'
        f'<div class="kpi-value">{esc(value)}{unit_html}</div>'
        f"{foot}"
        f'<div class="kpi-spark">{spark}</div>'
        f"</div>"
    )


def kpi_grid(cards: Sequence[str], cols: int = 4) -> str:
    return (
        f'<div class="kpi-grid" style="--cols:{max(1, int(cols))}">'
        + "".join(cards)
        + "</div>"
    )


def stat_grid(cards: Sequence[str], min_width: int = 150) -> str:
    return (
        f'<div class="stat-grid" style="--min:{min_width}px">' + "".join(cards) + "</div>"
    )


def panel(title: str, body: str, icon_name: str = "activity", right: str = "",
          sub: str = "", tone: str = "neutral", dark: bool = False, flat: bool = False) -> str:
    color = TONES.get(tone, PALETTE["ink"])
    right_html = f'<div class="panel-right">{right}</div>' if right else ""
    sub_html = f'<div class="panel-sub">{esc(sub)}</div>' if sub else ""
    extra = ""
    if dark:
        extra += " dark"
    if flat:
        extra += " flat"
    return (
        f'<div class="panel{extra}" style="--tone:{color}">'
        f'<div class="panel-head"><div class="panel-title-wrap">'
        f'<span class="panel-icon">{icon(icon_name, 14)}</span>'
        f'<div><div class="panel-title">{esc(title)}</div>{sub_html}</div></div>{right_html}</div>'
        f'<div class="panel-body">{body}</div></div>'
    )


def panel_grid(panels: Sequence[str], min_width: int = 300) -> str:
    return (
        f'<div class="panel-grid" style="--min:{min_width}px">' + "".join(panels) + "</div>"
    )


def kv_rows(rows: Sequence[tuple[str, str]]) -> str:
    out = []
    for k, v in rows:
        out.append(
            f'<div class="kv-row"><span class="kv-key">{esc(k)}</span>'
            f'<span class="kv-val">{v}</span></div>'
        )
    return '<div class="kv-list">' + "".join(out) + "</div>"


def bar_row(label: str, value: float, maximum: float, value_text: str, tone: str = "neutral") -> str:
    color = TONES.get(tone, PALETTE["ink"])
    pct = 0.0 if not maximum else max(0.0, min(100.0, (float(value) / float(maximum)) * 100.0))
    return (
        f'<div class="bar-row"><div class="bar-label"><span>{esc(label)}</span>'
        f'<span class="mono">{esc(value_text)}</span></div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;--tone:{color}"></div></div></div>'
    )


def note(text_html: str, tone: str = "neutral", icon_name: str = "alert") -> str:
    color = TONES.get(tone, PALETTE["ink"])
    return (
        f'<div class="note" style="--tone:{color}">{icon(icon_name, 14)}'
        f'<div>{text_html}</div></div>'
    )


# --------------------------------------------------------------------------------------
# Global CSS
# --------------------------------------------------------------------------------------
_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root{
  --page:#d4d4d4;
  --card:#e3e3e3;
  --card-2:#dedede;
  --card-3:#d8d8d8;
  --ink:#1a1a1a;
  --ink-2:#2f2f2f;
  --muted:#5c5c5c;
  --faint:#636363;
  --border:#bcbcbc;
  --border-soft:#cccccc;
  --border-strong:#1a1a1a;
  --bar:#b7b7b7;
  --red:#fd3736;
  --amber:#a86a12;
  --good:var(--ink);
  --bad:var(--red);
  --warn:var(--amber);
  --accent:var(--ink);
  --font:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;
  --mono:'JetBrains Mono','SFMono-Regular',Consolas,monospace;
}

html, body, .stApp, [data-testid="stAppViewContainer"]{
  background:var(--page) !important;
  color:var(--ink) !important;
  font-family:var(--font) !important;
}

[data-testid="stHeader"]{
  background:transparent !important;
  height:0 !important;
  min-height:0 !important;
  overflow:visible !important;
  z-index:1000000 !important;
}
#MainMenu, footer, [data-testid="stDecoration"],
[data-testid="stStatusWidget"]{ display:none !important; visibility:hidden !important; }
[data-testid="stToolbar"]{ background:transparent !important; padding:0 !important; }
[data-testid="stToolbar"] > div{ pointer-events:none; }
[data-testid="stToolbar"] [data-testid="stExpandSidebarButton"]{ pointer-events:auto; }

/* persistent sidebar toggle (native controls, restyled as one identical dark
   hamburger). Both states share the exact same fixed box so the icon cannot
   move when the sidebar opens or closes. */
[data-testid="stExpandSidebarButton"]{
  position:fixed !important;
  top:8px !important;
  left:10px !important;
  margin:0 !important;
  z-index:1000002 !important;
  width:34px !important; height:34px !important; min-height:34px !important;
  padding:0 !important; border-radius:0 !important;
  background:var(--ink) !important; color:#fff !important;
  border:1px solid var(--ink) !important;
  display:flex !important; align-items:center !important; justify-content:center !important;
  box-shadow:none !important; visibility:visible !important;
  transition:background .12s ease !important;
}
[data-testid="stSidebarCollapseButton"]{
  position:fixed !important;
  top:8px !important;
  left:10px !important;
  margin:0 !important;
  padding:0 !important;
  z-index:1000002 !important;
  display:block !important;
  visibility:visible !important; opacity:1 !important; pointer-events:auto !important;
}
[data-testid="stSidebarCollapseButton"] *{
  visibility:visible !important; pointer-events:auto !important;
}
[data-testid="stSidebarCollapseButton"] button{
  position:relative !important;
  width:34px !important; height:34px !important; min-height:34px !important;
  margin:0 !important;
  padding:0 !important; border-radius:0 !important;
  background:var(--ink) !important; color:#fff !important;
  border:1px solid var(--ink) !important;
  display:flex !important; align-items:center !important; justify-content:center !important;
  box-shadow:none !important; transition:background .12s ease !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapseButton"] button:hover{ background:#000 !important; }
/* remove the native material-icon glyph from layout entirely — its hidden
   wrapper still reserved ~24px and squeezed the drawn icon off-centre. */
[data-testid="stExpandSidebarButton"] > span,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] button > span,
[data-testid="stSidebarCollapseButton"] button svg{
  display:none !important;
}
/* one identical, absolutely centred three-line icon for both states */
[data-testid="stExpandSidebarButton"]::before,
[data-testid="stSidebarCollapseButton"] button::before{
  content:"" !important;
  position:absolute !important;
  top:50% !important; left:50% !important;
  width:15px !important; height:2px !important;
  margin:0 !important;
  transform:translate(-50%, -50%) !important;
  background:#fff !important; box-shadow:0 -5px 0 #fff, 0 5px 0 #fff !important;
  pointer-events:none !important;
}
[data-testid="stMain"]{ background:transparent !important; }
/* Disable browser scroll anchoring on the app scrollers: with async chart /
   component renders replacing content above the viewport, anchoring fights
   Streamlit's own scroll restoration and the page visibly jumps on module
   switches and reruns. The page must only move when the user scrolls it. */
[data-testid="stMain"], [data-testid="stSidebarContent"]{ overflow-anchor:none !important; }
.block-container{
  padding: .7rem 1.35rem 2.2rem !important;
  max-width: 1740px !important;
}
/* Reserve a single left rail for the fixed hamburger so the top bar, section
   heading and every card keep the same left edge when the sidebar is closed. */
body:has([data-testid="stExpandSidebarButton"]) .block-container{
  padding-left: calc(1.35rem + 38px) !important;
}
[data-testid="stVerticalBlock"]{ gap:.7rem; }
[data-testid="stElementContainer"]{ animation: ct-fade .18s ease both; }
@keyframes ct-fade{ from{opacity:.6;} to{opacity:1;} }

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"]{
  background:var(--card) !important;
  border-right:3px solid var(--ink) !important;
  min-width:224px !important;
  max-width:224px !important;
  width:224px !important;
  transition:transform .26s cubic-bezier(.4, 0, .2, 1),
             min-width .26s cubic-bezier(.4, 0, .2, 1),
             max-width .26s cubic-bezier(.4, 0, .2, 1) !important;
}
/* collapse must release the layout width, otherwise the main column keeps a
   224 px empty gutter and the top bar looks misaligned against the page. */
[data-testid="stSidebar"][data-collapsed="true"]{
  min-width:0 !important;
  max-width:0 !important;
  width:0 !important;
  border-right:none !important;
}
[data-testid="stSidebarContent"]{ padding:0 !important; }
[data-testid="stSidebarUserContent"]{ padding: .9rem .9rem 1.2rem !important; }
[data-testid="stSidebarHeader"]{
  position:absolute !important; top:0 !important; left:0 !important; right:0 !important;
  height:0 !important; min-height:0 !important; padding:0 !important;
  margin:0 !important; background:transparent !important;
  overflow:visible !important; z-index:6 !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{ gap:.32rem; }
[data-testid="stSidebar"] hr{ border-color:var(--ink); border-top-width:2.5px; margin:.8rem 0; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{ color:var(--ink); }
/* Navigation labels live inside buttons: let them inherit the button colour so
   the active item (white on ink) stays readable instead of dark-on-dark. */
[data-testid="stSidebar"] .stButton [data-testid="stMarkdownContainer"] p{
  color:inherit !important;
  white-space:nowrap !important;
}

.brand{
  margin:-14.4px -24.8px 0; padding:12px 14px 11px 68px;
  background:var(--ink); color:#fff;
  border-bottom:3px solid var(--ink);
  display:flex; align-items:center; gap:8px;
  min-height:48px;
}
.brand-mark{ display:none; }
.brand-name{ font-size:12px; font-weight:800; letter-spacing:.1em; color:#fff; line-height:1.15; }
.brand-name span{ color:var(--red); }
.brand-sub{ font-size:8.5px; letter-spacing:.15em; color:#c4c4c4; margin-top:4px; text-transform:uppercase; }
.brand-accent{
  margin:0 -24.8px; height:18px; background:var(--red);
  border-bottom:2.5px solid var(--ink);
  display:flex; align-items:center; justify-content:flex-end; padding-right:12px;
}
.brand-accent span{
  font-size:8px; letter-spacing:.18em; color:#fff; font-weight:700; text-transform:uppercase;
}

.nav-label{
  font-size:9px; letter-spacing:.18em; text-transform:uppercase; color:var(--ink);
  padding:12px 5px 6px; font-weight:800; margin-bottom:9px;
  border-bottom:2.5px solid var(--ink);
}

[data-testid="stSidebar"] .stButton > button{
  width:100%; justify-content:flex-start !important; text-align:left !important;
  background:#fff !important; border:2.5px solid var(--ink) !important;
  color:var(--ink) !important; padding:7px 10px !important; border-radius:0 !important;
  font-family:var(--font) !important; font-size:10.5px !important; font-weight:700 !important;
  letter-spacing:.02em !important; text-transform:uppercase !important; white-space:nowrap !important;
  box-shadow:4px 4px 0 var(--ink) !important;
  transition:transform .08s ease, box-shadow .08s ease, background .12s ease !important;
  min-height:34px;
}
[data-testid="stSidebar"] .stButton > button:hover:not(:disabled){
  background:#ededed !important; color:var(--ink) !important;
  transform:translate(-1px,-1px) !important; box-shadow:5px 5px 0 var(--ink) !important;
}
[data-testid="stSidebar"] .stButton > button:active:not(:disabled){
  transform:translate(2px,2px) !important; box-shadow:1px 1px 0 var(--ink) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]{
  background:var(--red) !important;
  border-color:var(--ink) !important;
  color:#fff !important;
  box-shadow:inset 4px 0 0 var(--ink), 4px 4px 0 var(--ink) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover:not(:disabled),
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover:not(:disabled){
  background:var(--red) !important; color:#fff !important;
}
[data-testid="stSidebar"] .stButton > button:focus:not(:active){ border-color:var(--ink) !important; }
[data-testid="stSidebar"] .stButton > button:focus-visible{ outline:3px solid var(--red); outline-offset:2px; }

.side-divider{ height:3px; background:var(--ink); margin:12px 3px 0; }

/* widgets */
[data-testid="stWidgetLabel"] p{
  font-size:9.5px !important; letter-spacing:.11em !important; text-transform:uppercase !important;
  color:var(--muted) !important; font-weight:700 !important;
}
[data-baseweb="select"] > div{
  background:#ededed !important; border-color:#9a9a9a !important;
  color:var(--ink) !important; border-radius:0 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"]{ font-size:12.5px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] input{
  font-size:12.5px !important; text-overflow:ellipsis !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] [data-baseweb="popover"]{ font-size:13px !important; }
[data-testid="stNumberInput"] input{
  background:#ededed !important; color:var(--ink) !important;
  border-color:#9a9a9a !important; border-radius:0 !important;
  font-family:var(--mono) !important;
}
[data-testid="stNumberInput"] button{
  background:#e3e3e3 !important; border-color:#9a9a9a !important; color:var(--ink) !important;
  border-radius:0 !important;
}
/* Neo-Brutalist sidebar controls (sidebar only; main area widgets unchanged) */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{ color:var(--ink) !important; font-weight:800 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div{
  background:#fff !important; border:2.5px solid var(--ink) !important;
  box-shadow:3px 3px 0 var(--ink) !important; border-radius:0 !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInput"] input{
  background:#fff !important; border:2.5px solid var(--ink) !important;
  box-shadow:3px 3px 0 var(--ink) !important; border-radius:0 !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button{
  background:#fff !important; border-color:var(--ink) !important; color:var(--ink) !important;
}
/* React-Aria sliders (Streamlit >=1.6x): thumb is the absolutely positioned
   div carrying the translate(-50%, -50%) inline style. */
[data-testid="stSidebar"] [data-testid="stSlider"] div[style*="translate(-50%"]{
  background:var(--red) !important; border:2.5px solid var(--ink) !important; border-radius:0 !important;
  box-shadow:2px 2px 0 var(--ink) !important;
}
[data-testid="stSidebar"] .note{
  background:#fff !important; border:2.5px solid var(--ink) !important;
  box-shadow:4px 4px 0 var(--ink) !important; border-radius:0 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{
  background:var(--ink) !important; box-shadow:0 0 0 3px rgba(26,26,26,.14) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div{ background:#c3c3c3 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div{ background:var(--ink) !important; }

[data-testid="stAlert"]{
  background:#dedede !important; border:1px solid var(--border) !important;
  border-left:3px solid var(--amber) !important; border-radius:0 !important;
  color:#333 !important; font-size:11px !important; line-height:1.55 !important;
}
[data-testid="stAlert"] svg{ color:var(--amber) !important; }

/* ---------------------------------------------------------------- top bar */
.topbar{
  display:flex; align-items:stretch; justify-content:space-between; gap:0;
  min-height:30px; background:var(--bar);
  border:1px solid #8f8f8f; border-radius:0; overflow:hidden;
}
.topbar-left{ display:flex; align-items:center; min-width:0; flex:1 1 auto; }
.topbar-live{
  display:flex; align-items:center; gap:5px; background:var(--red); color:#fff;
  font-size:9px; font-weight:800; letter-spacing:.18em; text-transform:uppercase;
  padding:0 12px; height:100%; min-height:30px; white-space:nowrap;
}
.topbar-title{
  font-size:10.5px; font-weight:800; letter-spacing:.14em; color:var(--ink);
  text-transform:uppercase; padding:0 13px; white-space:nowrap;
}
.topbar-title span{ color:#454545; }
.topbar-sub{
  font-size:9px; letter-spacing:.12em; color:#3f3f3f; text-transform:uppercase;
  border-left:1px solid #9a9a9a; padding:0 13px; white-space:nowrap;
}
.topbar-right{
  display:flex; align-items:stretch; justify-content:flex-end; flex:0 0 auto;
  border-left:1px solid #9a9a9a;
}
.tb-item{
  display:flex; align-items:center;
  font-family:var(--mono); font-size:9px; letter-spacing:.05em; color:#2e2e2e;
  padding:0 10px; border-left:1px solid #a4a4a4; white-space:nowrap;
}
.tb-item:first-child{ border-left:none; }
.tb-status{ font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
.tb-status.good{ color:var(--ink); background:#cfcfcf; }
.tb-status.warn{ color:#7a4a05; background:#cfc6b3; }
.tb-status.bad{ color:#fff; background:var(--red); }
.tb-status .dot{
  width:5px; height:5px; background:currentColor; display:inline-block; margin-right:6px;
}

/* ---------------------------------------------------------------- headings */
.section-head{
  display:flex; align-items:flex-end; justify-content:space-between; gap:18px;
  padding:12px 2px 10px; border-bottom:1px solid var(--ink); margin:8px 0 8px;
}
.section-eyebrow{
  font-family:var(--mono) !important; font-size:9px !important; letter-spacing:.18em !important;
  color:var(--muted) !important; text-transform:uppercase; margin:0 0 6px !important; font-weight:600 !important;
  line-height:1.2 !important;
}
.page-title{
  font-size:clamp(28px, 2.6vw, 38px) !important; line-height:1.02 !important;
  font-weight:900 !important; letter-spacing:-.025em !important; color:var(--ink) !important;
  margin:0 0 6px !important; padding:0 !important; text-transform:uppercase;
}
.page-sub{
  font-size:11.5px !important; color:var(--muted) !important; max-width:820px;
  line-height:1.5 !important; margin:0 !important; padding:0 !important;
}
.section-meta{ text-align:right; flex:0 0 auto; padding-bottom:2px; }
.section-meta .meta-line{ font-family:var(--mono); font-size:9.5px; color:var(--muted); line-height:1.7; white-space:nowrap; }
.section-meta .meta-strong{ color:var(--ink); font-weight:600; }

.block-head{
  display:flex; align-items:flex-end; justify-content:space-between; gap:14px;
  margin:14px 1px 0; padding-bottom:7px; border-bottom:1px solid var(--border);
}
.block-title{ font-size:10px; letter-spacing:.14em; text-transform:uppercase; color:var(--ink); font-weight:800; }
.block-sub{ font-size:10px; color:var(--muted); margin-top:2px; line-height:1.4; }
.block-meta{ font-family:var(--mono); font-size:9px; color:var(--muted); white-space:nowrap; }

/* ---------------------------------------------------------------- KPI cards */
.kpi-grid{
  display:grid; grid-template-columns:repeat(var(--cols, 4), minmax(0, 1fr));
  gap:13px; margin:6px 0 2px;
}
.kpi-card{
  position:relative; overflow:hidden;
  background:var(--card);
  border:1px solid var(--ink); border-radius:0;
  padding:10px 12px 9px; min-height:102px;
  display:flex; flex-direction:column; justify-content:space-between;
  transition:background .14s ease, border-color .14s ease;
}
.kpi-card:hover{ background:#e9e9e9; }
.kpi-card.dark{
  background:var(--ink); border-color:var(--ink); color:#f2f2f2;
}
.kpi-card.dark:hover{ background:#111; }
.kpi-top{ display:flex; align-items:center; gap:7px; }
.kpi-icon{ color:var(--tone); display:grid; place-items:center; }
.kpi-card.dark .kpi-icon{ color:var(--red); }
.kpi-label{ font-size:9px; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.kpi-card.dark .kpi-label{ color:#b9b9b9; }
.kpi-status{ margin-left:auto; width:5px; height:5px; background:var(--tone); }
.kpi-card.dark .kpi-status{ background:var(--red); }
.kpi-value{ font-family:var(--mono); font-size:24px; font-weight:600; letter-spacing:-.04em; color:var(--ink); line-height:1.05; margin-top:5px; }
.kpi-card.dark .kpi-value{ color:#fff; }
.kpi-unit{ font-size:11px; color:var(--muted); margin-left:3px; font-weight:500; letter-spacing:0; }
.kpi-card.dark .kpi-unit{ color:#a9a9a9; }
.kpi-foot{ display:flex; align-items:center; gap:8px; margin-top:1px; }
.delta{ font-family:var(--mono); font-size:9.5px; letter-spacing:0; color:var(--muted); }
.delta.up, .delta.good{ color:var(--ink); }
.delta.down, .delta.bad{ color:var(--red); }
.delta.warn{ color:var(--amber); }
.kpi-card.dark .delta.up, .kpi-card.dark .delta.good{ color:#e8e8e8; }
.kpi-card.dark .delta.down, .kpi-card.dark .delta.bad{ color:var(--red); }
.kpi-note{ font-size:9px; color:var(--faint); }
.kpi-card.dark .kpi-note{ color:#8f8f8f; }
.kpi-spark{ margin-top:5px; opacity:.95; line-height:0; }
.spark-empty{ display:block; height:28px; }

/* ---------------------------------------------------------------- stat cards */
.stat-grid{ display:grid; grid-template-columns:repeat(auto-fit, minmax(var(--min,150px),1fr)); gap:10px; margin:2px 0 3px; }
.stat-card{
  background:var(--card);
  border:1px solid var(--border); border-radius:0; padding:10px 11px;
  min-height:76px; display:flex; flex-direction:column; justify-content:space-between;
  transition:border-color .12s ease, background .12s ease;
}
.stat-card:hover{ border-color:var(--ink); background:#e9e9e9; }
.stat-card.dark{ background:var(--ink); border-color:var(--ink); color:#eee; }
.stat-top{ display:flex; align-items:center; gap:6px; }
.stat-icon{ color:var(--tone); display:grid; place-items:center; }
.stat-label{ font-size:8.5px; letter-spacing:.11em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.stat-card.dark .stat-label{ color:#b0b0b0; }
.stat-value{ font-size:20px; font-weight:700; color:var(--ink); letter-spacing:-.02em; line-height:1.1; margin-top:4px; }
.stat-card.dark .stat-value{ color:#fff; }
.stat-value.mono{ font-family:var(--mono); font-weight:600; }
.stat-sub{ font-size:9px; color:var(--faint); margin-top:2px; }
.stat-card.dark .stat-sub{ color:#8f8f8f; }
.stat-card .mono{ font-family:var(--mono); }

/* ---------------------------------------------------------------- panels */
.panel-grid{ display:grid; grid-template-columns:repeat(auto-fit, minmax(var(--min,300px),1fr)); gap:12px; margin:3px 0; align-items:stretch; }
.panel{
  position:relative; height:100%;
  background:var(--card);
  border:1px solid var(--ink); border-radius:0;
  padding:13px 14px; display:flex; flex-direction:column;
  transition:background .14s ease;
}
.panel:hover{ background:#e9e9e9; }
.panel.dark{ background:var(--ink); border-color:var(--ink); color:#eaeaea; }
.panel.dark:hover{ background:#111; }
.panel.flat{ border:none !important; background:transparent !important; padding:0 !important; }
.panel.flat:hover{ background:transparent !important; }
.panel-head{ display:flex; align-items:flex-start; justify-content:space-between; gap:12px; margin-bottom:10px; }
.panel-title-wrap{ display:flex; align-items:flex-start; gap:7px; min-width:0; }
.panel-icon{ color:var(--tone); margin-top:1px; display:grid; place-items:center; }
.panel.dark .panel-icon{ color:var(--red); }
.panel-title{ font-size:9.5px; letter-spacing:.14em; text-transform:uppercase; color:var(--ink); font-weight:800; }
.panel.dark .panel-title{ color:#fff; }
.panel-sub{ font-size:8.5px; color:var(--muted); margin-top:2px; line-height:1.35; }
.panel-right{ flex:0 0 auto; }
.panel-body{ flex:1 1 auto; display:flex; flex-direction:column; justify-content:center; }
.panel.dark .panel-body{ color:#dedede; }

/* ---------------------------------------------------------------- chips / rows */
.chip{
  display:inline-flex; align-items:center; gap:5px;
  font-size:9px; letter-spacing:.04em; color:var(--ink); text-transform:uppercase;
  border:1px solid var(--chip);
  background:transparent;
  padding:3px 6px; border-radius:0; margin:0 4px 4px 0; white-space:nowrap;
  font-weight:600;
}
.chip svg{ color:var(--chip); }

.kv-list{ display:flex; flex-direction:column; gap:6px; }
.kv-row{ display:flex; align-items:baseline; justify-content:space-between; gap:14px; padding-bottom:6px; border-bottom:1px solid var(--border-soft); }
.kv-row:last-child{ border-bottom:none; padding-bottom:0; }
.kv-key{ font-size:9px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); white-space:nowrap; }
.kv-val{ font-size:10.5px; color:var(--ink); text-align:right; line-height:1.4; font-weight:500; }
.kv-val.mono{ font-family:var(--mono); font-size:10px; }

.note{
  display:flex; gap:8px; align-items:flex-start;
  font-size:10px; line-height:1.55; color:#3a3a3a;
  background:#dedede;
  border:1px solid var(--border);
  border-left:3px solid var(--tone); border-radius:0; padding:8px 10px; margin:3px 0;
}
.note svg{ color:var(--tone); flex:0 0 auto; margin-top:1px; }
.note strong{ color:var(--ink); font-weight:700; }

.bar-row{ margin:6px 0; }
.bar-label{ display:flex; justify-content:space-between; font-size:9.5px; color:var(--muted); margin-bottom:3px; }
.bar-label .mono{ font-family:var(--mono); color:var(--ink); }
.bar-track{ height:6px; border-radius:0; background:#c7c7c7; overflow:hidden; }
.bar-fill{ height:100%; border-radius:0; background:var(--tone); }

/* health ring */
.health-wrap{ display:flex; align-items:center; gap:14px; }
.health-ring{
  position:relative; width:84px; height:84px; border-radius:50%; flex:0 0 auto;
  background:conic-gradient(var(--tone) calc(var(--pct) * 1%), #c7c7c7 0);
  display:grid; place-items:center;
}
.health-ring::after{ content:""; position:absolute; inset:8px; border-radius:50%; background:var(--card); }
.health-val{ position:relative; z-index:1; font-family:var(--mono); font-size:17px; font-weight:600; color:var(--ink); }
.health-val small{ font-size:9px; color:var(--muted); margin-left:1px; }
.health-copy{ font-size:9.5px; color:var(--muted); line-height:1.55; }
.health-copy b{ color:var(--ink); font-weight:700; }

/* chart shell */
.chart-head{
  display:flex; align-items:flex-end; justify-content:space-between; gap:14px;
  padding:8px 2px 7px; margin-top:2px;
  border-bottom:1px solid var(--border);
}
.chart-meta{ font-family:var(--mono); font-size:9px; color:var(--muted); white-space:nowrap; padding-bottom:1px; }
[data-testid="stPlotlyChart"]{
  background:var(--card) !important;
  border:1px solid var(--ink) !important; border-radius:0 !important;
  padding:3px 5px 2px !important; overflow:hidden;
}
[data-testid="stPlotlyChart"]:hover{ border-color:#000 !important; }

/* dataframes */
[data-testid="stDataFrame"]{
  border:1px solid var(--ink) !important; border-radius:0 !important; overflow:hidden !important;
  background:var(--card) !important;
}
[data-testid="stDataFrame"] > div{ background:transparent !important; }

/* streamlit text primitives */
h2, h3{ letter-spacing:-.01em; color:var(--ink); }
p, li, .stMarkdown{ color:var(--ink-2); }
[data-testid="stCaptionContainer"]{ color:var(--muted) !important; font-size:10.5px !important; line-height:1.55 !important; }
[data-testid="stCaptionContainer"] code{ font-size:10px !important; }
code{ font-family:var(--mono); background:#cfcfcf; color:var(--ink); border-radius:0; padding:1px 4px; }
a{ color:var(--ink); text-decoration:underline; }

/* native metric fallback */
[data-testid="stMetric"]{
  background:var(--card); border:1px solid var(--border); border-radius:0; padding:10px 12px;
}
[data-testid="stMetricLabel"] p{ font-size:9px !important; letter-spacing:.1em; text-transform:uppercase; color:var(--muted) !important; }
[data-testid="stMetricValue"]{ font-family:var(--mono) !important; color:var(--ink) !important; }

/* scrollbars */
::-webkit-scrollbar{ width:9px; height:9px; }
::-webkit-scrollbar-track{ background:transparent; }
::-webkit-scrollbar-thumb{ background:#a8a8a8; border-radius:0; border:2px solid var(--page); }
::-webkit-scrollbar-thumb:hover{ background:#8a8a8a; }

/* the status strip stops fitting next to the brand well before tablet width —
   hide the secondary environment label instead of letting it run under the
   status badges. */
@media (max-width: 1160px){
  .topbar-sub{ display:none; }
}
/* four KPI columns get too tight to keep the labels on one line once the
   sidebar takes its 224 px rail on 1024–960 px laptops. */
@media (max-width: 1040px){
  .kpi-grid{ grid-template-columns:repeat(2, minmax(0,1fr)); }
}
@media (max-width: 780px){
  .block-container{ padding:.6rem .8rem 1.8rem !important; }
  /* the hamburger floats over the top-left at every small width, so keep the
     rail reserved whether the drawer is open or closed. */
  .block-container,
  body:has([data-testid="stExpandSidebarButton"]) .block-container{
    padding-left: calc(.8rem + 38px) !important;
  }
  .section-head{ flex-direction:column; align-items:flex-start; gap:6px; }
  .section-meta{ text-align:left; }
  .topbar{ flex-direction:column; align-items:stretch; }
  .topbar-left{ flex-wrap:wrap; }
  .topbar-right{
    justify-content:flex-start; flex-wrap:wrap;
    border-left:none; border-top:1px solid #9a9a9a;
  }
  .tb-item{ padding:5px 8px; min-height:27px; }
  .tb-item:first-child{ border-left:none; }
}
@media (max-width: 560px){
  .kpi-grid{ grid-template-columns:1fr; }
  .page-title{ font-size:26px !important; }
  .topbar-live{ padding:0 9px; }
  .topbar-title{ padding:0 9px; }
}
"""


def inject_css() -> None:
    import streamlit as st

    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
