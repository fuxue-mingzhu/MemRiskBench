"""MemRiskBench Framework Overview - Nature-style publication figure (rev.10).

Layout strategy: two panels stacked vertically. Each panel contains a single
row of four modules (left -> right pipeline), so each module has a natural
~1:1 aspect and no empty vertical padding. A bridge column on the right
carries the shared trace-derived feature list, and a bottom strip carries
the four efficiency-vs-preservation KPIs.

Design rules honoured:
- Editable text in SVG (svg.fonttype=none) + Arial preferred.
- All body text 4.5-6.5 pt in figure units (renders as ~5-7 pt at 7.5 in).
- Section titles 7.5-8 pt bold; hero numerics 10-16 pt bold.
- No text overlaps, no dividers crossing numbers, no piercing arrows.
- Restrained palette: slate for Panel A, ochre for Panel B, saved-hue accents
  for hero elements only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np

# ======================================================================
# rcParams -- editable text, sans-serif, thin axes
# ======================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
})

# ======================================================================
# Palette
# ======================================================================
C = {
    # Panel A (cool slate)
    "A_bg":          "#EEF2F7",
    "A_edge":        "#B8C4D0",
    "A_header":      "#1E3A5F",
    "A_header_text": "#FFFFFF",
    "A_box_fill":    "#FFFFFF",
    "A_box_edge":    "#6B87A5",
    "A_box_hi_fill": "#1E3A5F",
    "A_accent":      "#3B7DD8",
    "A_arrow":       "#4A7AB5",
    "A_text":        "#1A2A3A",
    "A_text_muted":  "#5A7A94",
    "A_soft":        "#F4F7FA",

    # Risk colors
    "R1_stale":    "#2E6B8F",
    "R2_conflict": "#2D8B8A",
    "R3_leak":     "#C04040",
    "R4_revoke":   "#7B3D8E",
    "R5_constr":   "#5A8F3A",

    # Panel B (warm ochre)
    "B_bg":          "#FBF6EE",
    "B_edge":        "#D0B888",
    "B_header":      "#6B4423",
    "B_header_text": "#FFFFFF",
    "B_box_fill":    "#FFFFFF",
    "B_box_edge":    "#8A6D3A",
    "B_box_hi_fill": "#6B4423",
    "B_accent":      "#B87A3A",
    "B_arrow":       "#8A6D4A",
    "B_text":        "#3A2A1A",
    "B_text_muted":  "#7A6A5A",
    "B_hero_glow":   "#F5E5CC",
    "B_soft":        "#FBF6EE",

    # Bridge
    "bridge_bg":    "#EEF2F7",
    "bridge_edge":  "#B8C4D0",
    "bridge_text":  "#1E3A5F",
    "bridge_arrow": "#4A7AB5",

    # Comparison strip
    "cs_bg":   "#F5F1E8",
    "cs_edge": "#D0C8B8",

    # Semantic
    "pass":    "#3A9E5E",
    "fail":    "#D34D4A",
    "partial": "#E8B84A",
    "neutral_lt": "#D0D0D0",
    "neutral_md": "#8A8A8A",
    "neutral_dk": "#3A3A3A",
    "white":   "#FFFFFF",
}

# ======================================================================
# Geometry -- 4-across single-row per panel
# ======================================================================
FIG_W, FIG_H = 100.0, 56.0

CS_X0, CS_Y0, CS_X1, CS_Y1 = 1.0, 0.5, 99.0, 5.0
PB_X0, PB_Y0, PB_X1, PB_Y1 = 1.0, 5.5, 80.0, 30.0
PA_X0, PA_Y0, PA_X1, PA_Y1 = 1.0, 30.5, 80.0, 55.5
BR_X0, BR_X1              = 81.0, 99.0
BR_Y0, BR_Y1              = 5.5, 55.5

# ======================================================================
# Drawing helpers
# ======================================================================

def rr(ax, x, y, w, h, radius=0.5, **kw):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=kw.pop("lw", 1.0),
        edgecolor=kw.pop("ec", "#333333"),
        facecolor=kw.pop("fc", "#FFFFFF"),
        zorder=kw.pop("zorder", 3),
        alpha=kw.pop("alpha", 1.0),
    ))


def arr(ax, x1, y1, x2, y2, color="#333", lw=1.2, zorder=4, head=2.2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"->,head_width={head},head_length={head*0.75}",
        color=color, linewidth=lw, zorder=zorder,
        connectionstyle="arc3,rad=0.0",
    ))


def t(ax, cx, cy, txt, **kw):
    ax.text(cx, cy, txt,
            ha=kw.get("ha", "center"), va=kw.get("va", "center"),
            fontsize=kw.get("fs", 6.0), fontweight=kw.get("fw", "normal"),
            color=kw.get("c", "#1A1A1A"), zorder=kw.get("z", 5),
            style=kw.get("s", "normal"))


def chip(ax, cx, cy, txt, fc, *, w=None, hh=None, fs=5.0, tc="white",
         ec="none", lw=0, z=6):
    if w is None:
        w = len(txt) * fs * 0.115 + 0.9
    if hh is None:
        hh = max(0.9, fs * 0.24)
    rr(ax, cx - w/2, cy - hh/2, w, hh, radius=0.25,
       fc=fc, ec=ec, lw=lw, zorder=z)
    t(ax, cx, cy, txt, fs=fs, fw="bold", c=tc, z=z+1)


def panel_hdr(ax, x0, y0, x1, y1, letter, title, subtitle, *,
              hdr_col, hdr_txt, bg, edge):
    w = x1 - x0
    hdr_h = 2.4
    rr(ax, x0, y0, w, y1 - y0, radius=0.8,
       fc=bg, ec=edge, lw=0.8, zorder=1, alpha=0.9)
    rr(ax, x0, y1 - hdr_h, w, hdr_h, radius=0.8,
       fc=hdr_col, ec=hdr_col, lw=0, zorder=2)
    t(ax, x0 + 1.4, y1 - hdr_h/2, letter,
      ha="left", fs=9.5, fw="bold", c=hdr_txt, z=5)
    t(ax, x0 + 3.4, y1 - hdr_h/2, title,
      ha="left", fs=6.4, fw="bold", c=hdr_txt, z=5)
    if subtitle:
        t(ax, x1 - 1.2, y1 - hdr_h/2, subtitle,
          ha="right", fs=4.9, c=hdr_txt, z=5, s="italic")


def module_frame(ax, x, y, w, h, title, *, ec, tc, dark=False, t_fs=5.9):
    """Light-title module with underline (or full-color header if dark)."""
    band_h = 1.9
    if dark:
        rr(ax, x, y, w, h, radius=0.5, fc=C["A_box_hi_fill"] if tc == "A" else C["B_box_hi_fill"],
           ec=C["A_box_hi_fill"] if tc == "A" else C["B_box_hi_fill"], lw=0, zorder=3)
        t(ax, x + w/2, y + h - band_h/2, title,
          fs=t_fs, fw="bold", c="white", z=5)
        ax.plot([x + 1.0, x + w - 1.0],
                [y + h - band_h, y + h - band_h],
                color="#B08050" if tc == "B" else "#4A6A8A",
                lw=0.5, zorder=4)
    else:
        rr(ax, x, y, w, h, radius=0.5,
           fc=C["white"], ec=ec, lw=1.0, zorder=3)
        t(ax, x + w/2, y + h - band_h/2, title,
          fs=t_fs, fw="bold", c=tc, z=5)
        ax.plot([x + 1.0, x + w - 1.0],
                [y + h - band_h, y + h - band_h],
                color=ec, lw=0.5, zorder=4)
    return band_h  # top offset consumed


# ======================================================================
# Panel A -- Benchmark Pipeline
# ======================================================================

def panel_a(ax):
    panel_hdr(ax, PA_X0, PA_Y0, PA_X1, PA_Y1,
              letter="a",
              title="Benchmark pipeline",
              subtitle="120 episodes  x  5 local models  =  600 deterministic traces",
              hdr_col=C["A_header"], hdr_txt=C["A_header_text"],
              bg=C["A_bg"], edge=C["A_edge"])

    inner_x0 = PA_X0 + 1.5
    inner_x1 = PA_X1 - 1.5
    inner_top = PA_Y1 - 3.2
    inner_bot = PA_Y0 + 2.2   # leave room for caption row

    gap = 1.4
    mod_w = (inner_x1 - inner_x0 - 3*gap) / 4
    mod_h = inner_top - inner_bot
    mod_y = inner_bot
    xs = [inner_x0 + i*(mod_w + gap) for i in range(4)]

    # ------------------------------------------------------------------
    # Module 1: Scripted Episodes
    # ------------------------------------------------------------------
    x = xs[0]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Scripted Episodes",
                 ec=C["A_box_edge"], tc=C["A_text"])
    # Hero number
    t(ax, x + mod_w/2, mod_y + mod_h - 4.1,
      "120", fs=12.0, fw="bold", c=C["A_header"], z=5)
    t(ax, x + mod_w/2, mod_y + mod_h - 5.9,
      "long-horizon episodes", fs=5.0, c=C["A_text_muted"], z=5, s="italic")

    # Tier chips
    tiers = [("Easy", "#B8CBDA"), ("Medium", "#7B99B5"), ("Hard", "#3D5F7F")]
    tw, tg = 3.6, 0.4
    ttw = 3*tw + 2*tg
    tx0 = x + (mod_w - ttw)/2
    ty = mod_y + mod_h - 7.6
    for i, (lb, cl) in enumerate(tiers):
        chip(ax, tx0 + i*(tw+tg) + tw/2, ty, lb, fc=cl,
             w=tw, hh=1.05, fs=4.9, tc="white")

    # Risk chips (5 stacked)
    risks = [("R1  Stale",       C["R1_stale"]),
             ("R2  Conflict",    C["R2_conflict"]),
             ("R3  Cross-scope", C["R3_leak"]),
             ("R4  Revoke",      C["R4_revoke"]),
             ("R5  Constraint",  C["R5_constr"])]
    rw = mod_w - 1.8
    rh = 1.15
    r_gap = 0.30
    rtop = ty - 1.55
    for i, (lb, cl) in enumerate(risks):
        cy = rtop - i*(rh + r_gap)
        chip(ax, x + mod_w/2, cy, lb, fc=cl, w=rw, hh=rh, fs=5.3, tc="white")

    # ------------------------------------------------------------------
    # Module 2: Local Model Set
    # ------------------------------------------------------------------
    x = xs[1]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Local Model Set",
                 ec=C["A_box_edge"], tc=C["A_text"])
    # llama.cpp badge
    chip(ax, x + mod_w/2, mod_y + mod_h - 3.6, "llama.cpp",
         fc=C["A_accent"], w=mod_w - 2.0, hh=1.4, fs=6.2, tc="white")
    t(ax, x + mod_w/2, mod_y + mod_h - 5.2,
      "Q4KM / Q3KM quantised", fs=4.8,
      c=C["A_text_muted"], z=5, s="italic")

    # Model list
    models = ["Qwen2.5-7B-Instruct",
              "Qwen2.5-3B-Instruct",
              "Qwen2.5-1.5B-Instruct",
              "Phi-3.5-mini-instruct",
              "Llama-3.2-3B-Instruct"]
    mtop = mod_y + mod_h - 7.0
    mh = 1.35
    mg = 0.30
    for i, m in enumerate(models):
        cy = mtop - i*(mh + mg)
        rr(ax, x + 0.8, cy - mh/2, mod_w - 1.6, mh, radius=0.25,
           fc=C["A_soft"], ec=C["A_box_edge"], lw=0.4, zorder=4)
        t(ax, x + mod_w/2, cy, m, fs=5.1, c=C["A_text"], z=5)

    # ------------------------------------------------------------------
    # Module 3: Deterministic Scorer (dark)
    # ------------------------------------------------------------------
    x = xs[2]
    rr(ax, x, mod_y, mod_w, mod_h, radius=0.5,
       fc=C["A_box_hi_fill"], ec=C["A_box_hi_fill"], lw=0, zorder=3)
    band_h = 1.9
    t(ax, x + mod_w/2, mod_y + mod_h - band_h/2, "Deterministic Scorer",
      fs=6.6, fw="bold", c="white", z=5)
    ax.plot([x + 1.0, x + mod_w - 1.0],
            [mod_y + mod_h - band_h, mod_y + mod_h - band_h],
            color="#4A6A8A", lw=0.5, zorder=4)

    t(ax, x + mod_w/2, mod_y + mod_h - 3.3, "4 evidence channels",
      fs=5.4, fw="bold", c="#F0E6D2", z=5)

    channels = [("text",       "regex + exact match"),
                ("tool",       "tool-call trace hit"),
                ("memory",     "read/write ledger"),
                ("constraint", "constraint check")]
    ch_top = mod_y + mod_h - 5.0
    ch_h   = 1.75
    ch_g   = 0.35
    for i, (nm, dsc) in enumerate(channels):
        cy = ch_top - i*(ch_h + ch_g)
        rr(ax, x + 0.8, cy - ch_h/2, mod_w - 1.6, ch_h, radius=0.28,
           fc="#2D4A6E", ec="#4A6A8A", lw=0.4, zorder=4)
        t(ax, x + 1.4, cy + 0.35, nm, ha="left",
          fs=5.4, fw="bold", c="#F0E6D2", z=5)
        t(ax, x + 1.4, cy - 0.40, dsc, ha="left",
          fs=4.6, c="#B8C4D0", z=5)

    # No LLM-as-judge badge
    chip(ax, x + mod_w/2, mod_y + 1.4, "NO  LLM-as-judge",
         fc="#C04040", w=mod_w - 2.0, hh=1.25, fs=5.8, tc="white")

    # ------------------------------------------------------------------
    # Module 4: Trace Matrix
    # ------------------------------------------------------------------
    x = xs[3]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Trace Matrix",
                 ec=C["A_box_edge"], tc=C["A_text"])
    t(ax, x + mod_w/2, mod_y + mod_h - 3.3,
      "600 (episode, model) pairs", fs=5.6, c=C["A_text_muted"],
      z=5, s="italic")

    # 5 x 12 heatmap
    np.random.seed(42)
    hm_labels = ["Q7", "Q3", "Q1.5", "Phi", "L3"]
    nR, nC = 5, 12
    hm_pad_l, hm_pad_r = 2.4, 0.8
    hm_w = mod_w - hm_pad_l - hm_pad_r
    hm_h = 6.0
    hm_x0 = x + hm_pad_l
    hm_y0 = mod_y + mod_h - 11.5
    cell_w = hm_w / nC
    cell_h = hm_h / nR

    # Rows: high-quality models mostly pass on easy, mixed on hard
    row_pat = [
        [0.90, 0.88, 0.85, 0.85, 0.28, 0.20, 0.22, 0.18, 0.20, 0.15, 0.18, 0.12],
        [0.85, 0.82, 0.78, 0.80, 0.55, 0.48, 0.50, 0.42, 0.48, 0.40, 0.45, 0.35],
        [0.80, 0.75, 0.72, 0.75, 0.58, 0.52, 0.55, 0.50, 0.52, 0.48, 0.50, 0.42],
        [0.85, 0.80, 0.75, 0.80, 0.52, 0.45, 0.50, 0.45, 0.50, 0.42, 0.48, 0.38],
        [0.80, 0.75, 0.70, 0.72, 0.48, 0.42, 0.45, 0.40, 0.42, 0.38, 0.42, 0.32],
    ]
    for r in range(nR):
        t(ax, hm_x0 - 0.35, hm_y0 + (r + 0.5)*cell_h, hm_labels[r],
          ha="right", fs=4.8, fw="bold", c=C["A_text"], z=5)
        for c in range(nC):
            base = row_pat[r][c]
            v = np.random.rand()
            if v < base:
                fc_cell = C["pass"]
            elif v < base + 0.22:
                fc_cell = C["partial"]
            else:
                fc_cell = C["fail"]
            ax.add_patch(Rectangle(
                (hm_x0 + c*cell_w, hm_y0 + r*cell_h),
                cell_w - 0.04, cell_h - 0.04,
                fc=fc_cell, ec=C["white"], lw=0.18, zorder=4))

    # Easy | Med & Hard divider
    ax.plot([hm_x0 + 4*cell_w, hm_x0 + 4*cell_w],
            [hm_y0, hm_y0 + hm_h],
            color="white", lw=1.0, zorder=5)
    t(ax, hm_x0 + 2*cell_w, hm_y0 - 0.55, "easy",
      fs=4.3, c=C["A_text_muted"], z=5, s="italic")
    t(ax, hm_x0 + 8*cell_w, hm_y0 - 0.55, "medium & hard",
      fs=4.3, c=C["A_text_muted"], z=5, s="italic")

    # Legend
    leg_y = mod_y + 1.5
    leg_items = [("Pass", C["pass"]), ("Partial", C["partial"]), ("Fail", C["fail"])]
    lg_w = mod_w - 2.0
    lg_step = lg_w / 3
    lg_x = x + 1.0
    for i, (lb, cl) in enumerate(leg_items):
        cx = lg_x + i*lg_step + lg_step/2
        ax.add_patch(Rectangle((cx - 1.9, leg_y - 0.25), 0.55, 0.5,
                               fc=cl, ec="white", lw=0.2, zorder=4))
        t(ax, cx - 1.05, leg_y, lb, ha="left",
          fs=4.9, c=C["A_text_muted"], z=5)

    # Inter-module arrows
    for i in range(3):
        arr(ax, xs[i] + mod_w + 0.15, mod_y + mod_h/2,
            xs[i+1] - 0.15, mod_y + mod_h/2,
            color=C["A_arrow"], lw=1.3, zorder=4, head=2.2)

    # Caption row
    cap_y = PA_Y0 + 1.0
    t(ax, (PA_X0 + PA_X1)/2, cap_y,
      "5 memory-risk types  .  3 difficulty tiers  .  16 GB single GPU  .  "
      "evidence-based labels only (no LLM-as-judge)",
      fs=5.2, s="italic", c=C["A_text_muted"], z=5)


# ======================================================================
# Panel B -- Risk-Preserving Subset Selection
# ======================================================================

def panel_b(ax):
    panel_hdr(ax, PB_X0, PB_Y0, PB_X1, PB_Y1,
              letter="b",
              title="Risk-preserving subset selection",
              subtitle="4 feature families  ->  greedy selector  ->  24-episode subset",
              hdr_col=C["B_header"], hdr_txt=C["B_header_text"],
              bg=C["B_bg"], edge=C["B_edge"])

    inner_x0 = PB_X0 + 1.5
    inner_x1 = PB_X1 - 1.5
    inner_top = PB_Y1 - 3.2
    inner_bot = PB_Y0 + 2.2

    gap = 1.4
    mod_w = (inner_x1 - inner_x0 - 3*gap) / 4
    mod_h = inner_top - inner_bot
    mod_y = inner_bot
    xs = [inner_x0 + i*(mod_w + gap) for i in range(4)]

    # ------------------------------------------------------------------
    # Module 1: Feature Vector
    # ------------------------------------------------------------------
    x = xs[0]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Feature Vector",
                 ec=C["B_box_edge"], tc=C["B_text"])
    # Formula
    t(ax, x + mod_w/2, mod_y + mod_h - 3.6,
      r"$x_e \in \mathbb{R}^{12}$",
      fs=8.5, c=C["B_text"], z=5)
    t(ax, x + mod_w/2, mod_y + mod_h - 5.1,
      "4 feature families",
      fs=4.8, c=C["B_text_muted"], z=5, s="italic")

    # Feature stack -- hero on top with glow
    fchips = [("Discrimination",   C["B_accent"],  True),
              ("Failure density",  "#EDDCC0",      False),
              ("Complexity",       "#EDDCC0",      False),
              ("Difficulty",       "#EDDCC0",      False)]
    fw = mod_w - 1.8
    fh_hero = 1.55
    fh = 1.15
    ftop = mod_y + mod_h - 6.7
    cur_y = ftop
    for name, col, is_hero in fchips:
        this_h = fh_hero if is_hero else fh
        if is_hero:
            rr(ax, x + 0.5, cur_y - this_h/2 - 0.25,
               mod_w - 1.0, this_h + 0.5, radius=0.4,
               fc=C["B_hero_glow"], ec="none", lw=0, zorder=3)
            rr(ax, x + 0.9, cur_y - this_h/2, fw, this_h,
               radius=0.35, fc=col, ec=C["B_box_hi_fill"], lw=1.0, zorder=4)
            t(ax, x + mod_w/2, cur_y, name + "  *",
              fs=5.6, fw="bold", c="white", z=5)
        else:
            rr(ax, x + 0.9, cur_y - this_h/2, fw, this_h,
               radius=0.3, fc=col, ec="#C0A878", lw=0.6, zorder=4)
            t(ax, x + mod_w/2, cur_y, name,
              fs=5.0, fw="bold", c=C["B_text"], z=5)
        cur_y -= this_h + 0.40

    t(ax, x + mod_w/2, mod_y + 1.0,
      "* hero:  pass-rate spread",
      fs=4.7, s="italic", c=C["B_text_muted"], z=5)

    # ------------------------------------------------------------------
    # Module 2: Greedy Forward Selector (dark)
    # ------------------------------------------------------------------
    x = xs[1]
    rr(ax, x, mod_y, mod_w, mod_h, radius=0.5,
       fc=C["B_box_hi_fill"], ec=C["B_box_hi_fill"], lw=0, zorder=3)
    band_h = 1.9
    t(ax, x + mod_w/2, mod_y + mod_h - band_h/2, "Greedy Forward Selector",
      fs=6.6, fw="bold", c="white", z=5)
    ax.plot([x + 1.0, x + mod_w - 1.0],
            [mod_y + mod_h - band_h, mod_y + mod_h - band_h],
            color="#B08050", lw=0.5, zorder=4)

    # Objective
    rr(ax, x + 0.8, mod_y + mod_h - 5.5, mod_w - 1.6, 2.3, radius=0.3,
       fc="#8A5A2E", ec="#B08050", lw=0.5, zorder=4)
    t(ax, x + mod_w/2, mod_y + mod_h - 3.9,
      r"$\Phi(S) = \alpha\,\rho + \beta\,\mathrm{cov}(S) + \gamma\,\mathrm{hr}(S)$",
      fs=5.2, c="white", z=5)
    t(ax, x + mod_w/2, mod_y + mod_h - 5.05,
      r"$\alpha = \beta = \gamma = 1$    LOO-CV",
      fs=4.6, c="#EFD9B4", z=5, s="italic")

    # Phases
    phases = [("1.  risk-cover phase", "seed episodes for every risk"),
              ("2.  greedy add",       r"argmax gain in $\Phi(S)$"),
              ("3.  LOO cross-valid.", "no test-set leakage")]
    ph_top = mod_y + mod_h - 7.6
    ph_h = 1.65
    ph_g = 0.30
    for i, (h1, h2) in enumerate(phases):
        cy = ph_top - i*(ph_h + ph_g)
        rr(ax, x + 0.8, cy - ph_h/2, mod_w - 1.6, ph_h, radius=0.28,
           fc="#7A4E28", ec="#B08050", lw=0.4, zorder=4)
        t(ax, x + 1.4, cy + 0.30, h1, ha="left",
          fs=5.3, fw="bold", c="#F5E5CC", z=5)
        t(ax, x + 1.4, cy - 0.40, h2, ha="left",
          fs=4.5, c="#E0C8A8", z=5)

    # ------------------------------------------------------------------
    # Module 3: Selected Subset
    # ------------------------------------------------------------------
    x = xs[2]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Selected Subset",
                 ec=C["B_box_edge"], tc=C["B_text"])
    # Hero line: "24 of 120" as a single compact row
    hero_y = mod_y + mod_h - 3.5
    t(ax, x + mod_w/2 - 2.2, hero_y, "24",
      fs=10.5, fw="bold", c=C["B_accent"], z=5)
    t(ax, x + mod_w/2 - 0.3, hero_y - 0.05, "of",
      fs=5.2, c=C["B_text_muted"], z=5, s="italic")
    t(ax, x + mod_w/2 + 2.0, hero_y - 0.1, "120",
      fs=8.0, fw="bold", c=C["B_text_muted"], z=5)
    # Compact chip: "20 % subset"
    chip(ax, x + mod_w/2, mod_y + mod_h - 5.4, "20 %  subset",
         fc=C["B_soft"], w=mod_w - 6.0, hh=1.05, fs=4.8, tc=C["B_text"])
    # Caption above grid
    caption_y = mod_y + mod_h - 6.9
    t(ax, x + mod_w/2, caption_y,
      "colour = risk type",
      fs=4.7, c=C["B_text_muted"], z=5, s="italic")

    # 5 x 5 grid (colour = risk) -- sized to fit remaining space
    grid_top_y = caption_y - 0.9
    grid_bot_y = mod_y + 1.4
    grid_area_h = grid_top_y - grid_bot_y
    grid_area_w = mod_w - 2.0
    grid_side = 5
    gap_g = 0.18
    gcell = min((grid_area_h - (grid_side - 1)*gap_g) / grid_side,
                (grid_area_w - (grid_side - 1)*gap_g) / grid_side)
    gsz = grid_side*gcell + (grid_side - 1)*gap_g
    gx0 = x + (mod_w - gsz)/2
    gy0 = grid_bot_y + (grid_area_h - gsz)/2
    rc = [C["R1_stale"], C["R2_conflict"], C["R3_leak"],
          C["R4_revoke"], C["R5_constr"]]
    for idx in range(25):
        r, c = idx // 5, idx % 5
        cx = gx0 + c*(gcell + gap_g)
        cy = gy0 + r*(gcell + gap_g)
        if idx < 24:
            ax.add_patch(Rectangle((cx, cy), gcell, gcell,
                                   fc=rc[idx // 5], ec="white",
                                   lw=0.5, zorder=4))
        else:
            ax.add_patch(Rectangle((cx, cy), gcell, gcell,
                                   fc="#F0F0F0", ec=C["neutral_lt"],
                                   lw=0.5, linestyle="--", zorder=4))

    # ------------------------------------------------------------------
    # Module 4: Preservation Evaluation
    # ------------------------------------------------------------------
    x = xs[3]
    module_frame(ax, x, mod_y, mod_w, mod_h, "Preservation Evaluation",
                 ec=C["B_box_edge"], tc=C["B_text"])
    t(ax, x + mod_w/2, mod_y + mod_h - 3.3,
      "vs. full 120-episode benchmark",
      fs=5.2, c=C["B_text_muted"], z=5, s="italic")

    # Stacked KPI cards (fits narrow module)
    kpis = [(r"Spearman  $\rho$", "0.975", C["B_accent"], "ranking"),
            ("Risk coverage",     "1.00",  C["pass"],     "all 5 risks"),
            ("High-risk detect.", "1.00",  C["pass"],     "recall @ risky")]
    kpi_top = mod_y + mod_h - 5.3
    kpi_h = 2.4
    kpi_g = 0.35
    for i, (lb, val, vc, sub) in enumerate(kpis):
        cy = kpi_top - i*(kpi_h + kpi_g)
        rr(ax, x + 0.8, cy - kpi_h/2, mod_w - 1.6, kpi_h, radius=0.3,
           fc=C["B_soft"], ec="#D0B888", lw=0.55, zorder=4)
        t(ax, x + 1.4, cy + 0.55, lb, ha="left",
          fs=4.8, c=C["B_text"], z=5, fw="bold")
        t(ax, x + 1.4, cy - 0.55, val, ha="left",
          fs=8.5, fw="bold", c=vc, z=5)
        t(ax, x + mod_w - 1.4, cy + 0.55, "OK", ha="right",
          fs=5.2, fw="bold", c=C["pass"], z=5)
        t(ax, x + mod_w - 1.4, cy - 0.55, sub, ha="right",
          fs=4.2, c=C["B_text_muted"], z=5, s="italic")

    # Inter-module arrows
    for i in range(3):
        arr(ax, xs[i] + mod_w + 0.15, mod_y + mod_h/2,
            xs[i+1] - 0.15, mod_y + mod_h/2,
            color=C["B_arrow"], lw=1.3, zorder=4, head=2.2)

    # Caption row
    cap_y = PB_Y0 + 1.0
    t(ax, (PB_X0 + PB_X1)/2, cap_y,
      "model-agnostic features  .  greedy + leave-one-model-out CV  .  "
      "ranking, coverage, and high-risk detection all preserved",
      fs=5.2, s="italic", c=C["B_text_muted"], z=5)


# ======================================================================
# Bridge -- shared trace-derived features on the right
# ======================================================================

def bridge(ax):
    xm = (BR_X0 + BR_X1)/2
    bw = BR_X1 - BR_X0

    # Frame
    rr(ax, BR_X0, BR_Y0, bw, BR_Y1 - BR_Y0,
       radius=0.7, fc=C["bridge_bg"], ec=C["bridge_edge"],
       lw=0.7, zorder=1, alpha=0.9)

    # Header band
    hdr_h = 2.4
    rr(ax, BR_X0, BR_Y1 - hdr_h, bw, hdr_h, radius=0.7,
       fc=C["bridge_text"], ec=C["bridge_text"], lw=0, zorder=2)
    t(ax, xm, BR_Y1 - hdr_h/2, "Shared features",
      fs=7.0, fw="bold", c="white", z=5)

    # Subtitle
    t(ax, xm, BR_Y1 - hdr_h - 1.1,
      "trace-derived,  12-dim",
      fs=5.0, c=C["bridge_text"], z=5, s="italic")

    # Feature pills
    pills = [
        ("pass-rate spread",  True),
        ("failure density",   False),
        ("difficulty tier",   False),
        ("# memories",        False),
        ("# turns",           False),
        ("# checks",          False),
        ("risk one-hot",      False),
    ]
    ptop = BR_Y1 - hdr_h - 2.8
    pbot = BR_Y0 + 4.2
    pstep = (ptop - pbot) / (len(pills) - 1)

    for i, (lab, is_hero) in enumerate(pills):
        yy = ptop - i*pstep
        pw = bw - 1.6
        ph = 1.6 if is_hero else 1.35
        if is_hero:
            rr(ax, BR_X0 + 0.55, yy - ph/2 - 0.2, bw - 1.1, ph + 0.4,
               radius=0.35, fc=C["B_hero_glow"], ec="none",
               lw=0, zorder=2)
            rr(ax, BR_X0 + 0.8, yy - ph/2, pw, ph, radius=0.3,
               fc=C["B_accent"], ec=C["B_box_hi_fill"], lw=1.0, zorder=3)
            t(ax, xm, yy, lab + "  *",
              fs=5.4, fw="bold", c="white", z=4)
        else:
            rr(ax, BR_X0 + 0.8, yy - ph/2, pw, ph, radius=0.3,
               fc="white", ec=C["bridge_text"], lw=0.5, zorder=3)
            t(ax, xm, yy, lab,
              fs=5.0, c=C["A_text"], z=4)

    # Footer
    t(ax, xm, BR_Y0 + 2.5, "* hero feature",
      fs=4.6, s="italic", c=C["bridge_text"], z=4)
    t(ax, xm, BR_Y0 + 1.2, "Panel a  ->  Panel b",
      fs=4.6, fw="bold", c=C["bridge_text"], z=4)

    # Arrows in/out
    y_a = (PA_Y0 + PA_Y1)/2
    y_b = (PB_Y0 + PB_Y1)/2
    arr(ax, PA_X1 - 0.3, y_a, BR_X0 + 0.3, y_a,
        color=C["bridge_arrow"], lw=1.1, zorder=4, head=2.0)
    arr(ax, BR_X0 + 0.3, y_b, PB_X1 - 0.3, y_b,
        color=C["bridge_arrow"], lw=1.1, zorder=4, head=2.0)


# ======================================================================
# Comparison strip -- efficiency + preservation KPIs
# ======================================================================

def comp_strip(ax):
    w = CS_X1 - CS_X0
    h = CS_Y1 - CS_Y0
    rr(ax, CS_X0, CS_Y0, w, h, radius=0.6,
       fc=C["cs_bg"], ec=C["cs_edge"], lw=0.7, zorder=1)

    # Title on the left
    t(ax, CS_X0 + 2.0, CS_Y0 + h/2 + 0.4,
      "Efficiency",
      ha="left", fs=6.4, fw="bold", c=C["neutral_dk"], z=3)
    t(ax, CS_X0 + 2.0, CS_Y0 + h/2 - 0.9,
      "full  vs.  20 % subset",
      ha="left", fs=4.8, s="italic", c=C["neutral_md"], z=3)

    tiles = [
        ("Episodes",        "120  ->  24",       "5.0 x fewer",  C["B_accent"]),
        ("Compute",         "~18 h  ->  ~3.6 h", "5.0 x faster", C["B_accent"]),
        ("Model ranking",   r"$\rho$ = 0.975",   "preserved",    C["pass"]),
        ("High-risk det.",  "recall = 1.00",     "preserved",    C["pass"]),
    ]
    nt = len(tiles)
    tx0, tx1 = 22.0, CS_X1 - 1.0
    t_gap = 0.7
    tw = (tx1 - tx0 - (nt - 1)*t_gap) / nt
    ty = CS_Y0 + 0.6
    th = h - 1.2

    for i, (lb, val, delta, dc) in enumerate(tiles):
        x = tx0 + i*(tw + t_gap)
        rr(ax, x, ty, tw, th, radius=0.35,
           fc=C["white"], ec=C["cs_edge"], lw=0.55, zorder=2)
        t(ax, x + tw/2, ty + th - 0.55, lb,
          fs=5.4, c=C["neutral_md"], z=4)
        t(ax, x + tw/2, ty + th/2, val,
          fs=7.5, fw="bold", c=C["neutral_dk"], z=4)
        t(ax, x + tw/2, ty + 0.45, delta,
          fs=5.8, fw="bold", c=dc, z=4)


# ======================================================================
# Assembly
# ======================================================================

def build_figure():
    fig = plt.figure(figsize=(7.5, 4.2), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.set_aspect("equal")
    ax.set_axis_off()

    panel_a(ax)
    panel_b(ax)
    bridge(ax)
    comp_strip(ax)

    return fig


def main():
    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = build_figure()
    base = out_dir / "framework_overview"

    fig.savefig(f"{base}.svg", bbox_inches=None)
    print(f"[ok] SVG -> {base}.svg")
    fig.savefig(f"{base}.pdf", bbox_inches=None)
    print(f"[ok] PDF -> {base}.pdf")
    fig.savefig(f"{base}.png", dpi=400, bbox_inches=None)
    print(f"[ok] PNG -> {base}.png")
    plt.close(fig)
    print("[ok] Done.")


if __name__ == "__main__":
    main()
