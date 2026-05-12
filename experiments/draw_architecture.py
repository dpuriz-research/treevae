"""draw_architecture.py — one figure per model (base / v1 / v2 / v3)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ── Palette ───────────────────────────────────────────────────────────────
C_SHARED   = "#AED6F1"
C_UZ_V3    = "#A9DFBF"
C_GATE_V1  = "#FAD7A0"
C_GATE_V23 = "#F1948A"
C_NOGATE   = "#EBEBEB"
C_INPUT    = "#D5D8DC"
C_LOSS     = "#D7BDE2"

# ── Layout constants ──────────────────────────────────────────────────────
CX = 0.50
W  = 0.68
H  = 0.082


# ── Helpers ───────────────────────────────────────────────────────────────

def make_ax():
    fig = plt.figure(figsize=(8, 12))
    ax  = fig.add_axes([0.07, 0.04, 0.86, 0.93])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def box(ax, cy, text, color, fs=11, bold=False, hs=1.0):
    h = H * hs
    ax.add_patch(FancyBboxPatch(
        (CX - W/2, cy - h/2), W, h,
        boxstyle="round,pad=0.015",
        facecolor=color, edgecolor="#2c3e50", linewidth=1.4, zorder=3,
    ))
    ax.text(CX, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal",
            multialignment="center", zorder=4, linespacing=1.5)


def arr(ax, y0, y1, label="", sh=1.0, dh=1.0):
    ys = y0 - H * sh / 2 - 0.007
    ye = y1 + H * dh / 2 + 0.007
    ax.annotate("", xy=(CX, ye), xytext=(CX, ys),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.6),
                zorder=2)
    if label:
        ax.text(CX + 0.02, (ys + ye) / 2, label, fontsize=9.5,
                color="#444", ha="left", va="center",
                style="italic", zorder=5)


def callout(ax, y, text, color):
    ax.text(CX + W / 2 + 0.03, y, text,
            fontsize=8.5, color=color, ha="left", va="center",
            fontweight="bold", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffdf5",
                      edgecolor=color, lw=1.0, alpha=0.95), zorder=6)


def shared_arrow(ax, y_dec, y_gpath):
    x = CX + W / 2 + 0.03
    ax.annotate("",
                xy=(x, y_gpath + H / 2 + 0.005),
                xytext=(x, y_dec   - H / 2 - 0.005),
                arrowprops=dict(arrowstyle="<->", color="#e67e22",
                                lw=2.0, linestyle="dashed"),
                zorder=5)
    ax.text(x + 0.015, (y_dec + y_gpath) / 2,
            "shared\nA_zh", fontsize=9, color="#e67e22",
            ha="left", va="center", fontweight="bold")


def hyper_box(ax, text):
    ax.text(CX, 0.055, text, ha="center", va="center", fontsize=9.5,
            multialignment="center", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f9f9f9",
                      edgecolor="#aaaaaa", lw=0.9))


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 1 — Base MrVI
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = make_ax()
ax.text(CX, 0.965, "Base MrVI", ha="center", fontsize=15,
        fontweight="bold", color="#333333")

Y = dict(input=0.875, enc=0.758, uz=0.630, dec=0.500, loss=0.338)

box(ax, Y["input"], "Input\nx_n  ·  s_n  ·  b_n  ·  age_cat_n", C_INPUT)
arr(ax, Y["input"], Y["enc"])
box(ax, Y["enc"],
    "Encoder\nx_n, s_n  →  μ, σ\nreparameterise  →  u_n",
    C_SHARED)
arr(ax, Y["enc"], Y["uz"], label="u_n")
box(ax, Y["uz"],
    "EncoderUZ  (cross-attention)\nu_n,  s_n,  age_cat  →  z_base,  ε_n",
    C_SHARED)
arr(ax, Y["uz"], Y["dec"], label="z_n = z_base + ε_n")
box(ax, Y["dec"],
    "Decoder\nz_n,  b_n  →  h_n,  φ\nh_n = softmax( A_zh · v_n )",
    C_SHARED)
arr(ax, Y["dec"], Y["loss"], label="h_n,  φ")
box(ax, Y["loss"],
    "Loss\nL = − log Dir( x_n | h_n · φ )  +  β ( KL_u  +  L_zu )\n"
    "Full Dirichlet  —  all G taxa, no masking",
    C_LOSS, hs=1.18)

callout(ax, Y["dec"],
        "No hurdle:\nfull Dirichlet\nover all taxa", "#2471a3")

hyper_box(ax,
    "L=16  ·  L_u=8  ·  K=4  ·  hidden=32  ·  layers=1\n"
    "φ_init = log(200)  ·  No gate parameters")

fig.savefig("arch_base_mrvi.pdf", dpi=150, bbox_inches="tight")
fig.savefig("arch_base_mrvi.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved arch_base_mrvi")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 2 — Hurdle v1
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = make_ax()
ax.text(CX, 0.965, "Hurdle v1", ha="center", fontsize=15,
        fontweight="bold", color="#2471a3")

Y = dict(input=0.880, enc=0.778, uz=0.672, dec=0.566,
         gpath=0.448, gate=0.330, loss=0.192)

box(ax, Y["input"], "Input\nx_n  ·  s_n  ·  b_n  ·  age_cat_n", C_INPUT)
arr(ax, Y["input"], Y["enc"])
box(ax, Y["enc"],
    "Encoder\nx_n, s_n  →  μ, σ  →  u_n",
    C_SHARED)
arr(ax, Y["enc"], Y["uz"], label="u_n")
box(ax, Y["uz"],
    "EncoderUZ  (cross-attention)\nu_n,  s_n,  age_cat  →  z_base,  ε_n",
    C_SHARED)
arr(ax, Y["uz"], Y["dec"], label="z_n = z_base + ε_n")
box(ax, Y["dec"],
    "Decoder\nz_n,  b_n  →  h_n,  φ,  v_n,  dec_logits",
    C_SHARED)
arr(ax, Y["dec"], Y["gpath"], label="v_n  (detached)")
box(ax, Y["gpath"],
    "Gate Input:  v_n .detach()  →  W_g · v_n\n"
    "Separate L×G linear projection  (L × G extra params)\n"
    "∇ from BCE does NOT reach decoder",
    C_GATE_V1, hs=1.18)
arr(ax, Y["gpath"], Y["gate"], sh=1.18)
box(ax, Y["gate"],
    "HurdleGate v1\nπ_ng  =  σ( α_g  +  W_g · v_n )\n"
    "α_g : per-gene intercept  —  G params, initialised from zero rates",
    C_GATE_V1, bold=True, hs=1.10)
arr(ax, Y["gate"], Y["loss"], sh=1.10)
box(ax, Y["loss"],
    "Loss\nL = L_dir  +  λ_h · L_BCE  +  β( KL_u  +  L_zu )\n"
    "L_dir : masked Dirichlet  (present taxa only)",
    C_LOSS, hs=1.18)

callout(ax, Y["gpath"],
        "∇ blocked here\nBCE and decoder\nare independent", "#c0392b")

hyper_box(ax,
    "L=16  ·  L_u=8  ·  K=15  ·  hidden=64  ·  layers=2\n"
    "φ_init = log(100)  ·  Gate adds L×G independent params")

fig.savefig("arch_hurdle_v1.pdf", dpi=150, bbox_inches="tight")
fig.savefig("arch_hurdle_v1.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved arch_hurdle_v1")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 3 — Hurdle v2
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = make_ax()
ax.text(CX, 0.965, "Hurdle v2", ha="center", fontsize=15,
        fontweight="bold", color="#1e8449")

Y = dict(input=0.880, enc=0.778, uz=0.672, dec=0.566,
         gpath=0.448, gate=0.330, loss=0.192)

box(ax, Y["input"], "Input\nx_n  ·  s_n  ·  b_n  ·  age_cat_n", C_INPUT)
arr(ax, Y["input"], Y["enc"])
box(ax, Y["enc"],
    "Encoder\nx_n, s_n  →  μ, σ  →  u_n",
    C_SHARED)
arr(ax, Y["enc"], Y["uz"], label="u_n")
box(ax, Y["uz"],
    "EncoderUZ  (cross-attention)\nu_n,  s_n,  age_cat  →  z_base,  ε_n",
    C_SHARED)
arr(ax, Y["uz"], Y["dec"], label="z_n = z_base + ε_n")
box(ax, Y["dec"],
    "Decoder\nz_n,  b_n  →  h_n,  φ,  dec_logits\n"
    "dec_logits_g  =  ( A_zh · v_n )_g   (pre-softmax scores)",
    C_SHARED, hs=1.10)
arr(ax, Y["dec"], Y["gpath"], label="dec_logits  (no detach)", sh=1.10)
box(ax, Y["gpath"],
    "Gate Input:  dec_logits  reused directly from Decoder\n"
    "No separate projection  —  0 extra gate parameters\n"
    "∇ from BCE flows back through A_zh",
    C_GATE_V23, hs=1.18)
arr(ax, Y["gpath"], Y["gate"], sh=1.18)
box(ax, Y["gate"],
    "HurdleGateV2\nπ_ng  =  σ( α_g  −  logit_ng )\n"
    "High logit  →  large h_ng  AND  small π_ng   (forced agreement)",
    C_GATE_V23, bold=True, hs=1.10)
arr(ax, Y["gate"], Y["loss"], sh=1.10)
box(ax, Y["loss"],
    "Loss\n"
    "L = L_dir  +  λ_h · L_BCE  +  λ_p · L_pres  +  β( KL_u  +  L_zu )\n"
    "L_pres  =  ( h_n · (1 − mask) ).sum()   — penalise mass on absent taxa",
    C_LOSS, hs=1.18)

shared_arrow(ax, Y["dec"], Y["gpath"])
callout(ax, Y["gate"],
        "BCE + Dirichlet\npull A_zh in\nsame direction", "#1e8449")

hyper_box(ax,
    "L=16  ·  L_u=8  ·  K=15  ·  hidden=64  ·  layers=2\n"
    "φ_init = log(200)  ·  Gate adds G params only  (α_g intercepts)")

fig.savefig("arch_hurdle_v2.pdf", dpi=150, bbox_inches="tight")
fig.savefig("arch_hurdle_v2.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved arch_hurdle_v2")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 4 — Hurdle v3
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = make_ax()
ax.text(CX, 0.965, "Hurdle v3", ha="center", fontsize=15,
        fontweight="bold", color="#7d3c98")

Y = dict(input=0.880, enc=0.778, uz=0.662, dec=0.548,
         gpath=0.430, gate=0.312, loss=0.175)

box(ax, Y["input"], "Input\nx_n  ·  s_n  ·  b_n  ·  age_cat_n", C_INPUT)
arr(ax, Y["input"], Y["enc"])
box(ax, Y["enc"],
    "Encoder  (smaller: hidden=32, layers=1)\nx_n, s_n  →  μ, σ  →  u_n",
    C_SHARED)
arr(ax, Y["enc"], Y["uz"], label="u_n")
box(ax, Y["uz"],
    "LightweightUZ  ★  (replaces cross-attention)\n"
    "z_base = proj_u( u_n )     ε_n = proj_s( emb_s + emb_age )\n"
    "L2 penalty on sample embeddings  —  prevents per-sample overfitting",
    C_UZ_V3, hs=1.22)
arr(ax, Y["uz"], Y["dec"], label="z_n = z_base + ε_n", sh=1.22)
box(ax, Y["dec"],
    "Decoder\nz_n,  b_n  →  h_n,  φ,  dec_logits\n"
    "dec_logits_g  =  ( A_zh · v_n )_g   (pre-softmax scores)",
    C_SHARED, hs=1.10)
arr(ax, Y["dec"], Y["gpath"], label="dec_logits  (no detach)", sh=1.10)
box(ax, Y["gpath"],
    "Gate Input:  dec_logits  reused directly from Decoder\n"
    "No separate projection  —  0 extra gate parameters\n"
    "∇ from BCE flows back through A_zh",
    C_GATE_V23, hs=1.18)
arr(ax, Y["gpath"], Y["gate"], sh=1.18)
box(ax, Y["gate"],
    "HurdleGatev3\nπ_ng  =  σ( α_g  −  logit_ng )\n"
    "Same formula as v2;  smaller model limits over-specialisation",
    C_GATE_V23, bold=True, hs=1.10)
arr(ax, Y["gate"], Y["loss"], sh=1.10)
box(ax, Y["loss"],
    "Loss\n"
    "L = L_dir  +  λ_h · L_BCE  +  λ_p · L_pres  +  β( KL_u  +  L_zu )  +  L_emb\n"
    "L_emb  =  δ · ‖ sample_emb_weights ‖²   (from LightweightUZ)",
    C_LOSS, hs=1.18)

shared_arrow(ax, Y["dec"], Y["gpath"])
callout(ax, Y["uz"] + H * 0.4,
        "Designed for\nsmall N:\nno attention,\nembedding reg", "#1e8449")

hyper_box(ax,
    "L=8  ·  L_u=4  ·  K=4  ·  hidden=32  ·  layers=1   ★ right-sized for small N\n"
    "φ_init = log(20)  ·  Early stopping on holdout  ·  Gate adds G params only")

fig.savefig("arch_hurdle_v3.pdf", dpi=150, bbox_inches="tight")
fig.savefig("arch_hurdle_v3.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved arch_hurdle_v3")

print("\nAll done.")
