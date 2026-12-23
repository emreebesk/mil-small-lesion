"""Bildiri şekilleri ve ana tablo. Girdi: Colab'da src.fig_export'un ürettiği figdata.zip + repodaki meta/. GPU gerekmez.

Çıktılar (--out, her şekil PDF + PNG):
  sekil_ikilem      4 panel: (a) softmax dikkatinin tümöre düşen payı, (b) ABMIL-Σ sigmoid toplamında tümör payı,
                    (c) A3'ün ham skor sayımı, x = çekirdek tümör yaması sayısı; (d) dikkatten çap ↔ patolog çapı.
                    (b) sonradan, betimleyici (docs/predictions.md P12b'ye ek).
  sekil_haritalar   kurala göre seçilmiş 3 slayt × 4 sütun: tümör, ABMIL softmax, ABMIL-Σ sigmoid, A3 eşik üstü yamalar
  harita_hepsi      fig_export'un seçtiği bütün slaytlar (seçim için, bildiriye girmez)
  sekil_karisiklik  ABMIL / ABMIL-Σ / A3 karışıklık matrisleri (3 seed ortalaması)
  sekil_saglamlik   A3 − A1 Macro-F1 ve mikro-makro AUC kazancı, hasta kümeli %95 GA, bütün koşular
  tablo_ana.tex/.md 3 seed ortalama ± SS; ayrıca tablo_ana_seed.csv

Kullanım: python -m src.figures --zip figdata.zip --out figures/ [--n-boot 2000]
"""
import argparse
import json
import os
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from .p13_eval import metrics  # noqa: E402
from .pn_stage import patient_table, scores  # noqa: E402
from .stage_gate import MPP, P_COLS, STEP, UNIT, confusion  # noqa: E402

# Renkler: dataviz referans paleti. Kollar kategorik ilk 3 yuva (her çiftte CVD ΔE ≥ 12,6); kontrast uyarısı nedeniyle
# kollar her yerde doğrudan etiketli. Sınıflar sıralı gri + işaret biçimi (baskıda da ayrışır).
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
ARM = {"ABMIL": "#257de0", "ABMIL-Σ": "#f47230", "A3": "#00b894"}
# bildiride görünen adlar (iç kodlar A1/A3 yalnız kodda kalır)
NAME = {"ABMIL": "ABMIL", "ABMIL-Σ": "ABMIL-Σ", "A1": "ABMIL + eşik", "A3": "ABMIL + Boyut"}
CLS = {1: ("ITC", "#9a9a9a", "^"), 2: ("Mikro", "#5c5c5c", "o"), 3: ("Makro", "#1f1f1f", "s")}
TRUTH = "#ec4647"
TISSUE = "#ececec"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac",
                                                    "#0e3d7e"])
# haritalarda sıfıra yakın ağırlık dokunun gri tonuna karışır
WMAP = LinearSegmentedColormap.from_list("wmap", [TISSUE, "#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e"])
MM = STEP * UNIT * MPP / 1000  # bir yama adımı, mm (≈0,124)
W1, W2 = 3.5, 7.16  # IEEE tek / çift sütun genişliği (inç)
ZERO = 0.05  # log eksende "çap 0" satırının konumu
HE_FADE = 0.7  # bindirme sütunlarında H&E koyuluğu (1 = özgün)
CLS_TR = ["Negatif", "ITC", "Mikro", "Makro"]


def tr(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def style():
    fdir = "/usr/share/fonts/truetype/liberation"
    if os.path.isdir(fdir):
        for f in os.listdir(fdir):
            if f.startswith("LiberationSerif"):
                font_manager.fontManager.addfont(os.path.join(fdir, f))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"yazıldı: {name}")


def comma_fmt(nd):
    return FuncFormatter(lambda v, _: tr(v, nd))


def log_fmt():
    def f(v, _):
        if v <= 0:
            return ""
        e = np.log10(v)
        if abs(e - round(e)) > 1e-6:
            return ""
        e = int(round(e))
        return {0: "1", 1: "10", 2: "100"}.get(e, f"$10^{{{e}}}$")
    return FuncFormatter(f)


def arm_bar(ax, c):
    """Kolun rengi: panelin üst kenarında kalın bir çizgi (metin rengi metin mürekkebinde kalır)."""
    ax.plot([0, 1], [1, 1], transform=ax.transAxes, color=c, lw=2.4, clip_on=False, solid_capstyle="butt", zorder=6)


def panel_tag(ax, t):
    ax.text(-0.02, 1.04, t, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold", color=INK)


# ----------------------------------------------------------------------------------------------------------- şekil 1
def fig_dilemma(W, out):
    m = pd.read_csv(os.path.join(W, "mass.csv"))
    m = m[(m.label > 0) & (m.n_core > 0)].copy()
    m["sig_share"] = m.sig_core / m.sig_total
    m["n1p"] = m.raw_n1 + 1
    D = pd.read_csv(os.path.join(W, "slides_p12_uni_s0.csv"))
    T = D[D.role == "test"].merge(pd.read_csv("meta/lesion_stats.csv")[["slide", "largest_focus_mm"]], on="slide")
    T = T[T.label > 0]

    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.95), gridspec_kw={"wspace": 0.48})
    spec = [("softmax_core", "Tümördeki softmax payı", "(a) ABMIL", ARM["ABMIL"], "lin"),
            ("sig_share", "Tümördeki sigmoid payı", "(b) ABMIL-Σ", ARM["ABMIL-Σ"], "log"),
            ("n1p", "τ₁ üstü yama sayısı + 1", "(c) ABMIL + Boyut: sayım", ARM["A3"], "log")]
    for ax, (col, ylab, title, c, ys) in zip(axs[:3], spec):
        for lab, (nm, gc, mk) in CLS.items():
            t = m[m.label == lab]
            ax.scatter(t.n_core, t[col], s=7, marker=mk, facecolor=gc, edgecolor="white", linewidth=0.3,
                       alpha=0.85, label=nm, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(log_fmt())
        ax.xaxis.set_minor_formatter(NullFormatter())
        if ys == "log":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            ax.yaxis.set_major_formatter(log_fmt())
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(0, 1.04)
            ax.yaxis.set_major_formatter(comma_fmt(1))
        ax.set_xlabel("Tümör yaması sayısı")
        ax.set_ylabel(ylab)
        ax.set_title(title, color=INK, pad=4, loc="left")
        arm_bar(ax, c)
        mi, ma = m[m.label == 2][col].median(), m[m.label == 3][col].median()
        ratio = tr(ma / mi, 2) if ma / mi < 10 else f"{ma / mi:.0f}"
        ax.text(0.97, 0.05, f"makro/mikro\nmedyan oranı {ratio}×", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5, color=INK, linespacing=1.1,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.5))
    axs[2].legend(loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.3, markerscale=1.4,
                  labelspacing=0.3)

    ax = axs[3]
    for lab, (nm, gc, mk) in CLS.items():
        t = T[T.label == lab]
        ax.scatter(t.largest_focus_mm, t.attn_diam.where(t.attn_diam > 0, ZERO), s=7, marker=mk, facecolor=gc,
                   edgecolor="white", linewidth=0.3, alpha=0.85, zorder=3)
    lim = (0.04, 40)
    ax.plot(lim, lim, ls=(0, (3, 2)), color=INK2, lw=0.7, zorder=2)
    for v in (0.2, 2.0):
        ax.axvline(v, color=INK2, lw=0.5, ls=":")
        ax.axhline(v, color=INK2, lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(LogLocator(base=10, numticks=5))
        a_.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1) if v < 1 else f"{v:.0f}"))
        a_.set_minor_formatter(NullFormatter())
    ax.set_yticks([ZERO, 0.1, 1, 10], ["0", "0,1", "1", "10"])
    ax.axhline(0.075, color=INK2, lw=0.5, ls=(0, (1, 1.5)))  # eksen kırığı: altındaki satır τ1 üstü yaması olmayanlar
    ax.set_xlabel("Patolog çapı (mm)")
    ax.set_ylabel("Dikkatten çap (mm)")
    ax.set_title("(d) ABMIL + Boyut: çap", color=INK, pad=4, loc="left")
    arm_bar(ax, ARM["A3"])
    rho = spearmanr(T.attn_diam, T.largest_focus_mm).statistic
    ax.text(0.97, 0.05, f"ρ = {tr(rho, 2)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.5))
    save(fig, out, "sekil_ikilem")

    rows = []
    for col in ("n_core", "softmax_core", "sig_share", "n1p"):
        mi, ma = m[m.label == 2][col].median(), m[m.label == 3][col].median()
        rows.append(f"{col:14s} mikro medyan {mi:10.4g}  makro medyan {ma:10.4g}  oran {ma / mi:8.2f}  "
                    f"ρ(n_core) {spearmanr(m.n_core, m[col]).statistic:.3f}")
    for lab, (nm, _, _) in CLS.items():
        t = m[m.label == lab]
        rows.append(f"{nm:6s} n={len(t):3d}  medyan çekirdek {t.n_core.median():7.0f}  softmax payı {t.softmax_core.median():.3f}  "
                    f"sigmoid payı {t.sig_share.median():.2e}  τ1 üstü {t.raw_n1.median():.0f}")
    rows.append(f"(d) dikkatten çap ↔ patolog çapı ρ {rho:.3f} (n={len(T)})")
    return rows


# ----------------------------------------------------------------------------------------------------------- şekil 2
def grid_of(xy, vals, fill=np.nan):
    g = np.round(xy / STEP).astype(int)
    g -= g.min(0)
    H, Wd = g[:, 1].max() + 1, g[:, 0].max() + 1
    img = np.full((H, Wd), fill, float)
    img[g[:, 1], g[:, 0]] = vals
    return img, g


def crop_box(core, tissue, min_mm, max_mm):
    lab, n = ndimage.label(core, structure=np.ones((3, 3)))
    if n == 0:
        ys, xs = np.nonzero(tissue)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        half = int(np.ceil(min_mm / MM / 2))
        return cy - half, cy + half, cx - half, cx + half
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    ys, xs = np.nonzero(lab == big)
    side = max(np.ptp(ys), np.ptp(xs)) + 1
    side = int(np.clip(side * 1.6 + 4, min_mm / MM, max_mm / MM))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    return cy - side // 2, cy - side // 2 + side, cx - side // 2, cx - side // 2 + side


def sub(img, box, fill=np.nan):
    y0, y1, x0, x1 = box
    out = np.full((y1 - y0, x1 - x0), fill, float)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, img.shape[0]), min(x1, img.shape[1])
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def slide_box(xy, pl_s, n, label):
    """Kırpma kutusu: ızgara birimi (y0, y1, x0, x1) ve seviye-0 pikseli (x0, y0, x1, y1). Hücre i, seviye-0'da
    [i·512, (i+1)·512) aralığını kaplar (yama sol üst köşesi xy·16, yama 512 px)."""
    core = np.zeros(n, bool)
    core[pl_s[(pl_s.center == 1) | (pl_s.frac >= 0.25)].idx.values] = True
    tis, _ = grid_of(xy, 1.0, 0.0)
    cimg, _ = grid_of(xy, core.astype(float), 0.0)
    box = crop_box(cimg > 0, tis > 0, {0: 2.5, 1: 1.5, 2: 2.5, 3: 6.0}[int(label)], 12.0)
    gmin = np.round(xy / STEP).astype(int).min(0)
    px = STEP * UNIT
    l0 = ((box[2] + gmin[0]) * px, (box[0] + gmin[1]) * px, (box[3] + gmin[0]) * px, (box[1] + gmin[1]) * px)
    return box, tuple(int(v) for v in l0), core, tis, cimg


def overlay(ax, vals, ext, cmap, amax=0.85):
    """Değeri 0–1 olan ızgarayı renk + saydamlık olarak bindirir (0 = görünmez)."""
    v = np.nan_to_num(vals, nan=0.0)
    rgba = cmap(np.clip(v, 0, 1))
    rgba[..., 3] = np.clip(v, 0, 1) * amax
    ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=2)


def map_row(axs, s, meta, Z, xy, pl, wsi=None):
    raw, w = Z[f"{s}__raw"], Z[f"{s}__softmax"]
    sig = Z.get(f"{s}__sig")
    t1, t2 = Z[f"{s}__thr"]
    p = pl[pl.slide == s]
    frac = np.zeros(len(raw))
    frac[p.idx.values] = p.frac.values
    lab = int(meta.label)
    box, _, core, tis, cimg = slide_box(xy, p, len(raw), lab)
    tis_c, core_c = sub(tis, box, 0) > 0, sub(cimg, box, 0) > 0
    ext = [0, (box[3] - box[2]) * MM, (box[1] - box[0]) * MM, 0]
    if wsi is not None:
        mpp = wsi[1].get("mpp_x") or MPP
        ext = [e * mpp / MPP for e in ext]
        return map_row_wsi(axs, meta, ext, box, xy, raw, w, sig, t1, t2, tis_c, core_c, wsi, mpp)

    def base(ax):
        ax.imshow(np.where(tis_c, 0.0, np.nan), cmap=LinearSegmentedColormap.from_list("t", [TISSUE, TISSUE]),
                  extent=ext, interpolation="nearest")

    def contour(ax):
        if core_c.any():
            up = np.kron(core_c.astype(float), np.ones((8, 8)))
            ys = (np.arange(up.shape[0]) + 0.5) / 8 * MM
            xs = (np.arange(up.shape[1]) + 0.5) / 8 * MM
            ax.contour(xs, ys, up, levels=[0.5], colors=[TRUTH], linewidths=0.8)

    ax = axs[0]
    base(ax)
    fimg, _ = grid_of(xy, frac, 0.0)
    f_c = sub(fimg, box, 0)
    ax.imshow(np.where(f_c > 0, f_c, np.nan), cmap=LinearSegmentedColormap.from_list("r", ["#f7c6c6", "#b8282a"]),
              vmin=0, vmax=1, extent=ext, interpolation="nearest")
    contour(ax)

    ax = axs[1]
    base(ax)
    wimg, _ = grid_of(xy, w / w.max(), np.nan)
    ax.imshow(np.where(tis_c, sub(wimg, box), np.nan), cmap=WMAP, vmin=0, vmax=1, extent=ext, interpolation="nearest")
    contour(ax)

    ax = axs[2]
    base(ax)
    if sig is not None:
        simg, _ = grid_of(xy, sig, np.nan)
        ax.imshow(np.where(tis_c, sub(simg, box), np.nan), cmap=WMAP, vmin=0, vmax=1, extent=ext,
                  interpolation="nearest")
    contour(ax)

    ax = axs[3]
    base(ax)
    rimg, _ = grid_of(xy, raw, -np.inf)
    r_c = sub(rimg, box, -np.inf)
    lvl = np.where(r_c > t2, 2.0, np.where(r_c > t1, 1.0, np.nan))
    ax.imshow(lvl, cmap=LinearSegmentedColormap.from_list("a", ["#7fdcc8", "#00785f"]), vmin=1, vmax=2, extent=ext,
              interpolation="nearest")
    contour(ax)
    ax.text(0.04, 0.96, f"{tr(meta.attn_diam, 2)} mm", transform=ax.transAxes, ha="left", va="top", fontsize=6,
            color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    for ax, c in zip(axs[1:], (meta.A0, meta.ABMIL_sig, meta.A3)):
        ax.text(0.96, 0.04, pred_name(c), transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK,
                fontweight="bold" if c == meta.label else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    sb = {0: 0.5, 1: 0.5, 2: 0.5, 3: 2.0}[lab]
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    x0, y0 = ext[1] * 0.06, ext[2] * 0.92
    axs[0].plot([x0, x0 + sb], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt")
    axs[0].text(x0 + sb / 2, y0 - ext[2] * 0.03, f"{tr(sb, 1)} mm", ha="center", va="bottom", fontsize=6, color=INK)


def poly_lines(ax, polys, px_mm, color, lw):
    from matplotlib import patheffects
    for ring in polys:
        r = np.asarray(ring, float) * px_mm
        ax.plot(r[:, 0], r[:, 1], color=color, lw=lw, zorder=4, solid_joinstyle="round",
                path_effects=[patheffects.Stroke(linewidth=lw + 1.0, foreground="white", alpha=0.9), patheffects.Normal()])


def map_row_wsi(axs, meta, ext, box, xy, raw, w, sig, t1, t2, tis_c, core_c, wsi, mpp):
    img, info = wsi
    px_mm = mpp / 1000  # seviye-0 pikseli → mm, slaytın kendi mpp'si (ölçek çubuğu doğru olsun)
    # renkli H&E, bindirme sütunlarında biraz açılmış (renk korunur, haritalar okunur)
    pale = (255 - (255 - img[..., :3].astype(np.float32)) * HE_FADE).astype(np.uint8)
    polys = info.get("polygons", [])
    for j, ax in enumerate(axs):
        ax.imshow(img if j == 0 else pale, extent=ext, interpolation="lanczos", zorder=1)
    wimg, _ = grid_of(xy, w / w.max(), np.nan)
    overlay(axs[1], np.where(tis_c, sub(wimg, box), np.nan), ext, WMAP)
    if sig is not None:
        simg, _ = grid_of(xy, sig, np.nan)
        overlay(axs[2], np.where(tis_c, sub(simg, box), np.nan), ext, WMAP)
    rimg, _ = grid_of(xy, raw, -np.inf)
    r_c = sub(rimg, box, -np.inf)
    lvl = np.where(r_c > t2, 1.0, np.where(r_c > t1, 0.55, 0.0))
    overlay(axs[3], lvl, ext, LinearSegmentedColormap.from_list("a", ["#7fdcc8", "#00785f"]), amax=0.8)
    for j, ax in enumerate(axs):
        if polys:
            poly_lines(ax, polys, px_mm, INK, 0.7)
        elif core_c.any():  # annotasyon poligonu yoksa: yama etiketlerinden yumuşatılmış kontur
            from matplotlib import patheffects
            up = ndimage.gaussian_filter(np.kron(core_c.astype(float), np.ones((8, 8))), 3)
            cell = ext[1] / core_c.shape[1]
            ys = (np.arange(up.shape[0]) + 0.5) / 8 * cell
            xs = (np.arange(up.shape[1]) + 0.5) / 8 * cell
            cs = ax.contour(xs, ys, up, levels=[0.5], colors=[INK], linewidths=0.7, zorder=4)
            cs.set(path_effects=[patheffects.Stroke(linewidth=1.7, foreground="white", alpha=0.9),
                                 patheffects.Normal()])
    axs[3].text(0.04, 0.96, f"{tr(meta.attn_diam, 2)} mm", transform=axs[3].transAxes, ha="left", va="top", fontsize=6,
                color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    for ax, c in zip(axs[1:], (meta.A0, meta.ABMIL_sig, meta.A3)):
        ax.text(0.96, 0.04, pred_name(c), transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK,
                fontweight="bold" if c == meta.label else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    sb = {0: 0.5, 1: 0.5, 2: 0.5, 3: 2.0}[int(meta.label)]
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    x0, y0 = ext[1] * 0.06, ext[2] * 0.92
    axs[0].plot([x0, x0 + sb], [y0, y0], color="white", lw=3.2, solid_capstyle="butt", zorder=5)
    axs[0].plot([x0, x0 + sb], [y0, y0], color=INK, lw=1.6, solid_capstyle="butt", zorder=6)
    axs[0].text(x0 + sb / 2, y0 - ext[2] * 0.03, f"{tr(sb, 1)} mm", ha="center", va="bottom", fontsize=6, color=INK,
                zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))


def figure_rows(meta):
    want = ["ABMIL 3 dedi, A3 düzeltti", "ABMIL 2 dedi, A3 düzeltti", "ABMIL-Σ tümörsüz dedi, A3 mikro dedi"]
    return pd.concat([meta[meta.neden == w].head(1) for w in want])


def export_boxes(W, out):
    """WSI kırpması için kutular (Colab: src.wsi_crops). Şekildeki ızgarayla aynı hesap."""
    meta = pd.read_csv(os.path.join(W, "maps_meta.csv"))
    Z = np.load(os.path.join(W, "maps.npz"))
    xy_all = np.load("meta/patch_coords.npz")
    pl = pd.read_csv("meta/patch_labels.csv.gz")
    nm = pd.read_csv("meta/name_convert.csv").set_index("slide")["origin"]
    fig_sl = set(figure_rows(meta).slide)
    rows = []
    for _, r in meta.iterrows():
        n = len(Z[f"{r.slide}__raw"])
        _, l0, _, _, _ = slide_box(xy_all[r.slide], pl[pl.slide == r.slide], n, r.label)
        rows.append({"slide": r.slide, "origin": nm.get(r.slide, r.slide), "label": int(r.label), "x0": l0[0], "y0": l0[1],
                     "x1": l0[2], "y1": l0[3], "sekil": int(r.slide in fig_sl)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "crop_boxes.csv"), index=False)
    print(f"yazıldı: crop_boxes.csv ({len(rows)} slayt, şekilde {len(fig_sl)})")


def load_wsi(path):
    if not path or not os.path.exists(path):
        return {}
    from PIL import Image
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".json"):
                info = json.loads(z.read(n))
                img = np.asarray(Image.open(z.open(info["image"])).convert("RGB"))
                out[info["slide"]] = (img, info)
    print(f"WSI kırpmaları: {sorted(out)}")
    return out


def pred_name(c):
    return CLS_TR[int(c)] if c >= 0 else "–"


def fig_maps(W, out, wsi_zip=None):
    meta = pd.read_csv(os.path.join(W, "maps_meta.csv"))
    Z = dict(np.load(os.path.join(W, "maps.npz")))
    xy_all = np.load("meta/patch_coords.npz")
    pl = pd.read_csv("meta/patch_labels.csv.gz")
    pl = pl[pl.slide.isin(meta.slide)]
    cols = [("Patolog", None), ("ABMIL", "ABMIL"), ("ABMIL-Σ", "ABMIL-Σ"), ("ABMIL + Boyut", "A3")]

    def draw(rows, name, width, wsi=None):
        side = (width - 0.3) / 4
        fig, axs = plt.subplots(len(rows), 4, figsize=(width, (side + 0.05) * len(rows) + 0.2),
                                gridspec_kw={"wspace": 0.04, "hspace": 0.06})
        axs = np.atleast_2d(axs)
        for i, (_, r) in enumerate(rows.iterrows()):
            map_row(axs[i], r.slide, r, Z, xy_all[r.slide], pl, (wsi or {}).get(r.slide))
            xml = f"\n{tr(r.xml_mm, 2)} mm" if pd.notna(r.xml_mm) else ""
            axs[i, 0].set_ylabel(f"{CLS_TR[int(r.label)]}{xml}", fontsize=6.5, color=INK, labelpad=2)
        for j, (c, arm) in enumerate(cols):
            axs[0, j].set_title(c, color=INK, pad=4, fontsize=7)
            if arm:
                arm_bar(axs[0, j], ARM[arm])
        fig.canvas.draw()
        b1, b2, b3 = axs[-1, 1].get_position(), axs[-1, 2].get_position(), axs[-1, 3].get_position()
        cax = fig.add_axes([b1.x0 + 0.01, b1.y0 - 0.045, b2.x1 - b1.x0 - 0.02, 0.012])
        cb = fig.colorbar(ScalarMappable(Normalize(0, 1), WMAP), cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(0.4)
        cb.set_ticks([0, 0.5, 1], labels=["0", "0,5", "1"])
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
        cb.set_label("ağırlık (ABMIL: en büyüğe oranla)", fontsize=6, labelpad=1)
        lax = fig.add_axes([b3.x0, b3.y0 - 0.075, b3.width, 0.05])
        lax.axis("off")
        lax.legend(handles=[Patch(fc="#7fdcc8", label="> τ₁"), Patch(fc="#00785f", label="> τ₂")], loc="center",
                   ncol=2, frameon=False, fontsize=6, handlelength=1, handletextpad=0.3, columnspacing=0.8)
        save(fig, out, name)

    rows = figure_rows(meta)
    if len(rows):
        draw(rows, "sekil_haritalar", W1)
        wsi = load_wsi(wsi_zip)
        if all(s in wsi for s in rows.slide):
            draw(rows, "sekil_haritalar_he", W1, wsi)
    draw(meta, "harita_hepsi", W2)


# ----------------------------------------------------------------------------------------------------------- tablo
def arm_preds(W):
    p = pd.read_csv(os.path.join(W, "preds.csv"))
    p["arm"] = p.arm.replace({"A0": "ABMIL"})
    return p


def table(W, out):
    p = arm_preds(W)
    arms = [a for a in ("ABMIL", "ABMIL-Σ", "A3") if a in set(p.arm)]
    rows, cms = [], {a: [] for a in arms}
    for s in sorted(p.seed.unique()):
        ps = p[p.seed == s]
        ref = ps[ps.arm == arms[0]].sort_values("slide")
        y, f, sl = ref.label.values.astype(int), ref.k.values.astype(int), ref.slide.values
        P = {a: ps[ps.arm == a].set_index("slide").loc[sl, P_COLS].values.astype(float) for a in arms}
        pred = {a: P[a].argmax(1) for a in arms}
        full, t, est = patient_table(sl, y, pred)
        for a in arms:
            r = metrics(P[a], y, f)
            pn = scores(t, est[a]) if len(full) else {"qwk": np.nan, "mi_ma": np.nan}
            cms[a].append(confusion(y, pred[a]))
            rows.append({"seed": s, "kol": a, "macro_f1": r["macro_f1"], "mm_auc": r["mm_auc"], "mm_conf": r["mm_conf"],
                         "itc_auc": r["itc_auc"], "pn_qwk": pn["qwk"], "pn_mi_ma": pn["mi_ma"], "n_hasta": len(full)})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "tablo_ana_seed.csv"), index=False)
    cols = [("macro_f1", "Macro-F1", 3), ("mm_auc", "Mi–Ma AUC", 3), ("mm_conf", "Mi↔Ma", 1), ("itc_auc", "ITC AUC", 3),
            ("pn_qwk", "pN QWK", 3), ("pn_mi_ma", "pN1mi↔pN1", 1)]
    g = S.groupby("kol")
    md = ["| Kol | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{3 seed ortalaması $\pm$ standart sapma (UNI, 1.350 test slaytı; "
           r"hasta düzeyi 170 hasta).}", r"\label{tab:ana}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
           r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Kol & " + " & ".join(c[1].replace("↔", r"$\leftrightarrow$") for c in cols) + r" \\", r"\midrule"]
    for a in arms:
        cells_md, cells_tex = [], []
        for c, _, nd in cols:
            mu, sd = g.get_group(a)[c].mean(), g.get_group(a)[c].std(ddof=1)
            if nd == 1:
                cells_md.append(f"{tr(mu, 1)} ± {tr(sd, 1)}")
                cells_tex.append(f"{tr(mu, 1).replace(',', '{,}')}$\\pm${tr(sd, 1).replace(',', '{,}')}")
            else:
                cells_md.append(f"{tr(mu, nd)} ± {tr(sd, nd)}")
                cells_tex.append(f"{tr(mu, nd).replace(',', '{,}')}$\\pm${tr(sd, nd).replace(',', '{,}')}")
        name = {"ABMIL-Σ": r"ABMIL-$\Sigma$", "A3": r"\textbf{ABMIL + Boyut}"}.get(a, a)
        md.append(f"| {NAME[a]} | " + " | ".join(cells_md) + " |")
        tex.append(f"{name} & " + " & ".join(cells_tex) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "tablo_ana.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(out, "tablo_ana.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))
    return {a: np.mean(cms[a], axis=0) for a in arms}


def fp_itc(W, out):
    """Sonradan: tümörsüz slaytlara ITC deme oranı ve gerçek pN0 hastalarda pN0(i+) tahmini; A1 ile kıyas, nedeni ayırmak için
    (A1'de de yüksekse kaynak ikinci aşamanın sınıf dengeli ağırlığı, boyut öznitelikleri değil)."""
    p = arm_preds(W)
    L = ["kol      seed  negatif→ITC (slayt)  negatif→tümörlü (slayt)  pN0→pN0(i+) (hasta)  pN0 hasta"]
    for s in sorted(p.seed.unique()):
        ps = p[p.seed == s]
        ref = ps[ps.arm == "ABMIL"].sort_values("slide")
        y, sl = ref.label.values.astype(int), ref.slide.values
        arms = [a for a in ("ABMIL", "A1", "A3", "ABMIL-Σ") if a in set(ps.arm)]
        pred = {a: ps[ps.arm == a].set_index("slide").loc[sl, P_COLS].values.argmax(1) for a in arms}
        full, t, est = patient_table(sl, y, pred)
        for a in arms:
            neg = y == 0
            r_itc, r_pos = (pred[a][neg] == 1).mean(), (pred[a][neg] > 0).mean()
            n0 = t == 0
            L.append(f"{a:8s} {s:4d}  {r_itc:19.3f}  {r_pos:23.3f}  {int((est[a][n0] == 1).sum()):19d}  {int(n0.sum()):9d}")
    open(os.path.join(out, "kontrol_pn0.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------------------------------------- şekil 3
def fig_confusion(cms, out):
    arms = list(cms)
    fig, axs = plt.subplots(1, len(arms), figsize=(W2 * 0.78, 2.0), gridspec_kw={"wspace": 0.12})
    for ax, a in zip(np.atleast_1d(axs), arms):
        cm = cms[a]
        rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rn, cmap=BLUES, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if rn[i, j] > 0.55 else INK)
        for i, j in ((2, 3), (3, 2)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=TRUTH, lw=1.2))
        ax.set_xticks(range(4), CLS_TR, fontsize=6.5)
        ax.set_yticks(range(4), CLS_TR if ax is np.atleast_1d(axs)[0] else [""] * 4, fontsize=6.5)
        ax.grid(False)
        ax.set_title(f"{NAME[a]}\nmikro↔makro karışma {cm[2, 3] + cm[3, 2]:.0f}", color=INK, pad=6, linespacing=1.3)
        arm_bar(ax, ARM[a])
        ax.set_xlabel("Tahmin")
    np.atleast_1d(axs)[0].set_ylabel("Gerçek")
    save(fig, out, "sekil_karisiklik")


# ----------------------------------------------------------------------------------------------------------- şekil 4
def fig_robust(W, out, n_boot):
    from .robust import compare
    runs = [("auc", "UNI s0", "p12_uni_s0"), ("auc", "UNI s1", "p11_uni_s1"), ("auc", "UNI s2", "p11_uni_s2"),
            ("auc", "CONCH s2", "p11_conch_s2")] + \
           [(r, f"UNI s{s}", f"p16_{r}_uni_s{s}") for r in ("nll", "last") for s in (0, 1, 2)]
    R = []
    for rule, name, d in runs:
        f = os.path.join(W, f"slides_{d}.csv")
        if not os.path.exists(f):
            continue
        _, ci = compare(pd.read_csv(f), n_boot)
        R.append((rule, name, ci[("A3", "A1")]["f1"], ci[("A3", "A1")]["mm"]))
        print(f"{rule:5s} {name:9s} F1 {ci[('A3', 'A1')]['f1']}  mm {ci[('A3', 'A1')]['mm']}")
    if not R:
        return []
    rule_tr = {"auc": "en iyi AUC", "nll": "en düşük kayıp", "last": "son epoch"}
    fig, axs = plt.subplots(1, 2, figsize=(W1, 0.32 + 0.17 * len(R)), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = np.arange(len(R))[::-1]
    for ax, k, lab in ((axs[0], 2, "Macro-F1 kazancı"), (axs[1], 3, "Mi–Ma AUC kazancı")):
        for y, r in zip(ys, R):
            d, lo, hi = r[k]
            ax.plot([lo, hi], [y, y], color=ARM["A3"], lw=1.2, solid_capstyle="butt")
            ax.plot(d, y, "o", ms=3.2, color=ARM["A3"], mec="white", mew=0.4)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel(lab)
        ax.xaxis.set_major_locator(MultipleLocator(0.02 if k == 2 else 0.05))
        ax.xaxis.set_major_formatter(comma_fmt(2))
        ax.grid(axis="y", visible=False)
    for ax in axs:
        for i in range(1, len(R)):
            if R[i][0] != R[i - 1][0]:
                ax.axhline(ys[i] + 0.5, color=GRID, lw=0.6)
    axs[0].set_yticks(ys, [f"{r[1]} · {rule_tr[r[0]]}" for r in R], fontsize=6.5)
    axs[0].set_ylim(-0.6, len(R) - 0.4)
    save(fig, out, "sekil_saglamlik")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-robust", action="store_true")
    ap.add_argument("--wsi", default=None, help="src.wsi_crops çıktısı (wsi_crops.zip)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W = os.path.join(a.out, "_veri")
    os.makedirs(W, exist_ok=True)
    zipfile.ZipFile(a.zip).extractall(W)
    style()
    log = fig_dilemma(W, a.out)
    export_boxes(W, a.out)
    fig_maps(W, a.out, a.wsi)
    cms = table(W, a.out)
    fp_itc(W, a.out)
    fig_confusion(cms, a.out)
    if not a.skip_robust:
        fig_robust(W, a.out, a.n_boot)
    open(os.path.join(a.out, "sekil_sayilari.txt"), "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
