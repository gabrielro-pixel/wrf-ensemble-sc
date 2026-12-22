import glob
import io
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from PIL import Image
import requests
from scipy.ndimage import gaussian_filter, maximum_filter, zoom
from scipy.spatial import cKDTree

ICON_BASE = os.environ.get("ICON_BASE", "https://gabrielro-pixel.github.io/wrf-sc").rstrip("/")
ECMWF_BASE = os.environ.get("ECMWF_BASE", "https://gabrielro-pixel.github.io/wrf-ecmwf-sc").rstrip("/")
CONS_RADIUS_KM = float(os.environ.get("CONS_RADIUS_KM", "8.0"))

BRAND_TITLE = "Meteo Experimental • WRF-Ensemble SC"
BRAND_WATERMARK = "meteo-experimental • WRF-ENSEMBLE (ICON + ECMWF)"

DIAS_PT = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
MESES_PT = ["", "JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]

CIDADES_MAPA = {
    "Florianópolis": (-27.60, -48.55, 0.06, -0.02, "left"),
    "Joinville": (-26.30, -48.85, 0.06, 0.03, "left"),
    "Blumenau": (-26.92, -49.07, -0.06, 0.03, "right"),
    "Chapecó": (-27.10, -52.62, 0.06, 0.04, "left"),
    "S. M. Oeste": (-26.73, -53.52, 0.05, -0.05, "left"),
    "Lages": (-27.82, -50.33, 0.06, 0.03, "left"),
    "S. Joaquim": (-28.29, -49.93, -0.06, -0.04, "right"),
    "Criciúma": (-28.68, -49.37, -0.06, 0.02, "right"),
    "Laguna": (-28.48, -48.78, 0.06, -0.04, "left"),
}

CIDADES_ORDEM = [
    ("laguna", "Laguna"),
    ("criciuma", "Criciúma"),
    ("sao_joaquim", "São Joaquim"),
    ("lages", "Lages"),
    ("florianopolis", "Florianópolis"),
    ("blumenau", "Blumenau"),
    ("joinville", "Joinville"),
    ("mafra", "Mafra / Planalto Norte"),
    ("joacaba", "Joaçaba / Meio-Oeste"),
    ("xanxere", "Xanxerê"),
    ("chapeco", "Chapecó"),
    ("smo", "São Miguel do Oeste"),
]


def fmt_sigma_utc(dt):
    return f"{dt:%H}Z {DIAS_PT[dt.weekday()]} {dt:%d}{MESES_PT[dt.month]}{dt:%Y}"


def build_smooth_scale(anchors, anchor_colors, sub=6):
    levels, colors = [], []
    rgb = [np.array(mcolors.to_rgb(c)) for c in anchor_colors]
    for i in range(len(anchors) - 1):
        a0, a1 = anchors[i], anchors[i + 1]
        c0, c1 = rgb[i], rgb[i + 1]
        for j in range(sub):
            levels.append(a0 + (a1 - a0) * (j / sub))
            t = (j + 0.5) / sub
            colors.append(tuple(c0 + (c1 - c0) * t))
    levels.append(anchors[-1])
    cmap = ListedColormap(colors)
    cmap.set_over(anchor_colors[-1])
    cmap.set_under(anchor_colors[0])
    norm = BoundaryNorm(levels, len(colors))
    return levels, cmap, norm


SIGMA_DBZ_TICKS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 87.5]
SIGMA_DBZ_COLORS = [
    "#7f8fa6", "#5878a3", "#406b8f", "#248f5a", "#1eb832", "#74d922",
    "#e5e619", "#f5b000", "#f26400", "#e31717", "#9e0000", "#4d0011",
    "#6b3378", "#9c3cb8", "#5b2fc9", "#3d5a80",
]
SIGMA_DBZ_LVLS, SIGMA_DBZ_CMAP, SIGMA_DBZ_NORM = build_smooth_scale(SIGMA_DBZ_TICKS, SIGMA_DBZ_COLORS, sub=6)

RAIN1H_TICKS = [0.2, 1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100]
RAINACC_TICKS = [0.5, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150]
RAIN_ANCHOR_COLS = [
    "#cfe8fc", "#8cc8fa", "#469cf5", "#1c66e6", "#1bc954", "#0e9933",
    "#f2e229", "#f59e1d", "#ed5118", "#cc1424", "#8f1266", "#4f0840",
]
RAIN1H_LVLS, RAIN1H_CMAP, RAIN1H_NORM = build_smooth_scale(RAIN1H_TICKS, RAIN_ANCHOR_COLS, sub=4)
RAINACC_LVLS, RAINACC_CMAP, RAINACC_NORM = build_smooth_scale(RAINACC_TICKS, RAIN_ANCHOR_COLS, sub=4)

CAPE_TICKS = [500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000, 5000]
CAPE_ANCHOR_COLS = [
    "#93c5fd", "#38bdf8", "#34d399", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#ef4444", "#b91c1c", "#a855f7", "#701a75",
]
CAPE_LVLS, CAPE_CMAP, CAPE_NORM = build_smooth_scale(CAPE_TICKS, CAPE_ANCHOR_COLS, sub=4)

DIFF_TICKS = [-45, -35, -25, -15, -5, 5, 15, 25, 35, 45]
DIFF_COLORS = [
    "#1e3a8a", "#1d4ed8", "#3b82f6", "#93c5fd", "#f8fafc",
    "#fca5a5", "#ef4444", "#b91c1c", "#7f1d1d",
]
DIFF_CMAP = ListedColormap(DIFF_COLORS)
DIFF_CMAP.set_under("#172554")
DIFF_CMAP.set_over("#450a0a")
DIFF_NORM = BoundaryNorm(DIFF_TICKS, len(DIFF_COLORS))


# === Paleta Severa Profissional (cinza -> ciano -> verde -> amarelo -> laranja -> vermelho -> vinho -> roxo -> magenta -> rosa -> branco) ===
def _build_severe_scale(ticks, sub=8):
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
    stops = [
        (0.00, "#cccccc"),
        (0.07, "#828282"),
        (0.11, "#626e75"),
        (0.14, "#00d4ff"),
        (0.18, "#00d98b"),
        (0.23, "#30e61c"),
        (0.30, "#f5f500"),
        (0.38, "#ff9900"),
        (0.47, "#e60000"),
        (0.56, "#8c0000"),
        (0.64, "#4f000e"),
        (0.73, "#6e008f"),
        (0.82, "#b800e6"),
        (0.90, "#ff3df5"),
        (0.96, "#ffadff"),
        (1.00, "#ffffff"),
    ]
    base = LinearSegmentedColormap.from_list("severe_pro", stops, N=512)
    n_seg = len(ticks) - 1
    levels, colors = [], []
    for i in range(n_seg):
        a0, a1 = float(ticks[i]), float(ticks[i + 1])
        for j in range(sub):
            levels.append(a0 + (a1 - a0) * (j / sub))
            pos = (i + (j + 0.5) / sub) / n_seg
            colors.append(base(pos))
    levels.append(float(ticks[-1]))
    cmap = ListedColormap(colors)
    cmap.set_over("#ffffff")
    cmap.set_under("#cccccc")
    norm = BoundaryNorm(levels, len(colors))
    return levels, cmap, norm


SCP_PRO_TICKS = [0.1, 0.5, 1, 2, 4, 6, 8, 12, 16, 20, 26, 32]
SCP_PRO_LVLS, SCP_PRO_CMAP, SCP_PRO_NORM = _build_severe_scale(SCP_PRO_TICKS, sub=8)

STP_PRO_TICKS = [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 14]
STP_PRO_LVLS, STP_PRO_CMAP, STP_PRO_NORM = _build_severe_scale(STP_PRO_TICKS, sub=8)

UH_PRO_TICKS = [10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 320]
UH_PRO_LVLS, UH_PRO_CMAP, UH_PRO_NORM = _build_severe_scale(UH_PRO_TICKS, sub=8)

CAPE_PRO_TICKS = [250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4250, 5000]
CAPE_PRO_LVLS, CAPE_PRO_CMAP, CAPE_PRO_NORM = _build_severe_scale(CAPE_PRO_TICKS, sub=8)

UP_PRO_TICKS = [0.5, 1, 2, 4, 6, 8, 12, 16, 20, 25, 32, 40]
UP_PRO_LVLS, UP_PRO_CMAP, UP_PRO_NORM = _build_severe_scale(UP_PRO_TICKS, sub=8)


_GEOMS_CACHE = {}


def get_clipped_geoms(lon_min, lon_max, lat_min, lat_max):
    key = (round(lon_min, 2), round(lon_max, 2), round(lat_min, 2), round(lat_max, 2))
    if key not in _GEOMS_CACHE:
        from shapely.geometry import box
        bbox = box(lon_min - 0.6, lat_min - 0.6, lon_max + 0.6, lat_max + 0.6)

        def clip_feat(feat):
            out = []
            for g in feat.geometries():
                if g.intersects(bbox):
                    try:
                        cg = g.intersection(bbox)
                        if not cg.is_empty:
                            out.append(cg)
                    except Exception:
                        out.append(g)
            return out

        estados_feat = cfeature.NaturalEarthFeature(
            "cultural", "admin_1_states_provinces_lines", "10m", facecolor="none"
        )
        _GEOMS_CACHE[key] = {
            "lakes": clip_feat(cfeature.LAKES.with_scale("10m")),
            "coast": clip_feat(cfeature.COASTLINE.with_scale("10m")),
            "states": clip_feat(estados_feat),
            "borders": clip_feat(cfeature.BORDERS.with_scale("10m")),
        }
    return _GEOMS_CACHE[key]


def render_sigma_map(
    var_id, idx, out_dir, subtitle_left, dt_utc, dt_brt,
    lons, lats, plot_fn, cmap, norm, ticks,
    var_header, min_str, max_str,
    u_kmh=None, v_kmh=None, step_barbs=8, extend="max"
):
    lon_min, lon_max = float(np.nanmin(lons)), float(np.nanmax(lons))
    lat_min, lat_max = float(np.nanmin(lats)), float(np.nanmax(lats))
    geoms = get_clipped_geoms(lon_min, lon_max, lat_min, lat_max)

    fig_w, fig_h = 10.2, 8.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=135, facecolor="#ffffff")
    ax = fig.add_axes([0.03, 0.105, 0.94, 0.785], projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.set_facecolor("#ffffff")

    ax.add_geometries(geoms["lakes"], ccrs.PlateCarree(), facecolor="#eef6ff", edgecolor="#94a3b8", linewidth=0.45, zorder=1.0)

    if u_kmh is not None and v_kmh is not None:
        u_kt = u_kmh / 1.852
        v_kt = v_kmh / 1.852
        ax.barbs(
            lons[::step_barbs, ::step_barbs], lats[::step_barbs, ::step_barbs],
            u_kt[::step_barbs, ::step_barbs], v_kt[::step_barbs, ::step_barbs],
            length=4.5, linewidth=0.48, color="#64748b", alpha=0.55,
            transform=ccrs.PlateCarree(), zorder=2.2,
        )

    plot_fn(ax)

    ax.add_geometries(geoms["states"], ccrs.PlateCarree(), facecolor="none", edgecolor="#334155", linewidth=0.75, zorder=5.2)
    ax.add_geometries(geoms["coast"], ccrs.PlateCarree(), facecolor="none", edgecolor="#1e293b", linewidth=0.95, zorder=5.4)
    ax.add_geometries(geoms["borders"], ccrs.PlateCarree(), facecolor="none", edgecolor="#0f172a", linewidth=1.15, zorder=5.6)

    for cname, (clat, clon, dlon, dlat, ha) in CIDADES_MAPA.items():
        if lon_min <= clon <= lon_max and lat_min <= clat <= lat_max:
            ax.plot(clon, clat, "o", markersize=2.6, color="#111827", mec="#ffffff", mew=0.6, transform=ccrs.PlateCarree(), zorder=7.0)
            ax.text(
                clon + dlon, clat + dlat, cname,
                fontsize=7.6, fontweight="semibold", color="#111827", ha=ha, va="center",
                transform=ccrs.PlateCarree(), zorder=7.2,
                path_effects=[pe.withStroke(linewidth=2.3, foreground="#ffffff", alpha=0.92)],
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
        spine.set_linewidth(0.9)

    ax.text(
        0.992, 0.012, BRAND_WATERMARK, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#334155", alpha=0.7, zorder=8.0,
        path_effects=[pe.withStroke(linewidth=2.0, foreground="#ffffff", alpha=0.88)],
    )

    fig.canvas.draw()
    pos = ax.get_position()

    fig.text(pos.x0, pos.y1 + 0.044, f"WRF-Ensemble SC | {var_header}", ha="left", va="bottom", fontsize=10.6, fontweight="bold", color="#0f172a")
    fig.text(
        pos.x0, pos.y1 + 0.014,
        f"{subtitle_left}  •  Válido: {fmt_sigma_utc(dt_utc)} ({dt_brt:%d/%m %H:%M} BRT)",
        ha="left", va="bottom", fontsize=8.8, fontweight="semibold", color="#334155",
    )
    fig.text(pos.x1, pos.y1 + 0.044, "Meteo Experimental", ha="right", va="bottom", fontsize=11.0, fontweight="bold", color="#1e3a8a")

    cax = fig.add_axes([pos.x0, 0.042, pos.width * 0.84, 0.025])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks, spacing="uniform", extend=extend)
    cb.outline.set_edgecolor("#475569")
    cb.outline.set_linewidth(0.7)
    cb.ax.tick_params(labelsize=7.8, colors="#1e293b", length=3, width=0.7, pad=2)
    cb.ax.set_xticklabels([f"{t:g}" for t in ticks])

    fig.text(pos.x1, 0.062, f"MIN: {min_str}", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#111827")
    fig.text(pos.x1, 0.038, f"MAX: {max_str}", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#111827")

    out_path = os.path.join(out_dir, "maps", var_id, f"f{idx:02d}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=135, facecolor="#ffffff")
    plt.close(fig)


def fetch_json(url):
    try:
        r = requests.get(url, timeout=25)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        print(f"[AVISO] Falha ao ler {url}: {e}")
    return None


def fetch_npz(url):
    try:
        r = requests.get(url, timeout=60)
        if r.status_code == 200 and len(r.content) > 1024:
            with np.load(io.BytesIO(r.content), allow_pickle=False) as d:
                return {k: d[k] for k in d.files}
        print(f"[INFO] {url} retornou HTTP {r.status_code}")
    except Exception as e:
        print(f"[AVISO] Falha ao baixar {url}: {e}")
    return None


def build_regridder(src_lats, src_lons, dst_lats, dst_lons):
    cos_lat = np.cos(np.deg2rad(np.nanmean(dst_lats)))
    src_pts = np.column_stack([src_lats.ravel(), src_lons.ravel() * cos_lat])
    dst_pts = np.column_stack([dst_lats.ravel(), dst_lons.ravel() * cos_lat])
    tree = cKDTree(src_pts)
    dists, idxs = tree.query(dst_pts, k=4)
    w = 1.0 / np.maximum(dists, 1e-6) ** 2
    w /= w.sum(axis=1, keepdims=True)
    return idxs, w, dst_lats.shape


def apply_regrid_3d(arr3d, idxs, w, shape2d):
    nt = arr3d.shape[0]
    out = np.empty((nt, shape2d[0], shape2d[1]), dtype=np.float32)
    for t in range(nt):
        flat = arr3d[t].astype(np.float32).ravel()
        vals = flat[idxs]
        out[t] = np.sum(vals * w, axis=1).reshape(shape2d)
    return out


def render_hour_task(args):
    (
        idx, dt_utc_iso, out_dir, sub_left, lons, lats, win_nb,
        ri, re, r1i, r1e, racci, racce, capei, capee, wi, we, u_m, v_m, uhi, uhe,
        uh_sw, scp_sw, stp_sw
    ) = args
    dt_utc = datetime.fromisoformat(dt_utc_iso)
    dt_brt = dt_utc - timedelta(hours=3)
    step_barbs = max(6, lons.shape[1] // 26)

    # 1) Consenso Convectivo suavizado (sem blocos quadrados)
    r_px = max(1, win_nb // 2)
    yy, xx = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
    disk = (xx * xx + yy * yy) <= (r_px * r_px)

    ri_c = np.clip(np.nan_to_num(ri, nan=0.0), 0.0, 85.0)
    re_c = np.clip(np.nan_to_num(re, nan=0.0), 0.0, 85.0)

    ri_nb = maximum_filter(ri_c, footprint=disk)
    re_nb = maximum_filter(re_c, footprint=disk)
    cap_raw = np.minimum(ri_nb, re_nb)
    cap_soft = gaussian_filter(cap_raw, sigma=0.75)

    cell_core = gaussian_filter(np.maximum(ri_c, re_c), sigma=0.85)
    w_agree = np.clip((cap_soft - 8.0) / 12.0, 0.0, 1.0)
    cons_dbz = gaussian_filter(np.minimum(cell_core, cap_soft) * w_agree, sigma=0.65)

    single_raw = ((np.maximum(ri_c, re_c) >= 30.0) & (cap_raw < 18.0)).astype(float)
    single_field = gaussian_filter(single_raw, sigma=0.6)

    lons_z = zoom(lons, 2, order=1)
    lats_z = zoom(lats, 2, order=1)
    cons_z = np.clip(zoom(cons_dbz, 2, order=1), 0.0, 85.0)
    single_z = zoom(single_field, 2, order=1)

    def p_cons(ax):
        if np.nanmax(cons_z) >= 12.0:
            ax.contourf(lons_z, lats_z, cons_z, levels=SIGMA_DBZ_LVLS, cmap=SIGMA_DBZ_CMAP, norm=SIGMA_DBZ_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0)
        if np.nanmax(single_z) >= 0.35:
            ax.contour(lons_z, lats_z, single_z, levels=[0.35], colors="#475569", linewidths=1.0, linestyles="--", transform=ccrs.PlateCarree(), zorder=4.2)

    sub_cons = f"{sub_left.replace(' em comum', '')} • Tracejado = só 1 modelo"
    render_sigma_map(
        "consenso_dbz", idx, out_dir, sub_cons, dt_utc, dt_brt, lons, lats, p_cons,
        SIGMA_DBZ_CMAP, SIGMA_DBZ_NORM, SIGMA_DBZ_TICKS,
        f"Consenso Convectivo [dBZ] (±{int(round(CONS_RADIUS_KM))} km)",
        f"{max(float(np.nanmin(cons_dbz)), 0.0):.1f}", f"{float(np.nanmax(cons_dbz)):.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 2) Envelope Máximo (Pior Cenário: dBZ + UH)
    dbz_max = np.maximum(ri, re)
    uh_max_h = np.maximum(uhi, uhe)

    def p_rmax(ax):
        if np.nanmax(dbz_max) >= SIGMA_DBZ_TICKS[0]:
            ax.contourf(lons, lats, dbz_max, levels=SIGMA_DBZ_LVLS, cmap=SIGMA_DBZ_CMAP, norm=SIGMA_DBZ_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0)
        if np.nanmax(uh_max_h) >= 25.0:
            ax.contourf(lons, lats, uh_max_h, levels=[45.0, 9999.0], colors=["#000000"], alpha=0.5, transform=ccrs.PlateCarree(), zorder=4.0)
            ax.contour(lons, lats, uh_max_h, levels=[25.0, 50.0, 75.0, 125.0], colors="#000000", linewidths=[1.3, 1.6, 1.8, 2.0], transform=ccrs.PlateCarree(), zorder=4.5)

    render_sigma_map(
        "radar_max", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats, p_rmax,
        SIGMA_DBZ_CMAP, SIGMA_DBZ_NORM, SIGMA_DBZ_TICKS,
        "Envelope Máximo (Pior Cenário): Refletividade [dBZ] + UH [<-25]",
        f"{max(float(np.nanmin(dbz_max)), -20.0):+.1f}", f"{float(np.nanmax(dbz_max)):+.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 3) Divergência (ICON - ECMWF)
    diff_dbz = np.where(np.maximum(ri, re) >= 15.0, ri - re, 0.0)

    def p_diff(ax):
        if np.nanmax(np.abs(diff_dbz)) >= 5.0:
            ax.contourf(lons, lats, diff_dbz, levels=DIFF_TICKS, cmap=DIFF_CMAP, norm=DIFF_NORM, extend="both", transform=ccrs.PlateCarree(), zorder=3.0)

    render_sigma_map(
        "radar_diff", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats, p_diff,
        DIFF_CMAP, DIFF_NORM, DIFF_TICKS,
        "Divergência dBZ (Vermelho = +ICON | Azul = +ECMWF)",
        f"{float(np.nanmin(diff_dbz)):+.1f}", f"{float(np.nanmax(diff_dbz)):+.1f}",
        extend="both",
    )

    # 4) Chuva Horária Média
    r1_mean = 0.5 * (r1i + r1e)
    render_sigma_map(
        "rain1h_mean", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
        lambda ax: ax.contourf(lons, lats, r1_mean, levels=RAIN1H_LVLS, cmap=RAIN1H_CMAP, norm=RAIN1H_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0) if np.nanmax(r1_mean) >= RAIN1H_TICKS[0] else None,
        RAIN1H_CMAP, RAIN1H_NORM, RAIN1H_TICKS,
        "Chuva Horária Média [mm/h] e Vento Médio 10m",
        f"{float(np.nanmin(r1_mean)):.1f}", f"{float(np.nanmax(r1_mean)):.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 5) Chuva Acumulada Média (janela comum)
    ra_mean = 0.5 * (racci + racce)
    render_sigma_map(
        "rainacc_mean", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
        lambda ax: ax.contourf(lons, lats, ra_mean, levels=RAINACC_LVLS, cmap=RAINACC_CMAP, norm=RAINACC_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0) if np.nanmax(ra_mean) >= RAINACC_TICKS[0] else None,
        RAINACC_CMAP, RAINACC_NORM, RAINACC_TICKS,
        "Chuva Acumulada Média [mm] (janela comum)",
        f"{float(np.nanmin(ra_mean)):.1f}", f"{float(np.nanmax(ra_mean)):.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 6) Chuva Acumulada Máxima (pior cenário)
    ra_max = np.maximum(racci, racce)
    render_sigma_map(
        "rainacc_max", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
        lambda ax: ax.contourf(lons, lats, ra_max, levels=RAINACC_LVLS, cmap=RAINACC_CMAP, norm=RAINACC_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0) if np.nanmax(ra_max) >= RAINACC_TICKS[0] else None,
        RAINACC_CMAP, RAINACC_NORM, RAINACC_TICKS,
        "Chuva Acumulada Máxima / Pior Cenário [mm]",
        f"{float(np.nanmin(ra_max)):.1f}", f"{float(np.nanmax(ra_max)):.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 7) MLCAPE Médio
    cape_m = 0.5 * (capei + capee)
    render_sigma_map(
        "mlcape_mean", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
        lambda ax: ax.contourf(lons, lats, cape_m, levels=CAPE_PRO_LVLS, cmap=CAPE_PRO_CMAP, norm=CAPE_PRO_NORM, extend="max", transform=ccrs.PlateCarree(), zorder=3.0) if np.nanmax(cape_m) >= CAPE_PRO_TICKS[0] else None,
        CAPE_PRO_CMAP, CAPE_PRO_NORM, CAPE_PRO_TICKS,
        "MLCAPE Médio 100 hPa [J/kg] e Vento Médio 10m",
        f"{float(np.nanmin(cape_m)):.0f}", f"{float(np.nanmax(cape_m)):.0f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 8) Vento / Rajada 10m Máxima
    w_max = np.maximum(wi, we)
    w_lv = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90]
    w_cm = plt.get_cmap("plasma")
    w_nm = BoundaryNorm(w_lv, w_cm.N)
    render_sigma_map(
        "wind_max", idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
        lambda ax: ax.contourf(lons, lats, w_max, levels=w_lv, cmap=w_cm, norm=w_nm, extend="max", transform=ccrs.PlateCarree(), zorder=3.0),
        w_cm, w_nm, w_lv,
        "Vento / Rajada 10m Máxima (Envelope) [km/h]",
        f"{float(np.nanmin(w_max)):.1f}", f"{float(np.nanmax(w_max)):.1f}",
        u_kmh=u_m, v_kmh=v_m, step_barbs=step_barbs,
    )

    # 9-11) Swaths Conjuntos (UH, SCP, STP)
    sw_specs = [
        ("uh_swath", uh_sw, UH_PRO_TICKS, UH_PRO_LVLS, UH_PRO_CMAP, UH_PRO_NORM, "Swath Conjunto |UH| Máx. Acumulada [m²/s²]", ".0f"),
        ("scp_swath", scp_sw, SCP_PRO_TICKS, SCP_PRO_LVLS, SCP_PRO_CMAP, SCP_PRO_NORM, "Swath Conjunto SCP Máx. Acumulado [HS]", ".1f"),
        ("stp_swath", stp_sw, STP_PRO_TICKS, STP_PRO_LVLS, STP_PRO_CMAP, STP_PRO_NORM, "Swath Conjunto STP Máx. Acumulado [HS]", ".2f"),
    ]
    for vid, arr, ticks, lv, cm, nm, hdr, fmts in sw_specs:
        render_sigma_map(
            vid, idx, out_dir, sub_left, dt_utc, dt_brt, lons, lats,
            lambda ax, _a=arr, _t0=ticks[0], _l=lv, _c=cm, _n=nm: ax.contourf(lons, lats, _a, levels=_l, cmap=_c, norm=_n, extend="max", transform=ccrs.PlateCarree(), zorder=3.0) if np.nanmax(_a) >= _t0 else None,
            cm, nm, ticks, hdr, f"{float(np.nanmin(arr)):{fmts}}", f"{float(np.nanmax(arr)):{fmts}}",
        )

    return idx


def gerar_mp4_var(args):
    var_id, out_dir = args
    pngs = sorted(glob.glob(os.path.join(out_dir, "maps", var_id, "f*.png")))
    if len(pngs) < 2 or not shutil.which("ffmpeg"):
        return var_id, False

    vid_dir = os.path.join(out_dir, "videos")
    os.makedirs(vid_dir, exist_ok=True)
    mp4_path = os.path.join(vid_dir, f"{var_id}.mp4")
    tmp_dir = os.path.join(vid_dir, f".tmp_{var_id}")
    os.makedirs(tmp_dir, exist_ok=True)
    list_path = os.path.join(tmp_dir, "list.txt")

    def qpath(p):
        return os.path.abspath(p).replace("'", "'\\''")

    try:
        sizes = [Image.open(fp).size for fp in pngs]
        tw = max(w for w, _ in sizes)
        th = max(h for _, h in sizes)
        tw += tw % 2
        th += th % 2

        norm_pngs = []
        for k, (fp, sz) in enumerate(zip(pngs, sizes)):
            if sz == (tw, th):
                norm_pngs.append(fp)
            else:
                out_fp = os.path.join(tmp_dir, f"pad_{k:03d}.png")
                with Image.open(fp) as im:
                    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
                    canvas.paste(im.convert("RGB"), ((tw - sz[0]) // 2, (th - sz[1]) // 2))
                    canvas.save(out_fp)
                norm_pngs.append(out_fp)

        lines = ["ffconcat version 1.0"]
        for fp in norm_pngs[:-1]:
            lines.append(f"file '{qpath(fp)}'")
            lines.append("duration 0.55")
        last_q = qpath(norm_pngs[-1])
        lines.append(f"file '{last_q}'")
        lines.append("duration 1.5")
        lines.append(f"file '{last_q}'")
        open(list_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")

        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
            "-vf", "fps=20", "-c:v", "libx264", "-preset", "fast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "1", mp4_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        return var_id, (res.returncode == 0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_side_by_side(meta_i, meta_e):
    if not meta_i or not meta_e:
        return {"variables": [], "steps": []}

    map_i = {s["utc"]: s for s in meta_i.get("steps", [])}
    map_e = {s["utc"]: s for s in meta_e.get("steps", [])}
    common_utc = sorted(set(map_i.keys()) & set(map_e.keys()))

    vars_e = {v["id"]: v for v in meta_e.get("variables", [])}
    common_vars = [
        {"id": v["id"], "name": v["name"]}
        for v in meta_i.get("variables", [])
        if v["id"] in vars_e
    ]

    steps = []
    for k, u in enumerate(common_utc):
        si, se = map_i[u], map_e[u]
        steps.append({
            "idx": k,
            "utc": u,
            "brt": si.get("brt", u),
            "icon_code": si["code"],
            "ecmwf_code": se["code"],
            "icon_h": f"+{si['idx']:02d}h",
            "ecmwf_h": f"+{se['idx']:02d}h",
        })
    return {
        "icon_base": ICON_BASE,
        "ecmwf_base": ECMWF_BASE,
        "icon_tag": meta_i.get("updated_brt", ""),
        "ecmwf_tag": meta_e.get("updated_brt", ""),
        "variables": common_vars,
        "steps": steps,
    }


def build_meteograms_cmp(mg_i, mg_e):
    def norm_mg(mg):
        if not mg:
            return {}
        out = {}
        for cid, val in mg.items():
            ncid = "laguna" if cid == "imarui" else cid
            out[ncid] = val
        return out

    ni, ne = norm_mg(mg_i), norm_mg(mg_e)
    result = {}
    for cid, cname in CIDADES_ORDEM:
        di, de = ni.get(cid), ne.get(cid)
        if not di and not de:
            continue
        ti = di["times"] if di else []
        te = de["times"] if de else []
        all_t = list(dict.fromkeys(ti + te))
        # Ordenar cronologicamente (DD/MM HHh)
        def sort_key(s):
            try:
                dm, hh = s.split()
                d, m = map(int, dm.split("/"))
                h = int(hh.replace("h", ""))
                return (m, d, h)
            except Exception:
                return (99, 99, 99)
        all_t.sort(key=sort_key)

        idx_i = {t: k for k, t in enumerate(ti)}
        idx_e = {t: k for k, t in enumerate(te)}

        def align(d, idx_map, key):
            if not d:
                return [None] * len(all_t)
            arr = d.get(key, [])
            return [arr[idx_map[t]] if t in idx_map and idx_map[t] < len(arr) else None for t in all_t]

        result[cid] = {
            "name": cname,
            "times": all_t,
            "icon": {k: align(di, idx_i, k) for k in ("t2", "td2", "wind", "rain1h")},
            "ecmwf": {k: align(de, idx_e, k) for k in ("t2", "td2", "wind", "rain1h")},
        }
    return result


def main():
    out_dir = sys.argv[1]
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/4] Lendo metadados de {ICON_BASE} e {ECMWF_BASE}...", flush=True)
    meta_i = fetch_json(f"{ICON_BASE}/metadata.json")
    meta_e = fetch_json(f"{ECMWF_BASE}/metadata.json")
    mg_i = fetch_json(f"{ICON_BASE}/meteograms.json")
    mg_e = fetch_json(f"{ECMWF_BASE}/meteograms.json")

    print("[2/4] Baixando ensemble_fields.npz dos dois WRFs...", flush=True)
    npz_i = fetch_npz(f"{ICON_BASE}/ensemble_fields.npz")
    npz_e = fetch_npz(f"{ECMWF_BASE}/ensemble_fields.npz")

    sbs = build_side_by_side(meta_i, meta_e)
    mg_cmp = build_meteograms_cmp(mg_i, mg_e)

    ens_vars = [
        {"id": "consenso_dbz", "name": "Consenso Convectivo (ICON ∩ ECMWF)"},
        {"id": "radar_max", "name": "Envelope Máx. (dBZ + UH)"},
        {"id": "radar_diff", "name": "Divergência (ICON − ECMWF)"},
        {"id": "rain1h_mean", "name": "Chuva Horária Média (mm/h)"},
        {"id": "rainacc_mean", "name": "Chuva Acumulada Média (mm)"},
        {"id": "rainacc_max", "name": "Chuva Acumulada Máx. (mm)"},
        {"id": "mlcape_mean", "name": "MLCAPE Médio (J/kg)"},
        {"id": "wind_max", "name": "Vento / Rajada 10m Máx. (km/h)"},
        {"id": "uh_swath", "name": "Swath Conjunto |UH| Máx."},
        {"id": "scp_swath", "name": "Swath Conjunto SCP Máx."},
        {"id": "stp_swath", "name": "Swath Conjunto STP Máx."},
    ]

    ens_steps = []
    status_msg = ""
    has_ens = False

    if npz_i is None or npz_e is None:
        missing = []
        if npz_i is None:
            missing.append("WRF-ICON (wrf-sc)")
        if npz_e is None:
            missing.append("WRF-ECMWF (wrf-ecmwf-sc)")
        status_msg = (
            "Aguardando 1 nova rodada de " + " e ".join(missing)
            + " para gerar os campos numéricos (ensemble_fields.npz). "
            + "Enquanto isso, o Comparador Lado a Lado e os Meteogramas já estão ativos!"
        )
        print(f"[INFO] {status_msg}", flush=True)
    else:
        ti_list = [str(x) for x in npz_i["times_utc"].tolist()]
        te_list = [str(x) for x in npz_e["times_utc"].tolist()]
        common_t = sorted(set(ti_list) & set(te_list))
        if not common_t:
            status_msg = (
                f"Sem horários UTC em comum entre as rodadas atuais "
                f"(ICON: {ti_list[0]}..{ti_list[-1]} | ECMWF: {te_list[0]}..{te_list[-1]})."
            )
            print(f"[INFO] {status_msg}", flush=True)
        else:
            has_ens = True
            idx_i = [ti_list.index(t) for t in common_t]
            idx_e = [te_list.index(t) for t in common_t]

            lats_i, lons_i = npz_i["lats"].astype(np.float64), npz_i["lons"].astype(np.float64)
            lats_e, lons_e = npz_e["lats"].astype(np.float64), npz_e["lons"].astype(np.float64)

            keys = ("refl", "rain1h", "mlcape", "wspd", "u10", "v10", "uh", "scp", "stp")
            di = {k: npz_i[k][idx_i].astype(np.float32) for k in keys}
            de = {k: npz_e[k][idx_e].astype(np.float32) for k in keys}

            if lats_i.shape == lats_e.shape and np.allclose(lats_i, lats_e, atol=1e-3) and np.allclose(lons_i, lons_e, atol=1e-3):
                lats, lons = lats_i, lons_i
            elif lats_i.size <= lats_e.size:
                print("[3/4] Regradeando ECMWF para a grade do ICON...", flush=True)
                lats, lons = lats_i, lons_i
                r_idx, r_w, r_sh = build_regridder(lats_e, lons_e, lats, lons)
                for k in keys:
                    de[k] = apply_regrid_3d(de[k], r_idx, r_w, r_sh)
            else:
                print("[3/4] Regradeando ICON para a grade do ECMWF...", flush=True)
                lats, lons = lats_e, lons_e
                r_idx, r_w, r_sh = build_regridder(lats_i, lons_i, lats, lons)
                for k in keys:
                    di[k] = apply_regrid_3d(di[k], r_idx, r_w, r_sh)

            # Acumulado na janela comum (justo mesmo se ciclos forem diferentes)
            r1i_c = di["rain1h"].copy()
            r1e_c = de["rain1h"].copy()
            r1i_c[0] = 0.0
            r1e_c[0] = 0.0
            racci = np.cumsum(r1i_c, axis=0)
            racce = np.cumsum(r1e_c, axis=0)

            # Pré-carregar geometrias Cartopy
            for feat in (
                cfeature.LAKES.with_scale("10m"),
                cfeature.COASTLINE.with_scale("10m"),
                cfeature.BORDERS.with_scale("10m"),
                cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none"),
            ):
                list(feat.geometries())

            dx_km = abs(float(np.nanmedian(np.diff(lons, axis=1)))) * 111.0 * np.cos(np.deg2rad(-27.5))
            win_nb = 2 * max(1, int(round(CONS_RADIUS_KM / max(dx_km, 1.0)))) + 1
            sub_left = f"ICON {str(npz_i['res_label'])} + ECMWF {str(npz_e['res_label'])} • {len(common_t)}h em comum"

            uh_run = np.zeros(lats.shape, dtype=np.float32)
            scp_run = np.zeros(lats.shape, dtype=np.float32)
            stp_run = np.zeros(lats.shape, dtype=np.float32)
            tasks = []

            for k, ts in enumerate(common_t):
                dt_u = datetime.strptime(ts, "%Y-%m-%d_%H:%M")
                dt_b = dt_u - timedelta(hours=3)
                uh_run = np.maximum(uh_run, np.maximum(di["uh"][k], de["uh"][k]))
                scp_run = np.maximum(scp_run, np.maximum(di["scp"][k], de["scp"][k]))
                stp_run = np.maximum(stp_run, np.maximum(di["stp"][k], de["stp"][k]))
                u_m = 0.5 * (di["u10"][k] + de["u10"][k])
                v_m = 0.5 * (di["v10"][k] + de["v10"][k])

                ens_steps.append({
                    "idx": k,
                    "code": f"f{k:02d}",
                    "utc": dt_u.strftime("%Y-%m-%d %H:%MZ"),
                    "brt": dt_b.strftime("%d/%m %Hh BRT"),
                })
                tasks.append((
                    k, dt_u.isoformat(), out_dir, sub_left, lons, lats, win_nb,
                    di["refl"][k], de["refl"][k], di["rain1h"][k], de["rain1h"][k],
                    racci[k], racce[k], di["mlcape"][k], de["mlcape"][k],
                    di["wspd"][k], de["wspd"][k], u_m, v_m, di["uh"][k], de["uh"][k],
                    uh_run.copy(), scp_run.copy(), stp_run.copy(),
                ))

            print(f"[3/4] Renderizando {len(tasks)} horários × {len(ens_vars)} mapas do Ensemble...", flush=True)
            with ProcessPoolExecutor(max_workers=4) as ex:
                for done in ex.map(render_hour_task, tasks):
                    print(f"  ✓ f{done:02d} pronto", flush=True)

            print("[4/4] Gerando vídeos MP4 do Ensemble...", flush=True)
            with ProcessPoolExecutor(max_workers=4) as ex:
                mp4_ok = dict(ex.map(gerar_mp4_var, [(v["id"], out_dir) for v in ens_vars]))
            for v in ens_vars:
                if mp4_ok.get(v["id"]):
                    v["mp4"] = f"videos/{v['id']}.mp4"

    meta = {
        "model": "WRF-Ensemble SC (ICON + ECMWF)",
        "icon_cycle": (meta_i or {}).get("cycle_utc", "--"),
        "ecmwf_cycle": (meta_e or {}).get("cycle_utc", "--"),
        "icon_model": (meta_i or {}).get("model", "WRF-ICON"),
        "ecmwf_model": (meta_e or {}).get("model", "WRF-ECMWF"),
        "updated_brt": (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%d/%m/%Y %H:%M BRT"),
        "has_ensemble_maps": has_ens,
        "status_msg": status_msg,
        "variables": ens_vars,
        "steps": ens_steps,
        "side_by_side": sbs,
        "cities": [{"id": cid, "name": cname} for cid, cname in CIDADES_ORDEM if cid in mg_cmp],
        "disclaimer": "Mini-Ensemble experimental combinando WRF-ICON e WRF-ECMWF sobre Santa Catarina. O consenso usa janela de vizinhança (~12 km) para reduzir falsos alarmes isolados.",
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meteograms_cmp.json"), "w", encoding="utf-8") as f:
        json.dump(mg_cmp, f, ensure_ascii=False)

    shutil.copyfile(os.path.join(os.path.dirname(__file__), "..", "site", "index.html"), os.path.join(out_dir, "index.html"))
    print(f"[OK] Site do Ensemble concluído em {out_dir}/ (ensemble={has_ens}, lado_a_lado={len(sbs['steps'])}h).", flush=True)


if __name__ == "__main__":
    main()
