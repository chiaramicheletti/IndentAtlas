# -*- coding: utf-8 -*-
import os
import re
import tempfile
import webbrowser
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.io as pio
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import tkinter as tk
from tkinter import filedialog, messagebox, StringVar, IntVar

pio.renderers.default = "browser"
pio.templates.default = "plotly_white"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

IMSIZEX = 656

# High-resolution PNG export settings for the Plotly modebar "Download plot as png" button
PLOT_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "indentatlas_plot",
        "width": 2200,
        "height": 1600,
        "scale": 3,
    },
}


def apply_font(fig, font_size):
    try:
        fs = int(float(font_size))
        if fs <= 0:
            fs = 12
    except (TypeError, ValueError):
        fs = 12
    fig.update_layout(font=dict(size=fs), hoverlabel=dict(font=dict(size=fs)))
    return fig


def remove_plot_grid(fig):
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return fig


def style_standard_plot(fig, font_size=12):
    apply_font(fig, font_size)
    fig.update_xaxes(
        showgrid=True,
        zeroline=False,
        showline=True,
        mirror=True,
        ticks="outside",
        linecolor="black"
    )
    fig.update_yaxes(
        showgrid=True,
        zeroline=False,
        showline=True,
        mirror=True,
        ticks="outside",
        linecolor="black"
    )
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return fig


def show_plot_with_lasso_copy(fig, font_size=12):
    fig.update_layout(dragmode="lasso", clickmode="event+select")
    apply_font(fig, font_size)
    remove_plot_grid(fig)

    post_script = r"""
    (function() {
      var gd = document.getElementById('{plot_id}');
      if (!gd) return;

      function uniq(arr) {
        var s = new Set();
        arr.forEach(function(x){
          if (x !== null && x !== undefined && String(x).trim() !== '') s.add(String(x));
        });
        return Array.from(s);
      }

      function pointInPoly(x, y, polyX, polyY) {
        var inside = false;
        for (var i = 0, j = polyX.length - 1; i < polyX.length; j = i++) {
          var xi = polyX[i], yi = polyY[i];
          var xj = polyX[j], yj = polyY[j];
          var denom = (yj - yi);
          if (Math.abs(denom) < 1e-30) denom = 1e-30;
          var intersect = ((yi > y) !== (yj > y)) &&
                          (x < (xj - xi) * (y - yi) / denom + xi);
          if (intersect) inside = !inside;
        }
        return inside;
      }

      function filterPointsStrict(evt) {
        if (!evt || !evt.points || evt.points.length === 0) return [];

        if (evt.lassoPoints && evt.lassoPoints.x && evt.lassoPoints.y &&
            evt.lassoPoints.x.length >= 3 && evt.lassoPoints.y.length >= 3) {

          var polyX = evt.lassoPoints.x;
          var polyY = evt.lassoPoints.y;

          return evt.points.filter(function(p) {
            if (p.x === null || p.y === null || p.x === undefined || p.y === undefined) return false;
            return pointInPoly(p.x, p.y, polyX, polyY);
          });
        }

        if (evt.range && evt.range.x && evt.range.y &&
            evt.range.x.length === 2 && evt.range.y.length === 2) {

          var xmin = Math.min(evt.range.x[0], evt.range.x[1]);
          var xmax = Math.max(evt.range.x[0], evt.range.x[1]);
          var ymin = Math.min(evt.range.y[0], evt.range.y[1]);
          var ymax = Math.max(evt.range.y[0], evt.range.y[1]);
          var eps = 1e-9;

          return evt.points.filter(function(p) {
            if (p.x === null || p.y === null || p.x === undefined || p.y === undefined) return false;
            return (p.x >= xmin - eps && p.x <= xmax + eps && p.y >= ymin - eps && p.y <= ymax + eps);
          });
        }

        return evt.points;
      }

      gd.on('plotly_selected', function(evt) {
        if (!evt || !evt.points || evt.points.length === 0) return;

        var pts = filterPointsStrict(evt);
        if (!pts || pts.length === 0) return;

        var ids = uniq(pts.map(function(p) { return p.customdata; }));

        ids.sort(function(a,b){
          var na = Number(a), nb = Number(b);
          if (!isNaN(na) && !isNaN(nb)) return na - nb;
          return a.localeCompare(b);
        });

        var text = ids.join(',');

        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text).then(function(){
              alert('Selected IDs copied to clipboard:\n' + text);
            }).catch(function(){
              window.prompt('Copy selected IDs:', text);
            });
          } else {
            window.prompt('Copy selected IDs:', text);
          }
        } catch (e) {
          window.prompt('Copy selected IDs:', text);
        }
      });
    })();
    """

    fd, html_path = tempfile.mkstemp(prefix="indentatlas_", suffix=".html")
    os.close(fd)

    fig.write_html(
        html_path,
        include_plotlyjs="cdn",
        full_html=True,
        post_script=post_script,
        config=PLOT_CONFIG,
    )

    try:
        webbrowser.open_new_tab(f"file://{html_path}")
    except Exception:
        fig.show(config=PLOT_CONFIG)


def get_qual_palette(name):
    palettes = {
        "Plotly": px.colors.qualitative.Plotly,
        "D3": px.colors.qualitative.D3,
        "G10": px.colors.qualitative.G10,
        "T10": px.colors.qualitative.T10,
        "Alphabet": px.colors.qualitative.Alphabet,
        "Dark24": px.colors.qualitative.Dark24,
        "Set3": px.colors.qualitative.Set3,
        "Pastel": px.colors.qualitative.Pastel,
        "Bold": px.colors.qualitative.Bold,
        "Prism": px.colors.qualitative.Prism,
        "Safe": px.colors.qualitative.Safe,
    }
    return palettes.get(name, px.colors.qualitative.Plotly)


def get_continuous_colorscales():
    return [
        "Viridis", "Cividis", "Plasma", "Inferno", "Magma", "Turbo",
        "Blues", "Greens", "Reds", "Greys", "Purples", "Oranges",
        "YlGn", "YlGnBu", "YlOrBr", "YlOrRd",
        "RdBu", "BrBG", "PiYG", "PRGn", "PuOr",
        "Plotly3", "Portland", "Electric", "Blackbody", "Earth", "Hot", "Rainbow",
    ]


def _parse_optional_float(s):
    s = (s or "").strip()
    if s == "":
        return None
    return float(s)


def apply_value_filters(df, E_min=None, E_max=None, H_min=None, H_max=None):
    if "keep curve" in df.columns:
        mask = df["keep curve"].astype(bool).copy()
    else:
        mask = pd.Series(True, index=df.index)

    if "Eᵣ [GPa]" in df.columns:
        Er = pd.to_numeric(df["Eᵣ [GPa]"], errors="coerce")
        if E_min is not None:
            mask &= (Er >= E_min)
        if E_max is not None:
            mask &= (Er <= E_max)

    if "H [GPa]" in df.columns:
        H = pd.to_numeric(df["H [GPa]"], errors="coerce")
        if H_min is not None:
            mask &= (H >= H_min)
        if H_max is not None:
            mask &= (H <= H_max)

    return mask


def parse_id_list_with_ranges(text):
    t = (text or "").strip()
    if t == "":
        return []

    t = t.replace(" ", "")
    tokens = [x for x in t.split(",") if x != ""]
    out = set()

    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or parts[0] == "" or parts[1] == "":
                raise ValueError(f"Invalid range token: '{tok}'")
            a = int(parts[0])
            b = int(parts[1])
            lo, hi = (a, b) if a <= b else (b, a)
            for v in range(lo, hi + 1):
                out.add(v)
        else:
            out.add(int(tok))

    return sorted(out)


_POINT_ID_RE = re.compile(r"_(\d+)\s*LC", re.IGNORECASE)


def extract_point_id_from_file_string(file_str):
    s = str(file_str or "")
    m = _POINT_ID_RE.search(s)
    if m:
        return int(m.group(1))

    matches = re.findall(r"\d{3,}", s)
    if matches:
        for m2 in reversed(matches):
            if not re.match(r"(20\d{6}|\d{4})$", m2):
                try:
                    return int(m2)
                except Exception:
                    pass
    return None


def enforce_unique_point_ids(df, policy="aggregate"):
    if "index" not in df.columns:
        return df, 0

    df = df.copy()
    dup_mask = df["index"].duplicated(keep=False)
    if not bool(dup_mask.any()):
        return df, 0

    n_dupe_rows = int(dup_mask.sum())

    if policy == "drop":
        df2 = df.drop_duplicates(subset=["index"], keep="first").copy()
        return df2, n_dupe_rows

    def _join_unique(series):
        vals = [str(x) for x in series.dropna().astype(str).tolist()]
        seen = set()
        out = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return " | ".join(out)

    agg = {}
    for c in ["X [mm]", "Y [mm]", "Eᵣ [GPa]", "H [GPa]", "hdepth(nm)"]:
        if c in df.columns:
            agg[c] = "mean"

    if "File" in df.columns:
        agg["File"] = _join_unique
    for c in ["validity calibr", "exclude curve", "keep curve"]:
        if c in df.columns:
            agg[c] = "max"

    df2 = df.groupby("index", as_index=False).agg(agg)

    for c in ["validity calibr", "exclude curve", "keep curve"]:
        if c in df2.columns:
            df2[c] = df2[c].astype(bool)

    return df2, n_dupe_rows


def _alignment_origin(df, alignment):
    if alignment == 0:
        x0 = (df["X [mm]"].min() + df["X [mm]"].max()) / 2
        y0 = (df["Y [mm]"].min() + df["Y [mm]"].max()) / 2
        return x0, y0

    def safe_iloc(row, col, fallback):
        try:
            return float(df.iloc[row, col])
        except Exception:
            return fallback

    x_fallback = float(df["X [mm]"].iloc[0])
    y_fallback = float(df["Y [mm]"].iloc[0])

    if alignment == 1:
        return safe_iloc(0, 3, x_fallback), safe_iloc(-1, 4, y_fallback)
    if alignment == 2:
        return safe_iloc(-1, 3, x_fallback), safe_iloc(-1, 4, y_fallback)
    if alignment == 3:
        return safe_iloc(0, 3, x_fallback), safe_iloc(0, 4, y_fallback)
    if alignment == 4:
        return safe_iloc(-1, 3, x_fallback), safe_iloc(0, 4, y_fallback)

    return x_fallback, y_fallback


def _compute_image_coords(df, image_width, image_height, alignment, dx=0.0, dy=0.0, rot_deg=0.0, scale=1.0):
    df = df.copy()

    p_x = IMSIZEX / float(image_width)
    p_y = p_x

    x0, y0 = _alignment_origin(df, alignment)

    x_pix = (df["X [mm]"] - x0) * 1000 / p_x + image_width / 2
    y_pix = image_height / 2 - (df["Y [mm]"] - y0) * 1000 / p_y

    x_coords = x_pix.astype(float)
    y_coords = y_pix.astype(float)

    if dx != 0.0 or dy != 0.0 or rot_deg != 0.0 or scale != 1.0:
        theta = np.deg2rad(rot_deg)
        cos_t = float(np.cos(theta))
        sin_t = float(np.sin(theta))

        x0v = x_coords.to_numpy()
        y0v = y_coords.to_numpy()

        xr = x0v * cos_t - y0v * sin_t
        yr = x0v * sin_t + y0v * cos_t

        x1 = xr * scale + dx
        y1 = yr * scale + dy

        x_coords = pd.Series(x1, index=df.index)
        y_coords = pd.Series(y1, index=df.index)

    return x_coords, y_coords


def image_scatplot_overlay_gui(
    fpathim,
    df,
    colName,
    alignment,
    marker_size,
    marker_symbol,
    colorscale_name,
    vmin_override,
    vmax_override,
    value_filter_mask,
    font_size=12,
    dx_corr=0.0,
    dy_corr=0.0,
    rot_deg=0.0,
    scale_factor=1.0,
):
    df = df.copy()

    if fpathim:
        im = Image.open(fpathim)
        width, height = im.size
        x_coords, y_coords = _compute_image_coords(
            df, width, height,
            alignment=alignment,
            dx=dx_corr, dy=dy_corr,
            rot_deg=rot_deg, scale=scale_factor
        )
        fig = px.imshow(im)
    else:
        x_coords = df["X [mm]"]
        y_coords = df["Y [mm]"]
        fig = go.Figure()
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    prop = pd.to_numeric(df[colName], errors="coerce")
    plot_mask = value_filter_mask & prop.notna()

    if int(plot_mask.sum()) == 0:
        messagebox.showinfo("No points to plot", f"No points to plot for {colName} after applying filters.")
        return

    dfp = df.loc[plot_mask].copy()
    xp = x_coords.loc[plot_mask].to_numpy()
    yp = y_coords.loc[plot_mask].to_numpy()
    vp = prop.loc[plot_mask].to_numpy()
    ids = dfp["index"].astype(str).to_numpy()

    data_vmin = float(np.nanmin(vp))
    data_vmax = float(np.nanmax(vp))
    vmin = vmin_override if vmin_override is not None else data_vmin
    vmax = vmax_override if vmax_override is not None else data_vmax

    fig.add_trace(
        go.Scatter(
            x=xp,
            y=yp,
            mode="markers",
            marker=dict(
                colorscale=colorscale_name,
                color=vp,
                cmin=vmin,
                cmax=vmax,
                size=marker_size,
                symbol=marker_symbol,
                colorbar=dict(thickness=40),
            ),
            customdata=ids,
            hovertemplate="Point ID: %{customdata}<br>Value: %{marker.color:.3f}<extra></extra>",
        )
    )

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    if fpathim:
        pad_x = 0.05 * width
        pad_y = 0.05 * height
        fig.update_xaxes(range=[-pad_x, width + pad_x])
        fig.update_yaxes(range=[height + pad_y, -pad_y])
    else:
        x_min, x_max = float(np.nanmin(dfp["X [mm]"])), float(np.nanmax(dfp["X [mm]"]))
        y_min, y_max = float(np.nanmin(dfp["Y [mm]"])), float(np.nanmax(dfp["Y [mm]"]))
        span_x = x_max - x_min or 1.0
        span_y = y_max - y_min or 1.0
        pad_x = 0.05 * span_x
        pad_y = 0.05 * span_y
        fig.update_xaxes(range=[x_min - pad_x, x_max + pad_x])
        fig.update_yaxes(range=[y_min - pad_y, y_max + pad_y])
        fig.update_yaxes(scaleanchor="x", scaleratio=1)

    fig.update_layout(title=colName)
    remove_plot_grid(fig)
    show_plot_with_lasso_copy(fig, font_size=font_size)


def image_kmeans_overlay_gui(
    fpathim,
    df,
    colName,
    label_col,
    alignment,
    marker_size,
    marker_symbol,
    value_filter_mask,
    kmeans_palette_name="Plotly",
    font_size=12,
    dx_corr=0.0,
    dy_corr=0.0,
    rot_deg=0.0,
    scale_factor=1.0,
):
    df = df.copy()
    palette = get_qual_palette(kmeans_palette_name)

    if fpathim:
        im = Image.open(fpathim)
        width, height = im.size
        x_coords, y_coords = _compute_image_coords(
            df, width, height,
            alignment=alignment,
            dx=dx_corr, dy=dy_corr,
            rot_deg=rot_deg, scale=scale_factor
        )
        fig = px.imshow(im)
    else:
        x_coords = df["X [mm]"]
        y_coords = df["Y [mm]"]
        fig = go.Figure()
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    labels = pd.to_numeric(df[label_col], errors="coerce")
    plot_mask = value_filter_mask & labels.notna()

    if int(plot_mask.sum()) == 0:
        messagebox.showinfo("No points to plot", f"No points to plot for {colName} (k-means) after filters.")
        return

    dfp = df.loc[plot_mask].copy()
    xp = x_coords.loc[plot_mask].to_numpy()
    yp = y_coords.loc[plot_mask].to_numpy()
    lp = labels.loc[plot_mask].astype(int).to_numpy()
    ids = dfp["index"].astype(str).to_numpy()

    clusters = sorted(pd.unique(lp))
    for i, cl in enumerate(clusters):
        m = (lp == cl)
        fig.add_trace(
            go.Scatter(
                x=xp[m],
                y=yp[m],
                mode="markers",
                name=f"Cluster {cl}",
                marker=dict(size=marker_size, symbol=marker_symbol, color=palette[i % len(palette)]),
                customdata=ids[m],
                hovertemplate="Point ID: %{customdata}<br>Cluster: " + str(cl) + "<extra></extra>",
            )
        )

    fig.update_layout(title=f"{colName} - K-means clusters", legend_title="Cluster")
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    if fpathim:
        pad_x = 0.05 * width
        pad_y = 0.05 * height
        fig.update_xaxes(range=[-pad_x, width + pad_x])
        fig.update_yaxes(range=[height + pad_y, -pad_y])
    else:
        x_min, x_max = float(np.nanmin(dfp["X [mm]"])), float(np.nanmax(dfp["X [mm]"]))
        y_min, y_max = float(np.nanmin(dfp["Y [mm]"])), float(np.nanmax(dfp["Y [mm]"]))
        span_x = x_max - x_min or 1.0
        span_y = y_max - y_min or 1.0
        pad_x = 0.05 * span_x
        pad_y = 0.05 * span_y
        fig.update_xaxes(range=[x_min - pad_x, x_max + pad_x])
        fig.update_yaxes(range=[y_min - pad_y, y_max + pad_y])
        fig.update_yaxes(scaleanchor="x", scaleratio=1)

    remove_plot_grid(fig)
    show_plot_with_lasso_copy(fig, font_size=font_size)


def correct_xy_deviations(df, tol_factor=0.4):
    df = df.copy()

    for axis in ["X [mm]", "Y [mm]"]:
        if axis not in df.columns:
            continue

        vals = pd.to_numeric(df[axis], errors="coerce").values
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue

        unique_sorted = np.sort(np.unique(vals))
        if len(unique_sorted) < 2:
            continue

        diffs = np.diff(unique_sorted)
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            continue

        med = float(np.median(diffs))
        diffs2 = diffs[diffs >= 0.5 * med] if med > 0 else diffs
        if len(diffs2) == 0:
            diffs2 = diffs

        step = float(pd.Series(np.round(diffs2, 6)).mode().iloc[0])

        base = float(unique_sorted.min())
        tol = tol_factor * step

        snapped = []
        for v in pd.to_numeric(df[axis], errors="coerce").values:
            if np.isnan(v):
                snapped.append(v)
                continue
            idx = int(round((v - base) / step))
            v_sn = base + idx * step
            snapped.append(v_sn if abs(v_sn - v) <= tol else v)

        df[axis] = snapped

    return df


def _auto_decimals_for_step(step):
    try:
        step = float(step)
    except Exception:
        return 6
    if step <= 0:
        return 6
    return int(max(4, min(10, round(-np.log10(step) + 4))))


def infer_grid_step(values):
    s = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if s.empty:
        return None

    u = np.sort(np.unique(s.values))
    if len(u) < 2:
        return None

    diffs = np.diff(u)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return None

    med = float(np.median(diffs))
    diffs2 = diffs[diffs >= 0.5 * med] if med > 0 else diffs
    if len(diffs2) == 0:
        diffs2 = diffs

    decimals = _auto_decimals_for_step(float(np.median(diffs2)))
    rounded = np.round(diffs2, decimals)
    try:
        step = float(pd.Series(rounded).mode().iloc[0])
    except Exception:
        step = float(np.median(diffs2))

    return step if step > 0 else None


def bin_data(df_valid, bin_factor):
    if bin_factor <= 1:
        return df_valid.copy()

    df = df_valid.copy()
    if df.empty:
        return df

    df = correct_xy_deviations(df, tol_factor=0.49)

    step_x = infer_grid_step(df["X [mm]"])
    step_y = infer_grid_step(df["Y [mm]"])
    if not step_x or not step_y:
        return df

    x_num = pd.to_numeric(df["X [mm]"], errors="coerce")
    y_num = pd.to_numeric(df["Y [mm]"], errors="coerce")
    if x_num.isna().all() or y_num.isna().all():
        return df

    x0 = float(x_num.min())
    y0 = float(y_num.min())

    ix = np.rint((x_num - x0) / step_x).astype("Int64")
    iy = np.rint((y_num - y0) / step_y).astype("Int64")

    bx = (ix // int(bin_factor)).astype("Int64")
    by = (iy // int(bin_factor)).astype("Int64")

    df["_ix"] = ix
    df["_iy"] = iy
    df["_bx"] = bx
    df["_by"] = by

    def join_ids_unique(s):
        vals = [str(v) for v in s.dropna().astype(str).tolist()]
        seen = set()
        out = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return ",".join(out)

    out = (
        df.groupby(["_bx", "_by"], dropna=False)
        .agg({
            "Eᵣ [GPa]": "mean",
            "H [GPa]": "mean",
            "hdepth(nm)": "mean",
            "index": join_ids_unique,
        })
        .reset_index()
    )

    out["X [mm]"] = x0 + (out["_bx"].astype(float) * bin_factor + (bin_factor - 1) / 2.0) * step_x
    out["Y [mm]"] = y0 + (out["_by"].astype(float) * bin_factor + (bin_factor - 1) / 2.0) * step_y

    out["keep curve"] = True
    out["validity calibr"] = True
    out["exclude curve"] = False

    return out


def _load_summary_txt(path):
    df0 = pd.read_csv(path, sep="\t", skiprows=2, encoding="latin1")

    df0["index"] = df0["File"].apply(extract_point_id_from_file_string)
    if df0["index"].isna().any():
        bad = df0[df0["index"].isna()]["File"].head(10).tolist()
        raise ValueError(
            "Could not extract Point ID from some File strings. Expected pattern '_<digits> LC'. "
            "Examples:\n" + "\n".join(bad)
        )
    df0["index"] = df0["index"].astype(int)

    depth_col = "hc(nm)" if "hc(nm)" in df0.columns else "hmax(nm)"

    df = df0[["File", "index", depth_col, "X(mm)", "Y(mm)", "Er(GPa)", "H(GPa)"]].copy()
    df = df.rename(
        columns={
            depth_col: "hdepth(nm)",
            "Er(GPa)": "Eᵣ [GPa]",
            "H(GPa)": "H [GPa]",
            "X(mm)": "X [mm]",
            "Y(mm)": "Y [mm]",
        }
    )
    return df


def _load_summary_xlsx(path):
    df0 = pd.read_excel(path, engine="openpyxl")

    required = ["Point ID", "Er(GPa)", "H(GPa)", "hf(nm)", "X(mm)", "Y(mm)"]
    missing = [c for c in required if c not in df0.columns]
    if missing:
        raise ValueError("Missing required columns in Excel: " + ", ".join(missing))

    df = df0[required].copy()
    df = df.rename(
        columns={
            "Point ID": "index",
            "Er(GPa)": "Eᵣ [GPa]",
            "H(GPa)": "H [GPa]",
            "hf(nm)": "hdepth(nm)",
            "X(mm)": "X [mm]",
            "Y(mm)": "Y [mm]",
        }
    )

    df["index"] = pd.to_numeric(df["index"], errors="coerce")
    if df["index"].isna().any():
        bad = df[df["index"].isna()].head(10)
        raise ValueError(
            "Excel 'Point ID' contains non-numeric values. First problematic rows:\n"
            + bad.to_string(index=False)
        )

    df["index"] = df["index"].astype(int)
    df["File"] = ""
    return df


def load_data(summary_path, tipcalibr_range, ind_list, include_only_list, use_tipcalib=True):
    ext = os.path.splitext(summary_path)[1].lower()

    if ext == ".txt":
        df = _load_summary_txt(summary_path)
    elif ext in [".xlsx", ".xlsm", ".xls"]:
        df = _load_summary_xlsx(summary_path)
    else:
        raise ValueError("Unsupported summary file type. Please select a .txt or .xlsx file.")

    if use_tipcalib and tipcalibr_range is not None:
        hd = pd.to_numeric(df["hdepth(nm)"], errors="coerce")
        df["validity calibr"] = (hd > tipcalibr_range[0]) & (hd < tipcalibr_range[1])
    else:
        df["validity calibr"] = True

    exclude_mask = df["index"].isin(ind_list)
    if include_only_list:
        include_mask = df["index"].isin(include_only_list)
    else:
        include_mask = pd.Series(True, index=df.index)

    df["exclude curve"] = exclude_mask | (~include_mask)
    df["keep curve"] = (~df["exclude curve"]) & df["validity calibr"]

    df_unique, _ = enforce_unique_point_ids(df, policy="aggregate")

    exclude_mask_u = df_unique["index"].isin(ind_list)
    if include_only_list:
        include_mask_u = df_unique["index"].isin(include_only_list)
    else:
        include_mask_u = pd.Series(True, index=df_unique.index)

    df_unique["exclude curve"] = exclude_mask_u | (~include_mask_u)
    df_unique["keep curve"] = (~df_unique["exclude curve"]) & df_unique["validity calibr"]

    return df_unique


def point_id(filename):
    m = re.search(r"_([0-9]+)\s*LC", filename)
    if m:
        return int(m.group(1))

    matches = re.findall(r"\d{3,}", filename)
    if matches:
        for m2 in reversed(matches):
            if not re.match(r"(20\d{6}|\d{4})$", m2):
                return int(m2)
    return None


def read_curve_file(path):
    fname = os.path.basename(path)
    try:
        df0 = pd.read_csv(path, sep="\t", skiprows=3, encoding="latin1")
    except Exception as e:
        logger.warning("Could not read %s: %s", fname, e)
        return None

    if df0.empty:
        logger.warning("No data in %s", fname)
        return None

    depth_col = None
    load_col = None
    for col in df0.columns:
        col_low = col.lower()
        if "depth" in col_low and "(nm" in col_low:
            depth_col = col
        if "load" in col_low:
            load_col = col

    if depth_col is None or load_col is None:
        logger.warning("Depth/Load columns not found in %s", fname)
        return None

    df = df0[[depth_col, load_col]].copy()
    df[depth_col] = pd.to_numeric(df[depth_col], errors="coerce")
    df[load_col] = pd.to_numeric(df[load_col], errors="coerce")
    df = df.dropna()
    if df.empty:
        return None

    return df.rename(columns={depth_col: "Depth [nm]", load_col: "Load [µN]"})


def plot_curves_files(file_list, ind_list, include_only_list, font_size=12):
    dfs = {}
    for path in file_list:
        fname = os.path.basename(path)
        dfi = read_curve_file(path)
        if dfi is None:
            continue
        k = point_id(fname)
        if k is None:
            continue
        if k in ind_list:
            continue
        if include_only_list and k not in include_only_list:
            continue
        dfs[k] = dfi

    if not dfs:
        messagebox.showinfo("Info", "No curves to plot.")
        return

    fig = go.Figure()
    for k, dfi in dfs.items():
        fig.add_trace(
            go.Scatter(
                x=dfi["Depth [nm]"],
                y=dfi["Load [µN]"],
                name=str(k),
                customdata=np.full(len(dfi), k),
                hovertemplate="Point ID: %{customdata}<br>Depth: %{x:.3f}<br>Load: %{y:.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Indentation curves",
        xaxis_title="Depth [nm]",
        yaxis_title="Load [µN]",
        legend_title="Point ID",
        template="plotly_white",
    )
    style_standard_plot(fig, font_size)
    fig.show(config=PLOT_CONFIG)


def _relabel_kmeans_by_center(labels, centers_1d):
    centers_1d = np.asarray(centers_1d).reshape(-1)
    order = np.argsort(centers_1d)
    mapping = {int(old): int(new) for new, old in enumerate(order)}
    new_labels = np.array([mapping[int(l)] for l in labels], dtype=int)
    new_centers = centers_1d[order]
    return new_labels, new_centers, mapping


def make_elbow_and_silhouette(values_2d, prop_name, font_size=12, max_k_cap=10):
    n = len(values_2d)
    if n < 2:
        return []

    max_k = min(max_k_cap, n)
    results = []

    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, random_state=0, n_init="auto")
        labels = km.fit_predict(values_2d)
        inertia = float(km.inertia_)

        sil = None
        if k >= 2:
            unique_labels = np.unique(labels)
            if len(unique_labels) >= 2 and len(values_2d) > len(unique_labels):
                try:
                    sil = float(silhouette_score(values_2d, labels))
                except Exception:
                    sil = None

        results.append({"k": k, "inertia": inertia, "silhouette": sil})

    df_res = pd.DataFrame(results)

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=df_res["k"],
            y=df_res["inertia"],
            mode="lines+markers",
            name="Inertia",
            hovertemplate="k=%{x}<br>Inertia=%{y:.6f}<extra></extra>",
        )
    )
    fig1.update_layout(
        title=f"Elbow plot - {prop_name}",
        xaxis_title="k",
        yaxis_title="Inertia",
        template="plotly_white",
    )
    style_standard_plot(fig1, font_size)
    fig1.show(config=PLOT_CONFIG)

    df_sil = df_res[df_res["silhouette"].notna()].copy()
    if not df_sil.empty:
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=df_sil["k"],
                y=df_sil["silhouette"],
                mode="lines+markers",
                name="Silhouette score",
                hovertemplate="k=%{x}<br>Silhouette=%{y:.6f}<extra></extra>",
            )
        )
        fig2.update_layout(
            title=f"Silhouette scores - {prop_name}",
            xaxis_title="k",
            yaxis_title="Silhouette score",
            template="plotly_white",
        )
        style_standard_plot(fig2, font_size)
        fig2.show(config=PLOT_CONFIG)

    return results


def make_cluster_box_scatter_plot(tmp, col, k, palette, font_size=12):
    fig = go.Figure()

    for cluster_id in range(k):
        d = tmp[tmp["cluster_str"] == str(cluster_id)].copy()
        if d.empty:
            continue

        x_box = np.full(len(d), cluster_id, dtype=float)
        x_scatter = np.random.normal(loc=cluster_id, scale=0.05, size=len(d))

        fig.add_trace(
            go.Box(
                x=x_box,
                y=d[col],
                name=f"Cluster {cluster_id}",
                boxpoints=False,
                marker=dict(color=palette[cluster_id % len(palette)]),
                line=dict(color=palette[cluster_id % len(palette)]),
                fillcolor=palette[cluster_id % len(palette)],
                opacity=0.35,
                showlegend=False,
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=x_scatter,
                y=d[col],
                mode="markers",
                marker=dict(
                    size=6,
                    color=palette[cluster_id % len(palette)],
                    opacity=0.75,
                ),
                customdata=d.index.astype(str),
                name=f"Cluster {cluster_id}",
                showlegend=False,
                hovertemplate="Value: %{y:.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"K-means clustering (k={k}) for {col}",
        xaxis_title="Cluster",
        yaxis_title=col,
        template="plotly_white",
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(k)),
        ticktext=[str(i) for i in range(k)],
        range=[-0.5, k - 0.5] if k > 0 else None,
    )
    style_standard_plot(fig, font_size)
    fig.show(config=PLOT_CONFIG)


def run_kmeans_analysis(
    df,
    prop_cols,
    k,
    export_txt_path,
    do_export,
    overlay_config,
    value_filter_mask,
    kmeans_palette_name,
    font_size,
):
    export_rows = []
    diagnostics = []
    ran_any = False
    palette = get_qual_palette(kmeans_palette_name)

    for col in prop_cols:
        mask = value_filter_mask & df[col].notna()
        vals = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna().values.reshape(-1, 1)
        idx_mask = df.index[mask]

        if len(vals) < k:
            diagnostics.append({
                "property": col,
                "n_points": int(len(vals)),
                "selected_k": int(k),
                "silhouette_selected_k": None,
                "elbow": [],
                "ran": False,
                "reason": f"Not enough points for k={k}",
            })
            continue

        ran_any = True

        elbow_data = make_elbow_and_silhouette(vals, col, font_size=font_size, max_k_cap=10)

        km = KMeans(n_clusters=k, random_state=0, n_init="auto")
        raw_labels = km.fit_predict(vals)
        raw_centers = km.cluster_centers_.reshape(-1)

        labels, centers_sorted, _ = _relabel_kmeans_by_center(raw_labels, raw_centers)

        sil_selected = None
        if k >= 2:
            try:
                sil_selected = float(silhouette_score(vals, labels))
            except Exception:
                sil_selected = None

        diagnostics.append({
            "property": col,
            "n_points": int(len(vals)),
            "selected_k": int(k),
            "silhouette_selected_k": sil_selected,
            "cluster_centers": [float(x) for x in centers_sorted],
            "elbow": [dict(row) for row in elbow_data],
            "ran": True,
        })

        label_col = f"km_{col}"
        df.loc[idx_mask, label_col] = labels

        for cluster_id in range(k):
            cl_mask = mask.copy()
            cl_mask &= (pd.to_numeric(df[label_col], errors="coerce") == cluster_id)
            cl_vals = pd.to_numeric(df.loc[cl_mask, col], errors="coerce").dropna()
            if cl_vals.empty:
                continue

            export_rows.append(
                {
                    "Cluster": int(cluster_id),
                    "Property": "Er" if col == "Eᵣ [GPa]" else "H",
                    "min": float(cl_vals.min()),
                    "max": float(cl_vals.max()),
                    "std.dev": float(cl_vals.std()),
                    "mean": float(cl_vals.mean()),
                    "avg": float(cl_vals.mean()),
                }
            )

        tmp = df.loc[mask, [col, label_col]].copy()
        tmp[label_col] = pd.to_numeric(tmp[label_col], errors="coerce").astype(int)
        tmp["cluster_str"] = tmp[label_col].astype(str)

        make_cluster_box_scatter_plot(tmp, col, k, palette, font_size=font_size)

        fpathim = overlay_config.get("fpathim") if overlay_config else None
        alignment_code = overlay_config.get("alignment_code", 0) if overlay_config else 0
        marker_size = overlay_config.get("marker_size", 6) if overlay_config else 6
        marker_symbol = overlay_config.get("marker_symbol", "circle") if overlay_config else "circle"
        dx_corr = overlay_config.get("dx_corr", 0.0) if overlay_config else 0.0
        dy_corr = overlay_config.get("dy_corr", 0.0) if overlay_config else 0.0
        rot_deg = overlay_config.get("rot_deg", 0.0) if overlay_config else 0.0
        scale_factor = overlay_config.get("scale_factor", 1.0) if overlay_config else 1.0

        image_kmeans_overlay_gui(
            fpathim=fpathim,
            df=df.copy(),
            colName=col,
            label_col=label_col,
            alignment=alignment_code,
            marker_size=marker_size,
            marker_symbol=marker_symbol,
            value_filter_mask=value_filter_mask,
            kmeans_palette_name=kmeans_palette_name,
            font_size=font_size,
            dx_corr=dx_corr,
            dy_corr=dy_corr,
            rot_deg=rot_deg,
            scale_factor=scale_factor,
        )

    if do_export and export_txt_path:
        with open(export_txt_path, "w", encoding="utf-8") as f:
            f.write(f"K-means results (k = {k})\n")
            f.write("Clusters are relabeled by increasing cluster center (0 = lowest).\n\n")

            if not ran_any:
                f.write("No K-means run: not enough points after filters for the selected k.\n\n")

            if export_rows:
                df_export = pd.DataFrame(export_rows)
                for cluster_id in sorted(df_export["Cluster"].unique()):
                    f.write(f"Cluster {int(cluster_id)}\n")
                    sub = df_export[df_export["Cluster"] == cluster_id].sort_values("Property")
                    for _, r in sub.iterrows():
                        f.write(
                            f"{r['Property']}: "
                            f"min = {r['min']:.3f}, "
                            f"max = {r['max']:.3f}, "
                            f"std.dev = {r['std.dev']:.3f}, "
                            f"mean = {r['mean']:.3f}, "
                            f"avg = {r['avg']:.3f}\n"
                        )
                    f.write("\n")
            else:
                f.write("No cluster stats were produced.\n\n")

            f.write("Diagnostics\n")
            f.write("===========\n\n")
            for d in diagnostics:
                f.write(f"Property: {d['property']}\n")
                f.write(f"Points used: {d['n_points']}\n")
                f.write(f"Selected k: {d['selected_k']}\n")
                if not d.get("ran", False):
                    f.write(f"Status: skipped ({d.get('reason', 'unknown reason')})\n\n")
                    continue

                if d.get("cluster_centers") is not None:
                    f.write("Cluster centers: " + ", ".join(f"{x:.6f}" for x in d["cluster_centers"]) + "\n")

                sil_k = d.get("silhouette_selected_k")
                if sil_k is None:
                    f.write("Silhouette score at selected k: n/a\n")
                else:
                    f.write(f"Silhouette score at selected k: {sil_k:.6f}\n")

                f.write("Elbow / silhouette table:\n")
                for row in d.get("elbow", []):
                    sil = row["silhouette"]
                    sil_txt = "n/a" if sil is None else f"{sil:.6f}"
                    f.write(f"  k={row['k']}: inertia={row['inertia']:.6f}, silhouette={sil_txt}\n")
                f.write("\n")


class OverlayGUI:
    def __init__(self, master):
        self.master = master
        master.title("IndentAtlas - Nanoindentation Map Overlay")

        self.txt_path = None
        self.img_path = None
        self.curve_files = []

        self.alignment_var = StringVar(value="bottom-left")
        self.marker_size_var = StringVar(value="6")
        self.font_size_var = StringVar(value="12")

        self.E_min_var = StringVar(value="")
        self.E_max_var = StringVar(value="")
        self.H_min_var = StringVar(value="")
        self.H_max_var = StringVar(value="")

        self.exclude_var = StringVar(value="")
        self.include_only_var = StringVar(value="")

        self.shape_var = StringVar(value="circle")
        self.colorscale_var = StringVar(value="Viridis")
        self.kmeans_colorscale_var = StringVar(value="Plotly")

        self.calib_min_var = StringVar(value="4")
        self.calib_max_var = StringVar(value="220")

        self.kmeans_k_var = StringVar(value="2")
        self.outlier_std_var = StringVar(value="2")

        self.use_tipcalib_var = IntVar(value=0)

        self.bin_factor_var = StringVar(value="1")

        self.add_dx_var = StringVar(value="0")
        self.add_dy_var = StringVar(value="0")
        self.add_rot_var = StringVar(value="0")
        self.add_scale_var = StringVar(value="1.0")

        self.export_kmeans_var = IntVar(value=0)

        row = 0

        tk.Button(master, text="Select summary data file", command=self.select_txt).grid(
            row=row, column=0, padx=5, pady=5, sticky="w"
        )
        self.txt_label = tk.Label(master, text="No file selected", width=60, anchor="w")
        self.txt_label.grid(row=row, column=1, columnspan=7, sticky="w")
        row += 1

        tk.Button(master, text="Select image", command=self.select_img).grid(
            row=row, column=0, padx=5, pady=5, sticky="w"
        )
        self.img_label = tk.Label(master, text="No image selected (white background)", width=60, anchor="w")
        self.img_label.grid(row=row, column=1, columnspan=7, sticky="w")
        row += 1

        tk.Label(master, text="Alignment (data vs image)").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.OptionMenu(master, self.alignment_var, "center", "top-left", "top-right", "bottom-left", "bottom-right").grid(
            row=row, column=1, sticky="w"
        )
        row += 1

        tk.Label(master, text="X(px)").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.add_dx_var, width=7).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="Y(px)").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.add_dy_var, width=7).grid(row=row, column=3, sticky="w")
        tk.Label(master, text="Rotation (deg)").grid(row=row, column=4, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.add_rot_var, width=7).grid(row=row, column=5, sticky="w")
        tk.Label(master, text="Scale").grid(row=row, column=6, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.add_scale_var, width=7).grid(row=row, column=7, sticky="w")
        row += 1

        tk.Button(master, text="Select curve files", command=self.select_curve_files).grid(
            row=row, column=0, padx=5, pady=5, sticky="w"
        )
        self.curves_label = tk.Label(master, text="No curve files selected", width=60, anchor="w")
        self.curves_label.grid(row=row, column=1, columnspan=7, sticky="w")
        row += 1

        tk.Label(master, text="Exclude point IDs").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.exclude_var, width=40).grid(
            row=row, column=1, columnspan=4, padx=5, pady=5, sticky="w"
        )
        row += 1

        tk.Label(master, text="Exclude point IDs except").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.include_only_var, width=40).grid(
            row=row, column=1, columnspan=4, padx=5, pady=5, sticky="w"
        )
        row += 1

        tk.Checkbutton(master, text="Tip calibration range (nm)", variable=self.use_tipcalib_var).grid(
            row=row, column=0, padx=5, pady=5, sticky="w"
        )
        tk.Entry(master, textvariable=self.calib_min_var, width=10).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="to").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.calib_max_var, width=10).grid(row=row, column=3, sticky="w")
        row += 1

        tk.Label(master, text="Font size").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.font_size_var, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        tk.Label(master, text="Bin factor").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.bin_factor_var, width=10).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="(1 = none, 2 = 2x2, ...)").grid(row=row, column=2, columnspan=4, padx=5, pady=5, sticky="w")
        row += 1

        tk.Label(master, text="Marker size").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.marker_size_var, width=10).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="Marker shape").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.OptionMenu(master, self.shape_var, "circle", "square", "triangle up", "triangle down", "cross").grid(
            row=row, column=3, sticky="w"
        )
        row += 1

        tk.Label(master, text="Color scale").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.OptionMenu(master, self.colorscale_var, *get_continuous_colorscales()).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="K-means palette").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.OptionMenu(
            master,
            self.kmeans_colorscale_var,
            "Plotly", "D3", "G10", "T10", "Alphabet", "Dark24", "Set3", "Pastel", "Bold", "Prism", "Safe",
        ).grid(row=row, column=3, sticky="w")
        row += 1

        tk.Label(master, text="Eᵣ min").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.E_min_var, width=10).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="Eᵣ max").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.E_max_var, width=10).grid(row=row, column=3, sticky="w")
        row += 1

        tk.Label(master, text="H min").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.H_min_var, width=10).grid(row=row, column=1, sticky="w")
        tk.Label(master, text="H max").grid(row=row, column=2, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.H_max_var, width=10).grid(row=row, column=3, sticky="w")
        row += 1

        tk.Label(master, text="K-means k").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.kmeans_k_var, width=5).grid(row=row, column=1, sticky="w")
        tk.Checkbutton(master, text="Export k-means (txt)", variable=self.export_kmeans_var).grid(
            row=row, column=2, columnspan=3, padx=5, pady=5, sticky="w"
        )
        row += 1

        tk.Label(master, text="Outlier threshold (X * std)").grid(row=row, column=0, padx=5, pady=5, sticky="w")
        tk.Entry(master, textvariable=self.outlier_std_var, width=5).grid(row=row, column=1, sticky="w")
        row += 1

        tk.Button(master, text="Export simple stats", command=self.run_export_stats, bg="lightgrey").grid(
            row=row, column=0, padx=5, pady=5, sticky="we"
        )
        tk.Button(master, text="Export clean data", command=self.run_export_clean_data, bg="lightgrey").grid(
            row=row, column=1, padx=5, pady=5, sticky="we"
        )
        tk.Button(master, text="Export log", command=self.run_export_log, bg="lightgrey").grid(
            row=row, column=2, padx=5, pady=5, sticky="we"
        )
        tk.Button(master, text="Plot datapoints", command=self.run_plot_datapoints, bg="orange").grid(
            row=row, column=3, padx=5, pady=5, sticky="we"
        )
        tk.Button(master, text="Run k-means", command=self.run_kmeans_button, bg="lightpink").grid(
            row=row, column=4, padx=5, pady=5, sticky="we"
        )
        row += 1

        tk.Button(master, text="Plot curves", command=self.run_plot_curves, bg="lightblue").grid(
            row=row, column=0, pady=10, padx=5, sticky="we"
        )
        tk.Button(master, text="Run maps (no image)", command=self.run_overlays_no_image, bg="lightyellow").grid(
            row=row, column=1, pady=10, padx=5, sticky="we"
        )
        tk.Button(master, text="Run maps (with image)", command=self.run_overlays, bg="lightgreen").grid(
            row=row, column=2, columnspan=2, pady=10, padx=5, sticky="we"
        )

    def parse_exclude_ids(self):
        text = self.exclude_var.get().strip()
        if text == "":
            return []
        return parse_id_list_with_ranges(text)

    def parse_include_only_ids(self):
        text = self.include_only_var.get().strip()
        if text == "":
            return []
        return parse_id_list_with_ranges(text)

    def get_alignment_code(self):
        m = {"center": 0, "top-left": 1, "top-right": 2, "bottom-left": 3, "bottom-right": 4}
        return m.get(self.alignment_var.get(), 0)

    def get_marker_symbol(self):
        s = self.shape_var.get()
        return {
            "circle": "circle",
            "square": "square",
            "triangle up": "triangle-up",
            "triangle down": "triangle-down",
            "cross": "cross",
        }.get(s, "circle")

    def _get_font_size(self):
        try:
            fs = int(float(self.font_size_var.get()))
            return fs if fs > 0 else 12
        except (TypeError, ValueError):
            return 12

    def _prepare_df(self):
        if self.txt_path is None:
            raise RuntimeError("Select a summary .txt or .xlsx file first.")

        ind_list = self.parse_exclude_ids()
        include_only_list = self.parse_include_only_ids()
        use_tip = (self.use_tipcalib_var.get() == 1)

        tip_range = None
        if use_tip:
            tip_range = [float(self.calib_min_var.get()), float(self.calib_max_var.get())]

        df = load_data(
            self.txt_path,
            tip_range,
            ind_list,
            include_only_list,
            use_tipcalib=use_tip
        )

        try:
            bin_factor = int(float(self.bin_factor_var.get()))
        except (TypeError, ValueError):
            bin_factor = 1
        if bin_factor < 1:
            bin_factor = 1

        df_keep = df[df["keep curve"]].copy()
        df_binned = bin_data(df_keep, bin_factor) if not df_keep.empty else df_keep.copy()
        return df, df_binned

    def _get_value_limits(self):
        E_min = _parse_optional_float(self.E_min_var.get())
        E_max = _parse_optional_float(self.E_max_var.get())
        H_min = _parse_optional_float(self.H_min_var.get())
        H_max = _parse_optional_float(self.H_max_var.get())
        return E_min, E_max, H_min, H_max

    def _safe_file_size(self, path):
        if not path or not os.path.isfile(path):
            return None
        try:
            return os.path.getsize(path)
        except Exception:
            return None

    def _alignment_text(self):
        return self.alignment_var.get()

    def _build_log_text(self):
        lines = []
        lines.append("IndentAtlas - Export log")
        lines.append("=" * 80)
        lines.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        lines.append("FILE INPUTS")
        lines.append("-" * 80)
        lines.append(f"Summary file: {self.txt_path if self.txt_path else 'None'}")
        sf_size = self._safe_file_size(self.txt_path)
        lines.append(f"Summary file size (bytes): {sf_size if sf_size is not None else 'n/a'}")
        lines.append(f"Image file: {self.img_path if self.img_path else 'None'}")
        img_size = self._safe_file_size(self.img_path)
        lines.append(f"Image file size (bytes): {img_size if img_size is not None else 'n/a'}")
        lines.append(f"Curve files count: {len(self.curve_files)}")
        if self.curve_files:
            for i, p in enumerate(self.curve_files, start=1):
                lines.append(f"  {i}. {p}")
        lines.append("")

        lines.append("GUI SELECTIONS")
        lines.append("-" * 80)
        lines.append(f"Alignment: {self._alignment_text()} (code={self.get_alignment_code()})")
        lines.append(f"X correction (px): {self.add_dx_var.get()}")
        lines.append(f"Y correction (px): {self.add_dy_var.get()}")
        lines.append(f"Rotation (deg): {self.add_rot_var.get()}")
        lines.append(f"Scale: {self.add_scale_var.get()}")
        lines.append(f"Exclude point IDs: {self.exclude_var.get() if self.exclude_var.get().strip() else 'None'}")
        lines.append(f"Exclude point IDs except: {self.include_only_var.get() if self.include_only_var.get().strip() else 'None'}")
        lines.append(f"Tip calibration enabled: {'Yes' if self.use_tipcalib_var.get() == 1 else 'No'}")
        lines.append(f"Tip calibration min (nm): {self.calib_min_var.get()}")
        lines.append(f"Tip calibration max (nm): {self.calib_max_var.get()}")
        lines.append(f"Font size: {self.font_size_var.get()}")
        lines.append(f"Bin factor: {self.bin_factor_var.get()}")
        lines.append(f"Marker size: {self.marker_size_var.get()}")
        lines.append(f"Marker shape: {self.shape_var.get()}")
        lines.append(f"Color scale: {self.colorscale_var.get()}")
        lines.append(f"K-means palette: {self.kmeans_colorscale_var.get()}")
        lines.append(f"Eᵣ min: {self.E_min_var.get() if self.E_min_var.get().strip() else 'None'}")
        lines.append(f"Eᵣ max: {self.E_max_var.get() if self.E_max_var.get().strip() else 'None'}")
        lines.append(f"H min: {self.H_min_var.get() if self.H_min_var.get().strip() else 'None'}")
        lines.append(f"H max: {self.H_max_var.get() if self.H_max_var.get().strip() else 'None'}")
        lines.append(f"K-means k: {self.kmeans_k_var.get()}")
        lines.append(f"Export k-means (txt): {'Yes' if self.export_kmeans_var.get() == 1 else 'No'}")
        lines.append(f"Outlier threshold (X * std): {self.outlier_std_var.get()}")
        lines.append("")

        try:
            df_raw, df_binned = self._prepare_df()
            E_min, E_max, H_min, H_max = self._get_value_limits()
            value_mask = apply_value_filters(df_binned, E_min, E_max, H_min, H_max)

            lines.append("DATA SUMMARY")
            lines.append("-" * 80)
            lines.append(f"Raw rows after load/unique-ID handling: {len(df_raw)}")
            lines.append(f"Rows marked keep curve in raw data: {int(df_raw['keep curve'].sum()) if 'keep curve' in df_raw.columns else 'n/a'}")
            lines.append(f"Rows after binning (or no-binning): {len(df_binned)}")
            lines.append(f"Rows remaining after value filters: {int(value_mask.sum())}")
            lines.append("")

            lines.append("DATA PLOT SECTIONS")
            lines.append("-" * 80)

            lines.append("1. Eᵣ [GPa]")
            sE = pd.to_numeric(df_binned.loc[value_mask, "Eᵣ [GPa]"], errors="coerce").dropna()
            lines.append(f"   Count: {int(sE.count())}")
            if not sE.empty:
                lines.append(f"   Min: {sE.min():.6f}")
                lines.append(f"   Max: {sE.max():.6f}")
                lines.append(f"   Mean: {sE.mean():.6f}")
                lines.append(f"   Std: {sE.std():.6f}")
            else:
                lines.append("   No valid data")

            lines.append("2. H [GPa]")
            sH = pd.to_numeric(df_binned.loc[value_mask, "H [GPa]"], errors="coerce").dropna()
            lines.append(f"   Count: {int(sH.count())}")
            if not sH.empty:
                lines.append(f"   Min: {sH.min():.6f}")
                lines.append(f"   Max: {sH.max():.6f}")
                lines.append(f"   Mean: {sH.mean():.6f}")
                lines.append(f"   Std: {sH.std():.6f}")
            else:
                lines.append("   No valid data")

            lines.append("3. hf/hc (nm)")
            sh = pd.to_numeric(df_binned.loc[value_mask, "hdepth(nm)"], errors="coerce").dropna()
            lines.append(f"   Count: {int(sh.count())}")
            if not sh.empty:
                lines.append(f"   Min: {sh.min():.6f}")
                lines.append(f"   Max: {sh.max():.6f}")
                lines.append(f"   Mean: {sh.mean():.6f}")
                lines.append(f"   Std: {sh.std():.6f}")
            else:
                lines.append("   No valid data")
            lines.append("")

        except Exception as e:
            lines.append("DATA SUMMARY")
            lines.append("-" * 80)
            lines.append(f"Could not prepare data at export time: {e}")
            lines.append("")

        return "\n".join(lines)

    def select_txt(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Summary files", "*.txt *.xlsx *.xlsm *.xls"),
                ("Text files", "*.txt"),
                ("Excel files", "*.xlsx *.xlsm *.xls"),
                ("All files", "*.*"),
            ]
        )
        if path:
            self.txt_path = path
            self.txt_label.config(text=path)

    def select_img(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All files", "*.*")]
        )
        if path:
            self.img_path = path
            self.img_label.config(text=path)

    def select_curve_files(self):
        files = filedialog.askopenfilenames(filetypes=[("Curve files", "*.txt"), ("All files", "*.*")])
        if files:
            self.curve_files = list(files)
            self.curves_label.config(text=f"{len(self.curve_files)} files selected")

    def run_export_log(self):
        try:
            txt = self._build_log_text()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save export log TXT",
        )
        if not save_path:
            return

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(txt)
            messagebox.showinfo("Done", "Export log saved.")
        except Exception as e:
            messagebox.showerror("Error", f"Could not save export log:\n{e}")

    def run_export_stats(self):
        try:
            _, dfb = self._prepare_df()
            E_min, E_max, H_min, H_max = self._get_value_limits()
            mask = apply_value_filters(dfb, E_min, E_max, H_min, H_max)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        save_stats = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save simple stats TXT",
        )
        if not save_stats:
            return

        total_pts = len(dfb)
        valid_pts = int(mask.sum())
        removed_pts = total_pts - valid_pts

        with open(save_stats, "w", encoding="utf-8") as f:
            f.write("Statistics on valid points (keep curve == True)\n\n")
            f.write(f"Total points      = {total_pts}\n")
            f.write(f"Valid points      = {valid_pts}\n")
            f.write(f"Removed points    = {removed_pts}\n\n")

            s_h = pd.to_numeric(dfb.loc[mask, "hdepth(nm)"], errors="coerce").dropna()
            f.write("hc/hf (nm)\n")
            if s_h.empty:
                f.write("N   = 0\nmin = \nmax = \nmean= \nstd = \n\n\n")
            else:
                f.write(f"N   = {int(s_h.count())}\n")
                f.write(f"min = {s_h.min():.3f}\n")
                f.write(f"max = {s_h.max():.3f}\n")
                f.write(f"mean= {s_h.mean():.3f}\n")
                f.write(f"std = {s_h.std():.3f}\n\n\n")

            s_E = pd.to_numeric(dfb.loc[mask, "Eᵣ [GPa]"], errors="coerce").dropna()
            f.write("Er(GPa)\n")
            if s_E.empty:
                f.write("N   = 0\nmin = \nmax = \nmean= \nstd = \n\n\n")
            else:
                f.write(f"N   = {int(s_E.count())}\n")
                f.write(f"min = {s_E.min():.3f}\n")
                f.write(f"max = {s_E.max():.3f}\n")
                f.write(f"mean= {s_E.mean():.3f}\n")
                f.write(f"std = {s_E.std():.3f}\n\n\n")

            s_H = pd.to_numeric(dfb.loc[mask, "H [GPa]"], errors="coerce").dropna()
            f.write("H(GPa)\n")
            if s_H.empty:
                f.write("N   = 0\nmin = \nmax = \nmean= \nstd = \n\n")
            else:
                f.write(f"N   = {int(s_H.count())}\n")
                f.write(f"min = {s_H.min():.3f}\n")
                f.write(f"max = {s_H.max():.3f}\n")
                f.write(f"mean= {s_H.mean():.3f}\n")
                f.write(f"std = {s_H.std():.3f}\n\n")

    def run_export_clean_data(self):
        try:
            _, dfb = self._prepare_df()
            E_min, E_max, H_min, H_max = self._get_value_limits()
            mask = apply_value_filters(dfb, E_min, E_max, H_min, H_max)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
    
        dfc = dfb[mask].copy()
        if dfc.empty:
            messagebox.showinfo("Info", "No valid points to export (after filters).")
            return
    
        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")],
            title="Save clean data Excel",
        )
        if not save_path:
            return
    
        out = pd.DataFrame(
            {
                "Point ID": pd.to_numeric(dfc["index"], errors="coerce").astype("Int64"),
                "Er(GPa)": pd.to_numeric(dfc["Eᵣ [GPa]"], errors="coerce"),
                "H(GPa)": pd.to_numeric(dfc["H [GPa]"], errors="coerce"),
                "hf(nm)": pd.to_numeric(dfc["hdepth(nm)"], errors="coerce"),
                "X(mm)": pd.to_numeric(dfc["X [mm]"], errors="coerce"),
                "Y(mm)": pd.to_numeric(dfc["Y [mm]"], errors="coerce"),
            }
        )
    
        try:
            out.to_excel(save_path, index=False, engine="openpyxl")
            messagebox.showinfo("Done", "Clean data exported as Excel.")
        except Exception as e:
            messagebox.showerror("Error", f"Could not save Excel file:\n{e}")
            

    def run_plot_datapoints(self):
        try:
            _, dfb = self._prepare_df()
            fs = self._get_font_size()
            E_min, E_max, H_min, H_max = self._get_value_limits()
            mask = apply_value_filters(dfb, E_min, E_max, H_min, H_max)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        dfv = dfb[mask].copy()
        if dfv.empty:
            messagebox.showinfo("Info", "No valid points to visualize (after filters).")
            return

        try:
            mult = float(self.outlier_std_var.get())
        except ValueError:
            messagebox.showerror("Error", "Outlier threshold must be a number.")
            return

        props = [("Eᵣ [GPa]", "Eᵣ [GPa]"), ("H [GPa]", "H [GPa]"), ("hf/hc (nm)", "hdepth(nm)")]

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("", "", ""),
            horizontal_spacing=0.22
        )

        for j, (label_txt, col) in enumerate(props, start=1):
            s = pd.to_numeric(dfv[col], errors="coerce")
            ids = dfv["index"]
            ok = s.notna()
            s = s[ok]
            ids = ids[ok]
            if s.empty:
                continue

            mean_val = s.mean()
            std_val = s.std()
            lower = mean_val - mult * std_val
            upper = mean_val + mult * std_val
            is_out = (s < lower) | (s > upper)

            vals_in = s[~is_out]
            ids_in = ids[~is_out]
            vals_out = s[is_out]
            ids_out = ids[is_out]

            jitter_in = np.random.uniform(-0.2, 0.2, size=len(vals_in))
            jitter_out = np.random.uniform(-0.2, 0.2, size=len(vals_out))

            fig.add_trace(
                go.Scatter(
                    x=jitter_in,
                    y=vals_in,
                    mode="markers",
                    name="Inliers",
                    marker=dict(size=6),
                    showlegend=(j == 1),
                    customdata=ids_in,
                    hovertemplate="Point ID: %{customdata}<br>Value: %{y:.3f}<extra></extra>",
                ),
                row=1,
                col=j,
            )

            if len(vals_out) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=jitter_out,
                        y=vals_out,
                        mode="markers",
                        name="Outliers",
                        marker=dict(size=8, symbol="x"),
                        showlegend=(j == 1),
                        customdata=ids_out,
                        hovertemplate="Point ID: %{customdata}<br>Value: %{y:.3f}<extra></extra>",
                    ),
                    row=1,
                    col=j,
                )

            fig.update_xaxes(showticklabels=False, row=1, col=j)
            fig.update_yaxes(
                title_text=label_txt,
                title_standoff=28,
                automargin=True,
                row=1,
                col=j
            )

        fig.update_layout(
            title=f"Datapoints (mean ± {mult}·std, outliers highlighted)",
            margin=dict(l=90, r=40, t=90, b=60)
        )

        style_standard_plot(fig, fs)
        fig.show(config=PLOT_CONFIG)
    

    def run_kmeans_button(self):
        try:
            _, dfb = self._prepare_df()
            fs = self._get_font_size()

            k = int(self.kmeans_k_var.get())
            if k <= 0:
                raise ValueError

            marker_size = int(self.marker_size_var.get())
        except ValueError:
            messagebox.showerror("Error", "k must be a positive integer and marker size must be an integer.")
            return
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        E_min, E_max, H_min, H_max = self._get_value_limits()
        value_mask = apply_value_filters(dfb, E_min, E_max, H_min, H_max)

        marker_symbol = self.get_marker_symbol()
        alignment_code = self.get_alignment_code()
        kmeans_palette_name = self.kmeans_colorscale_var.get()

        try:
            dx_corr = float(self.add_dx_var.get())
            dy_corr = float(self.add_dy_var.get())
            rot_deg = float(self.add_rot_var.get())
            scale_factor = float(self.add_scale_var.get())
        except ValueError:
            messagebox.showerror("Error", "Alignment corrections and scale must be numbers.")
            return

        overlay_config = {
            "fpathim": self.img_path,
            "alignment_code": alignment_code,
            "marker_size": marker_size,
            "marker_symbol": marker_symbol,
            "dx_corr": dx_corr,
            "dy_corr": dy_corr,
            "rot_deg": rot_deg,
            "scale_factor": scale_factor,
        }

        do_export = (self.export_kmeans_var.get() == 1)
        export_path = None
        if do_export:
            export_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                title="Save K-means data TXT",
            )
            if not export_path:
                do_export = False
                export_path = None

        run_kmeans_analysis(
            dfb.copy(),
            ["Eᵣ [GPa]", "H [GPa]"],
            k,
            export_path,
            do_export,
            overlay_config,
            value_mask,
            kmeans_palette_name,
            fs,
        )

    def _run_overlays_core(self, use_image):
        try:
            _, dfb = self._prepare_df()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        fs = self._get_font_size()

        try:
            marker_size = int(self.marker_size_var.get())
        except ValueError:
            messagebox.showerror("Error", "Marker size must be an integer.")
            return

        vmins = {
            "Eᵣ [GPa]": _parse_optional_float(self.E_min_var.get()),
            "H [GPa]": _parse_optional_float(self.H_min_var.get()),
        }
        vmaxs = {
            "Eᵣ [GPa]": _parse_optional_float(self.E_max_var.get()),
            "H [GPa]": _parse_optional_float(self.H_max_var.get()),
        }

        value_mask = apply_value_filters(
            dfb,
            vmins["Eᵣ [GPa]"], vmaxs["Eᵣ [GPa]"],
            vmins["H [GPa]"], vmaxs["H [GPa]"],
        )

        marker_symbol = self.get_marker_symbol()
        colorscale = self.colorscale_var.get()
        alignment_code = self.get_alignment_code()

        try:
            dx_corr = float(self.add_dx_var.get())
            dy_corr = float(self.add_dy_var.get())
            rot_deg = float(self.add_rot_var.get())
            scale_factor = float(self.add_scale_var.get())
        except ValueError:
            messagebox.showerror("Error", "Alignment corrections and scale must be numbers.")
            return

        fpathim = self.img_path if use_image else None

        for col in ["Eᵣ [GPa]", "H [GPa]"]:
            image_scatplot_overlay_gui(
                fpathim=fpathim,
                df=dfb.copy(),
                colName=col,
                alignment=alignment_code,
                marker_size=marker_size,
                marker_symbol=marker_symbol,
                colorscale_name=colorscale,
                vmin_override=vmins[col],
                vmax_override=vmaxs[col],
                value_filter_mask=value_mask,
                font_size=fs,
                dx_corr=dx_corr,
                dy_corr=dy_corr,
                rot_deg=rot_deg,
                scale_factor=scale_factor,
            )

    def run_overlays(self):
        self._run_overlays_core(use_image=True)

    def run_overlays_no_image(self):
        self._run_overlays_core(use_image=False)

    def run_plot_curves(self):
        if not self.curve_files:
            messagebox.showerror("Error", "Select at least one curve file first.")
            return
        try:
            ind_list = self.parse_exclude_ids()
            include_only_list = self.parse_include_only_ids()
            fs = self._get_font_size()
            plot_curves_files(self.curve_files, ind_list, include_only_list, font_size=fs)
        except Exception as e:
            messagebox.showerror("Error plotting curves", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = OverlayGUI(root)
    root.mainloop()
