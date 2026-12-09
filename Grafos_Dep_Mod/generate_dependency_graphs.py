#!/usr/bin/env python3
"""Generación de los 3 grafos de dependencias de datos y tareas del simulador Hipatia.

Extraído estrictamente del código fuente real del repositorio:
  - modules/hipatia_view/, modules/hipatia_rad/, modules/hipatia_thermal/
  - practice/student/execution.py
  - practice/student/1_Secuencial_Cpp/src/{view_kernel,rad_kernel,thermal_kernel}.cpp

Guarda las tres figuras PNG a 300 DPI en:
  - benchmarks/plots/
  - Grafos_Dep_Mod/
"""

from __future__ import annotations

from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
PLOTS_DIR = REPO_ROOT / "benchmarks" / "plots"
GRAFOS_DIR = REPO_ROOT / "Grafos_Dep_Mod"

# Paleta semántica HPC para diferenciación visual de nodos, regiones y aristas
PALETTE = {
    "input": {
        "fill": "#EBF4FC",
        "edge": "#1F618D",
        "header": "#1F618D",
        "text": "#102A43",
    },
    "process": {
        "fill": "#F8FAFC",
        "edge": "#2C3E50",
        "header": "#2C3E50",
        "text": "#1E293B",
    },
    "parallel": {
        "fill": "#E9F8F0",
        "edge": "#1E8449",
        "header": "#1E8449",
        "text": "#0E4B27",
    },
    "sequential": {
        "fill": "#FDEDEC",
        "edge": "#C0392B",
        "header": "#C0392B",
        "text": "#5B140E",
    },
    "solver_box": {
        "fill": "#FFF8F6",
        "edge": "#D35400",
        "header": "#D35400",
        "text": "#5B2C06",
    },
    "output": {
        "fill": "#FEF6E6",
        "edge": "#B9770E",
        "header": "#B9770E",
        "text": "#4A2F04",
    },
}

ARROW_COLORS = {
    "data": ("#34495E", "#FFFFFF", "#5D6D7E"),
    "parallel": ("#1E8449", "#F2FCF6", "#1E8449"),
    "sequential": ("#C0392B", "#FFF5F5", "#C0392B"),
}


def setup_canvas(title: str, subtitle: str) -> tuple[plt.Figure, plt.Axes]:
    """Crea un lienzo normalizado 100x68 con cabecera y leyenda cromática."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "mathtext.fontset": "dejavusans",
    })
    fig, ax = plt.subplots(figsize=(17.5, 11.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    # Cabecera superior
    header_bg = FancyBboxPatch(
        (1.2, 62.8), 97.6, 4.4,
        boxstyle="round,pad=0.2,rounding_size=0.6",
        facecolor="#162436", edgecolor="#162436", linewidth=1.2, zorder=2
    )
    ax.add_patch(header_bg)
    ax.text(
        50.0, 65.7, title,
        ha="center", va="center", fontsize=13.2, fontweight="bold",
        color="#FFFFFF", zorder=3
    )
    ax.text(
        50.0, 63.8, subtitle,
        ha="center", va="center", fontsize=9.3,
        color="#CBD5E1", zorder=3
    )

    # Barra de leyenda semántica (5 categorías exigidas)
    legend_bg = FancyBboxPatch(
        (1.2, 59.4), 97.6, 2.5,
        boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.9, zorder=2
    )
    ax.add_patch(legend_bg)

    items = [
        ("input", "Entradas (datos / parámetros)", False),
        ("process", "Etapa de cálculo (función / ecuación)", False),
        ("parallel", "Región paralelizable (indep.)", True),
        ("sequential", "Dependencia crítica secuencial", False),
        ("output", "Salidas del submodelo", False),
    ]
    xs = [2.2, 21.4, 45.2, 64.6, 84.8]
    for (key, label, dashed), lx in zip(items, xs):
        st = PALETTE[key]
        ls = "--" if dashed else "-"
        sw = FancyBboxPatch(
            (lx, 60.05), 1.65, 1.2,
            boxstyle="round,pad=0.05,rounding_size=0.2",
            facecolor=st["fill"], edgecolor=st["header"],
            linewidth=1.5, linestyle=ls, zorder=3
        )
        ax.add_patch(sw)
        ax.text(
            lx + 2.05, 60.65, label,
            ha="left", va="center", fontsize=7.8, fontweight="bold",
            color="#1E293B", zorder=3
        )

    return fig, ax


def draw_region(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    badge_text: str,
    kind: str = "parallel",
    linestyle: str = "--",
    zorder: int = 1,
    badge_align: str = "left",
) -> None:
    """Dibuja un contenedor de región paralelizable o bucle secuencial con etiqueta superior."""
    st = PALETTE[kind]
    lw = 2.2 if kind == "sequential" else 1.9
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor=st["fill"], edgecolor=st["edge"],
        linewidth=lw, linestyle=linestyle, alpha=0.88, zorder=zorder
    )
    ax.add_patch(box)

    if badge_align == "left":
        bx, ha = x + 0.9, "left"
    elif badge_align == "right":
        bx, ha = x + w - 0.9, "right"
    else:
        bx, ha = x + w / 2.0, "center"
    ax.text(
        bx, y + h - 0.55, f"  {badge_text}  ",
        ha=ha, va="top", fontsize=8.1, fontweight="bold",
        color="#FFFFFF",
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.35",
            facecolor=st["header"], edgecolor=st["edge"], linewidth=1.0
        ),
        zorder=zorder + 2
    )


def draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    lines: list[str],
    kind: str = "process",
    fontsize: float = 8.1,
    header_fontsize: float = 8.7,
    zorder: int = 5,
) -> None:
    """Dibuja un nodo con sombra ligera, banda de título coloreada y líneas de contenido."""
    st = PALETTE[kind]
    header_h = min(1.85, max(1.5, h * 0.22))

    # Sombra sutil
    shadow = FancyBboxPatch(
        (x + 0.18, y - 0.18), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.55",
        facecolor="#94A3B8", edgecolor="none", alpha=0.25, zorder=zorder - 1
    )
    ax.add_patch(shadow)

    # Cuerpo principal
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.55",
        facecolor=st["fill"], edgecolor=st["edge"],
        linewidth=1.45, zorder=zorder
    )
    ax.add_patch(card)

    # Banda superior de cabecera
    hdr = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.08,rounding_size=0.45",
        facecolor=st["header"], edgecolor=st["edge"],
        linewidth=1.1, zorder=zorder + 1
    )
    ax.add_patch(hdr)

    ax.text(
        x + w / 2.0, y + h - header_h / 2.0, header,
        ha="center", va="center", fontsize=header_fontsize,
        fontweight="bold", color="#FFFFFF", zorder=zorder + 2
    )

    # Texto del cuerpo distribuido uniformemente sin solapamientos
    if lines:
        body_top = y + h - header_h - 0.35
        body_bot = y + 0.32
        avail = max(body_top - body_bot, 0.5)
        n = len(lines)
        for idx, line in enumerate(lines):
            ly = body_top - (idx + 0.5) * (avail / n)
            ax.text(
                x + w / 2.0, ly, line,
                ha="center", va="center", fontsize=fontsize,
                color=st["text"], zorder=zorder + 2
            )


def draw_polyline_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    label: str = "",
    kind: str = "data",
    label_xy: tuple[float, float] | None = None,
    lw: float | None = None,
    linestyle: str = "-",
    fontsize: float = 7.6,
    zorder: int = 8,
) -> None:
    """Dibuja una flecha direccional (recta o polilínea ortogonal) con etiqueta en cápsula."""
    line_col, bg_col, edge_col = ARROW_COLORS[kind]
    width = lw if lw is not None else (2.25 if kind == "sequential" else 1.55)

    if len(points) > 2:
        xs = [p[0] for p in points[:-1]] + [points[-2][0]]
        ys = [p[1] for p in points[:-1]] + [points[-2][1]]
        # Trazar segmentos previos hasta el penúltimo vértice
        seg_x = [p[0] for p in points[:-1]]
        seg_y = [p[1] for p in points[:-1]]
        ax.plot(
            seg_x, seg_y,
            color=line_col, linewidth=width, linestyle=linestyle,
            solid_joinstyle="round", solid_capstyle="round", zorder=zorder
        )

    p_start = points[-2]
    p_end = points[-1]
    arr = FancyArrowPatch(
        p_start, p_end,
        arrowstyle="-|>,head_length=6.8,head_width=4.0",
        shrinkA=0.0, shrinkB=0.0,
        edgecolor=line_col, facecolor=line_col,
        linewidth=width, linestyle=linestyle, zorder=zorder + 1
    )
    ax.add_patch(arr)

    if label:
        if label_xy is None:
            mx = 0.5 * (p_start[0] + p_end[0])
            my = 0.5 * (p_start[1] + p_end[1])
            label_xy = (mx, my)
        fw = "bold" if kind == "sequential" else "normal"
        ax.text(
            label_xy[0], label_xy[1], label,
            ha="center", va="center", fontsize=fontsize, fontweight=fw,
            color=line_col if kind != "data" else "#1E293B",
            bbox=dict(
                boxstyle="round,pad=0.20,rounding_size=0.28",
                facecolor=bg_col, edgecolor=edge_col,
                linewidth=0.95, alpha=0.97
            ),
            zorder=zorder + 3
        )


def save_both(fig: plt.Figure, filename: str) -> None:
    """Guarda el PNG a 300 DPI en benchmarks/plots/ y la copia exacta en Grafos_Dep_Mod/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFOS_DIR.mkdir(parents=True, exist_ok=True)
    dst_plots = PLOTS_DIR / filename
    dst_grafos = GRAFOS_DIR / filename
    fig.savefig(dst_plots, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="#FFFFFF")
    shutil.copy2(dst_plots, dst_grafos)
    plt.close(fig)
    print(f"[OK] Generado (300 DPI): {dst_plots}")
    print(f"[OK] Copiado  (300 DPI): {dst_grafos}")


# =============================================================================
# 1. GRAFO DE DEPENDENCIAS: SUBMODELO GEOMÉTRICO / VISIÓN (hipatia_view)
# =============================================================================
def build_view_graph() -> None:
    fig, ax = setup_canvas(
        "Grafo de Dependencias de Datos y Tareas — Modelo Geométrico / Visión (hipatia_view)",
        "Código fuente: modules/hipatia_view/{create_patches,prepare_cells,obstacles_precalculation,"
        "ray_tracing,calculate_weights_sky_patches,calculate_view_factors}.py y view_kernel.cpp"
    )

    # --- FILA 1 (y = 48.8 .. 57.8): Entradas y create_patches ---
    draw_node(
        ax, 1.5, 48.8, 30.0, 9.0,
        "[ENTRADA] Geometría Urbana (district)",
        [
            "district.urban_surfaces ($N_s$ sup., $N$ celdas)",
            "Triángulos $(V_{a,b,c})$, centroides $\\mathbf{o}_i \\in \\mathbb{R}^{N\\times 3}$",
            "Normales $\\mathbf{n}_s \\in \\mathbb{R}^{N_s\\times 3}$, $\\mathbf{n}_i \\in \\mathbb{R}^{N\\times 3}$",
            "short_wave_transmissivity $\\tau_i \\in \\mathbb{R}^N$",
        ],
        kind="input", fontsize=8.0
    )

    draw_node(
        ax, 35.5, 48.8, 31.5, 9.0,
        "1. create_patches(district, resolution)",
        [
            "Esfera en $P$ parches equisólidos ($AF_p = 1/P$, $P_{\\mathrm{sky}}=P/2$)",
            "$h_0 = [1 + \\frac{1}{2} g\\, n_b (n_b - 1)]^{-1}$, $\\beta_k = \\arcsin(1 - H_k)$",
            "$\\mathbf{a}_p = [\\sin\\phi_p\\cos\\beta_p,\\ \\cos\\phi_p\\cos\\beta_p,\\ \\sin\\beta_p]$",
            "Salida: patches_data ($P\\times 4$), a_all ($P\\times 3$)",
        ],
        kind="process", fontsize=7.9
    )

    draw_node(
        ax, 71.0, 48.8, 27.5, 9.0,
        "[ENTRADA] GeometryConfiguration",
        [
            "resolution: n_bands ($n_b$), band_growth ($g$)",
            "max_distance [m] (corte espacial F2.3)",
            "dist_tol [m] (detección medianeras F1)",
            "vf_limit (cota superior F2.6)",
        ],
        kind="input", fontsize=8.0
    )

    # Flecha resolution -> create_patches
    draw_polyline_arrow(
        ax, [(71.0, 53.3), (67.0, 53.3)],
        label="resolution", kind="data", label_xy=(69.0, 54.8), fontsize=7.5
    )

    # --- FILA 2 (y = 33.2 .. 44.8): prepare_cells y obstacles_precalculation ---
    draw_region(
        ax, 1.5, 33.0, 36.5, 11.6,
        "PARALELIZABLE: indep. por superficie / celda i ∈ [0, N)",
        kind="parallel"
    )
    draw_node(
        ax, 2.7, 33.8, 34.1, 8.6,
        "2. prepare_cells(district)",
        [
            "Aplanado: cells ($N,$), cell_surface ($N,$)",
            "Auto-obstrucción: $t = \\tan\\theta_n\\cos(\\phi'_p - \\phi'_n)$",
            "$\\beta_p < \\arcsin(-t/\\sqrt{1+t^2}) \\Rightarrow$ 'self' ($\\tau=0$)",
            "Base celda $i$: 'sky' ($\\tau=1$), 'sink' ($\\tau=0$) $(N\\times P)$",
        ],
        kind="process", fontsize=7.9
    )

    draw_region(
        ax, 44.5, 33.0, 54.0, 11.6,
        "PARALELIZABLE: evaluación independiente sobre pares (i, k) ∈ N × N",
        kind="parallel"
    )
    draw_node(
        ax, 45.7, 33.8, 51.6, 8.6,
        "3. obstacles_precalculation(district, cells, cell_surface, ...)",
        [
            "Filtros sup. ($N_s\\times N_s$): F2.1 misma sup., F2.2 vis. mutua $(\\mathbf{v}-\\mathbf{C}_k)\\cdot\\mathbf{n}_k > 10^{-5}$",
            "Filtros celda-celda: F1 shared_wall_cells, F2.3 $d_{\\min} < d_{\\max}$, F2.4 vis. celdas, F2.5 cubiertas",
            "F2.6 $VF_{ub} = \\frac{\\Delta\\mathrm{az}}{\\pi}(\\sin\\mathrm{inc}_{\\max}-\\sin\\mathrm{inc}_{\\min}) \\geq$ vf_limit, F2.7 contact_cell",
            "Ventanas angulares CellCandidates / CSR: cand_offsets ($N+1$), min/max_inc, az_min/max, az_wrap",
        ],
        kind="process", fontsize=7.7
    )

    # Flechas Fila 1 -> Fila 2 (etiquetas espaciadas horizontalmente sin solapamiento)
    draw_polyline_arrow(
        ax, [(12.5, 48.8), (12.5, 44.6)],
        label="urban_surfaces", kind="data", label_xy=(12.5, 46.7)
    )
    draw_polyline_arrow(
        ax, [(46.5, 48.8), (28.5, 44.6)],
        label="patches_data (P×4)", kind="data", label_xy=(32.0, 45.8)
    )
    draw_polyline_arrow(
        ax, [(27.0, 48.8), (58.0, 44.6)],
        label="vértices, triángulos, n_i, τ_i", kind="data", label_xy=(55.0, 46.8)
    )
    draw_polyline_arrow(
        ax, [(84.8, 48.8), (84.8, 44.6)],
        label="max_distance, dist_tol, vf_limit", kind="data", label_xy=(84.8, 46.7)
    )
    # Dependencia secuencial prepare_cells -> obstacles_precalculation
    draw_polyline_arrow(
        ax, [(36.8, 38.1), (45.7, 38.1)],
        label="cells, cell_surface (N,)", kind="sequential", label_xy=(41.25, 40.0), fontsize=7.3
    )

    # --- FILA 3 (y = 17.5 .. 29.0): ray_tracing ---
    draw_region(
        ax, 4.0, 17.3, 92.0, 11.5,
        "PARALELISMO MASIVO DE DATOS: Bucle externo ∀ origin_idx ∈ [0, N) — Celdas, candidatos y rayos sin dependencias cruzadas",
        kind="parallel"
    )
    draw_node(
        ax, 5.5, 18.1, 89.0, 8.6,
        "4. ray_tracing(...) / run_view_ray_tracing_c(...)  [modules/hipatia_view/ray_tracing.py · view_kernel.cpp]",
        [
            "F1: si shared_wall_cells[i] $\\Rightarrow$ labels = None, $\\tau_{i,:} = 0$  |  Si contact_cell[i] $\\geq 0$: labels = touching ($d=0$), $\\tau_{i,p} \\leftarrow \\tau_{i,p}\\cdot\\tau_{\\mathrm{touch}}$",
            "F3: búsqueda binaria en bandas/acimut de la ventana angular del candidato + intersección rayo-plano $t = [(\\mathbf{o}_i - \\mathbf{C}_s)\\cdot\\mathbf{n}_s] / (-\\mathbf{a}_p\\cdot\\mathbf{n}_s)$ ($\\mathbf{a}_p\\cdot\\mathbf{n}_s < -10^{-10}$)",
            "Test baricéntrico en triángulos ($r, s \\geq -10^{-7},\\ r+s \\leq 1+10^{-7}$), 1 impacto/superficie: $\\tau_{i,p} \\leftarrow \\tau_{i,p}\\prod\\tau_{\\mathrm{obs}}$, viewed_surfaces[i,p] $= \\arg\\min_{\\mathrm{obs}} t$",
            "Escritura disjunta por fila i: out_labels[i, 0..P) y out_tau[i, 0..P) — Ausencia total de condiciones de carrera entre celdas origen",
        ],
        kind="process", fontsize=7.8
    )

    # Flechas Fila 2 -> Fila 3 (dependencias secuenciales de etapa)
    draw_polyline_arrow(
        ax, [(20.0, 33.8), (20.0, 28.8)],
        label="viewed_surfaces⁰, τ⁰ (N×P), patches_data", kind="sequential", label_xy=(20.0, 31.1)
    )
    draw_polyline_arrow(
        ax, [(71.5, 33.8), (71.5, 28.8)],
        label="CellCandidates (CSR), shared_wall_cells, contact_cell", kind="sequential", label_xy=(71.5, 31.1)
    )

    # --- FILA 4 (y = 1.6 .. 13.0): Pesos de cielo, Factores de visión y Salidas ---
    draw_region(
        ax, 1.5, 1.5, 31.0, 11.3,
        "Indep. ∀ celda i ∈ [0, N), parche p",
        kind="parallel"
    )
    draw_node(
        ax, 2.5, 2.3, 29.0, 8.4,
        "5. calculate_weights_sky_patches",
        [
            "$\\cos\\theta_{i,p} = \\max(0,\\ \\mathbf{n}_i \\cdot \\mathbf{d}_p)$",
            "$\\Omega_p = 4\\pi\\, AF_p$, máscara $\\beta_p > 0$",
            "$W_{p,i} = \\cos\\theta_{i,p}\\cdot \\mathbf{1}_{\\mathrm{vis}='\\mathrm{sky}'}\\cdot \\Omega_p$",
            "Matriz $(P_{\\mathrm{sky}} \\times N)$",
        ],
        kind="process", fontsize=7.8
    )

    draw_node(
        ax, 35.8, 1.9, 28.4, 10.5,
        "[SALIDAS DE HIPATIA_VIEW]",
        [
            "urban_surfaces_view_factors:",
            "  $VF \\in \\mathbb{R}^{N\\times(N+2)}$ (celdas + Sink + Sky)",
            "cell.transmissivity_patches $\\tau \\in \\mathbb{R}^{N\\times P}$",
            "cell.viewed_surfaces $(N\\times P)$",
            "weights_sky_patches $(P_{\\mathrm{sky}}\\times N)$",
        ],
        kind="output", fontsize=7.9
    )

    draw_region(
        ax, 67.5, 1.5, 31.0, 11.3,
        "Indep. por fila/celda origen i ∈ [0, N)",
        kind="parallel"
    )
    draw_node(
        ax, 68.5, 2.3, 29.0, 8.4,
        "6. calculate_view_factors / run_view_factors_c",
        [
            "$VF_{i,\\mathrm{tgt}} = \\sum_{p:\\,\\mathrm{tgt}} 4\\,AF_p\\,\\max(0,\\ \\mathbf{a}_p\\cdot\\mathbf{n}_i)$",
            "Cols $0..N-1$: celdas | Col $N$: Sink",
            "Col $N+1$: Sky ($f_{\\mathrm{sky}}$)",
            "Reducción independiente por fila $i$",
        ],
        kind="process", fontsize=7.8
    )

    # Flechas Fila 3 -> Fila 4
    draw_polyline_arrow(
        ax, [(17.0, 18.1), (17.0, 12.8)],
        label="viewed_surfaces (N×P)", kind="sequential", label_xy=(17.0, 15.3)
    )
    draw_polyline_arrow(
        ax, [(50.0, 18.1), (50.0, 12.4)],
        label="transmissivity_patches τ (N×P)", kind="parallel", label_xy=(50.0, 15.3)
    )
    draw_polyline_arrow(
        ax, [(83.0, 18.1), (83.0, 12.8)],
        label="viewed_surfaces / vf_targets (N×P)", kind="sequential", label_xy=(83.0, 15.3)
    )

    # Flechas laterales hacia SALIDAS
    draw_polyline_arrow(
        ax, [(31.5, 6.5), (35.8, 6.5)],
        label="W_sky", kind="data", label_xy=(33.65, 8.0), fontsize=7.4
    )
    draw_polyline_arrow(
        ax, [(68.5, 6.5), (64.2, 6.5)],
        label="VF", kind="data", label_xy=(66.35, 8.0), fontsize=7.4
    )

    save_both(fig, "grafo_dependencias_view.png")


# =============================================================================
# 2. GRAFO DE DEPENDENCIAS: SUBMODELO DE RADIACIÓN (hipatia_rad)
# =============================================================================
def build_rad_graph() -> None:
    fig, ax = setup_canvas(
        "Grafo de Dependencias de Datos y Tareas — Modelo de Radiación de Onda Corta (hipatia_rad)",
        "Código fuente: modules/hipatia_rad/{beam,diffuse,reflected,global}_irradiance.py, "
        "annual_cell_shading_metrics.py, energy_balance.py y rad_kernel.cpp"
    )

    # --- FILA 1 (y = 49.0 .. 57.8): Entradas (Clima + Salidas de View + Barrera View->Rad) ---
    draw_node(
        ax, 1.5, 49.0, 32.0, 8.8,
        "[ENTRADA] Clima (boundaries_weather_data)",
        [
            " Horizonte anual $T = 8760\\,\\mathrm{h}$ ($t = 0..8759$)",
            "solar_az $(T,)$, solar_elev $\\alpha_{\\mathrm{sun}}$ $(T,)$ $[°]$",
            "beam_horiz $BHI(t)$, diffuse_horiz $DHI(t)$ $[\\mathrm{W/m^2}]$",
            "min_solar_elevation $\\alpha_{\\min}$, aperture_area $A_{\\mathrm{ap}}$",
        ],
        kind="input", fontsize=7.9
    )

    draw_node(
        ax, 36.5, 49.0, 38.5, 8.8,
        "[ENTRADA DESDE VIEW] Visibilidad y Factores VF",
        [
            "urban_surfaces_view_factors: $VF \\in \\mathbb{R}^{N\\times N}$, $f_{\\mathrm{sky}}, f_{\\mathrm{sink}} \\in \\mathbb{R}^N$",
            "transmissivity_patches $\\tau \\in \\mathbb{R}^{N\\times P}$, patches_data $(P\\times 4)$, $\\mathbf{a}_p$",
            "Celdas ($N$): normales $\\mathbf{n}_i$, áreas $A_i$, reflectividad $\\rho_i$, transmisividad $\\tau_i$",
        ],
        kind="input", fontsize=7.9
    )

    draw_node(
        ax, 79.5, 49.0, 19.0, 8.8,
        "[BARRERA SECUENCIAL]",
        [
            "Dependencia estricta",
            "hipatia_view $\\rightarrow$ hipatia_rad",
            "(execution.py: requiere",
            "VF y $\\tau$ completados)",
        ],
        kind="sequential", fontsize=7.9
    )

    draw_polyline_arrow(
        ax, [(79.5, 53.4), (75.0, 53.4)],
        label="View → Rad", kind="sequential", label_xy=(77.25, 55.2), fontsize=7.4
    )

    # --- REGIÓN CENTRAL PARALELIZABLE (t = 0..8760, i = 0..N-1) ---
    draw_region(
        ax, 1.5, 16.8, 65.5, 28.5,
        "BUCLE HORARIO PARALELIZABLE (t = 0..8760): t NO depende de t−1",
        kind="parallel", badge_align="right"
    )

    # Sub-etapa 1: Beam irradiance (arriba-izquierda dentro de R_TIME)
    draw_node(
        ax, 3.4, 32.0, 27.4, 9.6,
        "1. calculate_beam_irradiance",
        [
            "$\\cos\\theta_{i,t} = \\max(0,\\ \\mathbf{d}_i \\cdot \\mathbf{s}_t)$, parche $p^*(t)$",
            "$E_{\\mathrm{beam,unocc}}(i,t) = \\frac{\\cos\\theta_{i,t}\\cdot BHI(t)}{\\sin\\alpha_{\\mathrm{sun},t}}$",
            "$E_{\\mathrm{beam}}(i,t) = E_{\\mathrm{beam,unocc}}(i,t)\\cdot \\tau_{i,p^*(t)}$",
            "Independiente $\\forall (i, t) \\in N \\times 8760$",
        ],
        kind="process", fontsize=7.7
    )

    # Sub-etapa 2: Diffuse irradiance (abajo-izquierda dentro de R_TIME)
    draw_node(
        ax, 3.4, 18.0, 27.4, 9.8,
        "2. calculate_diffuse_irradiance_*",
        [
            "$VF_{\\mathrm{sky,occ}}(i) = \\sum_{p=1}^P \\max(0,\\mathbf{a}_p\\cdot\\mathbf{n}_i)\\,\\tau_{i,p}\\,(4\\,AF_p)$",
            "$DHI_{\\mathrm{used}}(t) = DHI(t)\\cdot \\mathbf{1}_{\\alpha_{\\mathrm{sun},t} \\geq \\alpha_{\\min}}$",
            "$E_{\\mathrm{diffuse}}(i,t) = VF_{\\mathrm{sky,occ}}(i)\\cdot DHI_{\\mathrm{used}}(t)$",
            "(o integración angular sky_model, $t_a \\perp t_b$)",
        ],
        kind="process", fontsize=7.55
    )

    # Sub-etapa 3b: Reflected irradiance horaria (arriba-derecha dentro de R_TIME)
    draw_node(
        ax, 37.2, 32.0, 28.4, 9.6,
        "3b. calculate_reflected_irradiance (t)",
        [
            "$\\mathrm{RHS}(k,t) = \\rho_k\\,(E_{\\mathrm{beam}}(k,t) + E_{\\mathrm{diffuse}}(k,t))$",
            "Sistema: $A\\cdot J(:,t) = \\mathrm{RHS}(:,t)$",
            "$E_{\\mathrm{refl}}(:,t) = VF\\cdot J(:,t) = M\\cdot \\mathrm{RHS}(:,t)$",
            "Sin estado entre horas: cada $t \\in T_{\\mathrm{day}}$ indep.",
        ],
        kind="process", fontsize=7.7
    )

    # Sub-etapa 4: Global irradiance (abajo-derecha dentro de R_TIME)
    draw_node(
        ax, 37.2, 18.0, 28.4, 9.8,
        "4. calculate_global_irradiance",
        [
            "Reducción elemento a elemento $\\forall (i, t)$:",
            "$E_{\\mathrm{global}}(i,t) = E_{\\mathrm{beam}}(i,t) + E_{\\mathrm{diffuse}}(i,t)$",
            "$\\quad\\quad\\quad\\quad + E_{\\mathrm{refl}}(i,t)$",
            "Matriz de salida $(N \\times 8760)$ $[\\mathrm{W/m^2}]$",
        ],
        kind="process", fontsize=7.8
    )

    # --- PRECÁLCULO MATRICIAL INICIAL (fuera del bucle horario, derecha superior) ---
    draw_node(
        ax, 70.0, 31.2, 26.8, 13.8,
        "3a. Precálculo Matricial Interreflexiones",
        [
            "reflected_irradiance.py / rad_kernel.cpp",
            "Invariante en el tiempo (1 sola vez, $O(N^3)$):",
            "$(I - \\mathrm{diag}(\\rho)\\,VF)\\,J = \\mathrm{diag}(\\rho)(E_{\\mathrm{beam}}+E_{\\mathrm{diff}})$",
            "Matriz constante: $A = I - \\mathrm{diag}(\\rho)\\,VF \\in \\mathbb{R}^{N\\times N}$",
            "Inversión única FP64: $A^{-1}$ (Gauss-Jordan / solve)",
            "Operador óptico: $M = VF \\cdot A^{-1} \\in \\mathbb{R}^{N\\times N}$",
        ],
        kind="process", fontsize=7.6
    )

    # Flechas desde Entradas hacia R_TIME y Precálculo Matricial (cero cruces con badges)
    draw_polyline_arrow(
        ax, [(11.5, 49.0), (11.5, 41.6)],
        label="BHI, solar_az, α_sun", kind="parallel", label_xy=(11.5, 47.0)
    )
    draw_polyline_arrow(
        ax, [(2.4, 49.0), (2.4, 22.9), (3.4, 22.9)],
        label="DHI, α_sun", kind="parallel", label_xy=(6.6, 29.8), fontsize=7.3
    )
    draw_polyline_arrow(
        ax, [(38.0, 49.0), (23.5, 46.8), (23.5, 41.6)],
        label="τ (N×P), patches, n_i", kind="data", label_xy=(27.5, 47.0)
    )
    draw_polyline_arrow(
        ax, [(44.0, 49.0), (32.2, 46.8), (32.2, 26.2), (30.8, 26.2)],
        label="τ, a_all, AF_p, n_i", kind="data", label_xy=(43.5, 46.8), fontsize=7.3
    )
    draw_polyline_arrow(
        ax, [(71.5, 49.0), (76.0, 45.0)],
        label="VF (N×N), ρ (N,)", kind="sequential", label_xy=(75.0, 47.1)
    )

    # Flechas hacia 3b (reflected) y 4 (global) en corredor ancho x = 30.8 .. 37.2
    draw_polyline_arrow(
        ax, [(70.0, 37.4), (65.6, 37.4)],
        label="A⁻¹ / M", kind="sequential", label_xy=(67.8, 39.1), fontsize=7.4
    )
    draw_polyline_arrow(
        ax, [(30.8, 36.8), (37.2, 36.8)],
        label="E_beam", kind="sequential", label_xy=(34.7, 38.4), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(30.8, 23.4), (35.4, 23.4), (35.4, 34.0), (37.2, 34.0)],
        label="E_diff", kind="sequential", label_xy=(35.4, 29.2), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(51.4, 32.0), (51.4, 27.8)],
        label="E_refl (N×T)", kind="sequential", label_xy=(51.4, 29.9), fontsize=7.4
    )
    draw_polyline_arrow(
        ax, [(30.8, 19.8), (37.2, 19.8)],
        label="E_beam + E_diff", kind="data", label_xy=(34.0, 19.8), fontsize=7.0
    )

    # --- FILA INFERIOR (y = 1.6 .. 13.5): Métricas de sombreado, Salidas y Balance Energético ---
    draw_region(
        ax, 1.5, 1.5, 31.0, 11.8,
        "Indep. por celda i ∈ [0, N) (reducción t)",
        kind="parallel"
    )
    draw_node(
        ax, 2.5, 2.3, 29.0, 8.8,
        "5. calculate_annual_cell_shading_metrics",
        [
            "Agregación mensual (12) y anual ($8760\\,\\mathrm{h}$)",
            "Ratios: BSR, DSR, GSR, RR, SSR",
            "Horas de sol directo: beam_sun_hours",
            "Almacena cell.radiation_metrics",
        ],
        kind="process", fontsize=7.8
    )

    draw_node(
        ax, 35.5, 1.8, 30.5, 11.2,
        "[SALIDAS DE HIPATIA_RAD]",
        [
            "Irradiancias horarias $(N \\times 8760)$ $[\\mathrm{W/m^2}]$:",
            "  beam, diffuse, reflected, global_irradiance",
            "cell.radiation_metrics (mensual y anual)",
            "Balance anual distrito $[\\mathrm{J}]$: energy_input,",
            "  absorbed, to_sky, to_sink, energy_balance",
        ],
        kind="output", fontsize=7.8
    )

    draw_node(
        ax, 69.5, 1.8, 29.0, 12.2,
        "6. calculate_energy_balance",
        [
            "$\\mathrm{abs} = [A_i(1-\\rho_i-\\tau_i)]^T E_{\\mathrm{glob}}$",
            "$\\mathrm{sky/sink} = [A_i\\rho_i f_{\\mathrm{sky/sink}}]^T E_{\\mathrm{glob}}$",
            "$\\mathrm{lost} = [A_i\\tau_i]^T E_{\\mathrm{refl}}$, $E_{\\mathrm{sky}}=(BHI+DHI)A_{\\mathrm{ap}}$",
            "Integración anual ($\\times 3600\\,\\mathrm{s/h}$) $[\\mathrm{J}]$",
        ],
        kind="process", fontsize=7.75
    )

    # Flechas hacia Fila Inferior y Salidas
    draw_polyline_arrow(
        ax, [(18.0, 18.0), (18.0, 13.3)],
        label="E_{beam,diff,refl,glob} (occl/unoccl)", kind="sequential", label_xy=(18.0, 15.1), fontsize=7.3
    )
    draw_polyline_arrow(
        ax, [(50.8, 18.0), (50.8, 13.0)],
        label="E_global, E_beam, E_diff, E_refl", kind="parallel", label_xy=(50.8, 15.1), fontsize=7.3
    )
    draw_polyline_arrow(
        ax, [(65.6, 22.5), (78.0, 22.5), (78.0, 14.0)],
        label="E_global, E_refl (N×T)", kind="sequential", label_xy=(75.5, 18.2), fontsize=7.4
    )
    draw_polyline_arrow(
        ax, [(74.5, 49.0), (74.5, 47.6), (98.2, 47.6), (98.2, 26.5), (90.0, 26.5), (90.0, 14.0)],
        label="f_sky, f_sink, A_i, ρ_i, τ_i", kind="data", label_xy=(90.0, 26.5), fontsize=7.3
    )
    draw_polyline_arrow(
        ax, [(31.5, 6.8), (35.5, 6.8)],
        label="metrics", kind="data", label_xy=(33.5, 8.3), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(69.5, 6.8), (66.0, 6.8)],
        label="balance [J]", kind="data", label_xy=(67.75, 8.3), fontsize=7.2
    )

    save_both(fig, "grafo_dependencias_rad.png")


# =============================================================================
# 3. GRAFO DE DEPENDENCIAS: SUBMODELO TÉRMICO (hipatia_thermal)
# =============================================================================
def build_thermal_graph() -> None:
    fig, ax = setup_canvas(
        "Grafo de Dependencias de Datos y Tareas — Modelo Térmico Urbano (hipatia_thermal)",
        "Código fuente: modules/hipatia_thermal/{hipatia_thermal,long_wave_radiation,surface_balance}.py "
        "y thermal_kernel.cpp"
    )

    # --- COLUMNA IZQUIERDA (x = 1.5 .. 23.5): Entradas y Precálculo Invariante ---
    draw_node(
        ax, 1.5, 46.2, 22.0, 11.5,
        "[ENTRADA] CTF y Contorno",
        [
            "coeff_{a,b,c,d}_ctf_flip",
            "  $(101 \\times N)$, NumRoots$=100$",
            "coeff_{a0,b0,c0} $(N,)$",
            "$T_{\\infty,o}(t),\\ T_{\\infty,i}(t)$ $(T,)$ $[°\\mathrm{C}]$",
            "$h_{c,o},\\ h_{c,i}$ $[\\mathrm{W/(m^2K)}]$",
        ],
        kind="input", fontsize=7.8
    )

    draw_node(
        ax, 1.5, 32.5, 22.0, 11.5,
        "[ENTRADA DESDE RAD]",
        [
            "Irradiancias $(T \\times N)$ $[\\mathrm{W/m^2}]$:",
            "solar_global_irradiance",
            "sky_irradiance_eps",
            "ground_irradiance_eps",
            "($T=8761$: inicial $+\\,8760\\,\\mathrm{h}$)",
        ],
        kind="input", fontsize=7.8
    )

    draw_node(
        ax, 1.5, 19.0, 22.0, 11.3,
        "[ENTRADA] Onda Larga",
        [
            "view_factor_matrix:",
            "  $FF \\in \\mathbb{R}^{N \\times N}$",
            "emissivity $\\varepsilon \\in \\mathbb{R}^N$",
            "($N$ celdas térmicas)",
        ],
        kind="input", fontsize=7.9
    )

    draw_node(
        ax, 1.5, 2.0, 22.0, 14.2,
        "Precálculo Invariante (1 vez)",
        [
            "LongWaveRadiation.__init__ /",
            "_view_factor_matrix():",
            "$F = I + \\mathrm{diag}(\\varepsilon - 1)\\,FF$",
            "Factorización LU / Inversa $F^{-1}$",
            "($O(N^3)$, constante todo el año)",
            "FF_row_sums$_i = \\sum_{j=1}^N FF_{i,j}$",
        ],
        kind="process", fontsize=7.75
    )

    draw_polyline_arrow(
        ax, [(12.5, 19.0), (12.5, 16.2)],
        label="FF, ε", kind="data", label_xy=(12.5, 17.6), fontsize=7.4
    )

    # --- CONTENEDOR EXTERIOR ROJO: BUCLE HORARIO SECUENCIAL ESTRICTO (t = 0..8760) ---
    draw_region(
        ax, 27.5, 11.4, 71.0, 46.8,
        "DEPENDENCIA TEMPORAL ESTRICTA: Bucle horario t = 0..8760 (T = 8761) — Recurrencia t−1 → t por inercia térmica",
        kind="sequential", linestyle="-", zorder=1
    )

    # --- SUB-REGIÓN VERDE A: Preparación espacialmente independiente del paso t ---
    draw_region(
        ax, 29.2, 43.8, 62.5, 10.0,
        "INDEPENDENCIA ESPACIAL ∀ celda j ∈ [0, N) (inicio hora t)",
        kind="parallel", zorder=2
    )

    draw_node(
        ax, 30.4, 44.4, 36.2, 7.4,
        "1. SurfaceBalance.convolution(..., step=t)",
        [
            "Memoria térmica CTF de $h = \\min(t,\\,\\mathrm{NumRoots})$ horas previas:",
            "$h_i(j) = \\sum_{k=1}^h [a_k T_{s,i}(t-k,j) - b_k T_{s,o}(t-k,j) - d_k q_{s,i}(t-k,j)]$",
            "$h_o(j) = \\sum_{k=1}^h [b_k T_{s,i}(t-k,j) + c_k T_{s,o}(t-k,j) - d_k q_{s,o}(t-k,j)]$",
        ],
        kind="process", fontsize=7.6, zorder=5
    )

    draw_node(
        ax, 68.4, 44.4, 22.2, 7.4,
        "2. Predictor Lineal (k=0)",
        [
            "Estimación inicial en hora $t$:",
            "$T_{s,o}^{(0)}(t,j) = 2 T_{\\mathrm{old}}(j) - T_{\\mathrm{old2}}(j)$",
            "$T_{s,i}^{(0)}(t,j) = 2 T_{\\mathrm{in,old}}(j) - T_{\\mathrm{in,old2}}(j)$",
        ],
        kind="process", fontsize=7.6, zorder=5
    )

    # --- SUB-CONTENEDOR DEL SOLVER ITERATIVO DE PUNTO FIJO (iter k = 1..100) ---
    draw_region(
        ax, 29.2, 19.2, 62.5, 19.6,
        "SOLVER DE PUNTO FIJO (iter k = 1..100, sec. k → k+1)",
        kind="solver_box", linestyle="-.", zorder=2, badge_align="left"
    )

    # Sub-región verde dentro del solver: independencia espacial entre celdas j = 0..N-1
    draw_region(
        ax, 30.4, 21.8, 45.4, 14.5,
        "INDEPENDENCIA ESPACIAL ∀ celda j ∈ [0, N)",
        kind="parallel", zorder=3, badge_align="left"
    )

    draw_node(
        ax, 31.4, 22.6, 21.8, 11.5,
        "3. LongWaveRadiation.rad_heat_flux",
        [
            "$E_{bs,o}(j) = \\sigma\\varepsilon_j(T_{s,o}(j)+273.15)^4$",
            "$\\quad\\quad\\quad + q_{\\mathrm{sky},\\varepsilon}(t,j) + q_{\\mathrm{gnd},\\varepsilon}(t,j)$",
            "$J = F^{-1} E_{bs,o}\\quad (F\\cdot J = E_{bs,o})$",
            "$q_{rdl,o}(i) = -(J_i\\sum_j FF_{i,j} - (FF\\cdot J)_i)$",
            "$q_{rd,o}(t,i) = q_{\\mathrm{solar,glob}}(t,i) + q_{rdl,o}(i)$",
        ],
        kind="process", fontsize=7.45, header_fontsize=8.1, zorder=5
    )

    draw_node(
        ax, 54.6, 22.6, 20.2, 11.5,
        "4. SurfaceBalance.surface_temperatures",
        [
            "$N$ sistemas $2\\times 2$ indep. por celda $j$:",
            "$\\det_j = (a_{0,j}+h_{c,i})(c_{0,j}-h_{c,o}) + b_{0,j}^2$",
            "$T_{cr,o}(j) = T_{\\infty,o}(t) + q_{rd,o}(j)/h_{c,o}$",
            "Resuelve $T_{s,i}^{(k)}(j),\\ T_{s,o}^{(k)}(j)$ y flujos:",
            "$q_{s,i} = a_0 T_{s,i} - b_0 T_{s,o} + h_i$, $q_{s,o} = \\dots$",
        ],
        kind="process", fontsize=7.45, header_fontsize=8.0, zorder=5
    )

    draw_node(
        ax, 76.8, 22.6, 13.8, 11.5,
        "5. Convergencia",
        [
            "Error rel. $\\forall j \\in [0,N)$:",
            "$\\frac{|T_s^{(k)} - T_s^{(k-1)}|}{\\max(|T_s^{(k)}|,10^{-10})}\\cdot 100$",
            "¿$\\forall j:\\ \\mathrm{err}_{i,o} < 0.05\\%$?",
            "No $\\Rightarrow k \\leftarrow k+1$",
            "Sí $\\Rightarrow$ break",
        ],
        kind="sequential", fontsize=7.45, header_fontsize=8.2, zorder=5
    )

    # --- ETAPA 6: Actualización de Historial e Inercia Térmica (t -> t+1) ---
    draw_node(
        ax, 30.4, 12.2, 60.2, 5.4,
        "6. Actualización de Estado Horario e Inercia Térmica (t → t+1)",
        [
            "Consolida fila $t$: $T_{s,i}[t],\\ T_{s,o}[t],\\ q_{s,i}[t],\\ q_{s,o}[t]$ para la convolución CTF de pasos futuros $t+1 \\dots t+\\mathrm{NumRoots}$",
            "Desplaza predictores: $T_{\\mathrm{old2}} \\leftarrow T_{\\mathrm{old}} \\leftarrow T_{s,o}[t]$  y  $T_{\\mathrm{in,old2}} \\leftarrow T_{\\mathrm{in,old}} \\leftarrow T_{s,i}[t]$",
        ],
        kind="sequential", fontsize=7.65, zorder=5
    )

    # --- CAJA DE SALIDAS (Abajo derecha, fuera del bucle horario) ---
    draw_node(
        ax, 27.5, 1.4, 71.0, 7.6,
        "[SALIDAS DE HIPATIA_THERMAL] (ThermalOutput.arrays)",
        [
            "7 matrices horarias $(T \\times N)$ [FP64]: surface_temperature_{indoor,outdoor} $[°\\mathrm{C}]$, surface_heat_flux_{indoor,outdoor} $[\\mathrm{W/m^2}]$,",
            "  surface_radiant_heat_flux $[\\mathrm{W/m^2}]$, surface_long_radiant_heat_flux $[\\mathrm{W/m^2}]$, surface_radiosity $[\\mathrm{W/m^2}]$",
            "3 vectores de control $(T,)$: number_iterations (int32), convergence_indoor (bool), convergence_outdoor (bool)",
        ],
        kind="output", fontsize=7.8
    )

    # --- FLECHAS DE FLUJO Y DEPENDENCIAS (100% planas, cero solapamientos con etiquetas/badges) ---
    # Entradas -> Etapas internas
    draw_polyline_arrow(
        ax, [(23.5, 49.0), (30.4, 49.0)],
        label="CTF flip", kind="data", label_xy=(26.1, 50.4), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(23.5, 46.8), (25.6, 46.8), (25.6, 42.4), (59.5, 42.4), (59.5, 34.1)],
        label="a0,b0,c0, T_∞, hc", kind="data", label_xy=(39.5, 42.4), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(23.5, 34.5), (26.6, 34.5), (26.6, 30.2), (31.4, 30.2)],
        label="q_solar, q_sky, q_gnd", kind="data", label_xy=(23.6, 31.3), fontsize=7.0
    )
    draw_polyline_arrow(
        ax, [(23.5, 9.5), (25.6, 9.5), (25.6, 26.2), (31.4, 26.2)],
        label="F⁻¹ (LU), ΣFF", kind="sequential", label_xy=(25.6, 17.5), fontsize=7.2
    )

    # Preparación paso t -> Solver (corredor libre y = 38.8 .. 43.8, cero cruce con badges)
    draw_polyline_arrow(
        ax, [(65.5, 44.4), (65.5, 34.1)],
        label="h_i, h_o (N,)", kind="sequential", label_xy=(66.2, 42.4), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(75.0, 44.4), (75.0, 40.5), (28.3, 40.5), (28.3, 32.8), (31.4, 32.8)],
        label="Ts_o⁽⁰⁾ (k=0)", kind="sequential", label_xy=(52.5, 40.5), fontsize=7.2
    )
    draw_polyline_arrow(
        ax, [(84.0, 44.4), (84.0, 34.1)],
        label="old_iter⁽⁰⁾", kind="data", label_xy=(84.0, 41.4), fontsize=7.2
    )

    # Flujo interno del solver de punto fijo (3 -> 4 -> 5 y bucle No: k -> k+1)
    draw_polyline_arrow(
        ax, [(53.2, 28.5), (54.6, 28.5)],
        label="", kind="sequential"
    )
    ax.text(
        53.9, 30.2, "$q_{rd,o}$",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#C0392B",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="#FFF5F5", edgecolor="#C0392B", lw=0.8),
        zorder=11
    )

    draw_polyline_arrow(
        ax, [(74.8, 28.5), (76.8, 28.5)],
        label="", kind="sequential"
    )
    ax.text(
        75.8, 30.2, "$T_{s,i/o}^{(k)}$",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#C0392B",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="#FFF5F5", edgecolor="#C0392B", lw=0.8),
        zorder=11
    )

    # Realimentación de iteración k -> k+1 (No converge aún)
    draw_polyline_arrow(
        ax, [(80.5, 22.6), (80.5, 20.3), (42.3, 20.3), (42.3, 22.6)],
        label="No (<100 iter): actualiza Ts_o⁽ᵏ⁾ y repite k → k+1",
        kind="sequential", linestyle="--", label_xy=(61.4, 20.3), fontsize=7.25
    )

    # Salida por convergencia (Sí: break) -> Etapa 6
    draw_polyline_arrow(
        ax, [(87.2, 22.6), (87.2, 17.6)],
        label="Sí (<0.05%)", kind="sequential", label_xy=(87.2, 19.9), fontsize=7.15
    )

    # RECURRENCIA TEMPORAL CRÍTICA t -> t+1 (carril derecho x = 95.5, entra a convolution en x=63.2 libre de badge)
    draw_polyline_arrow(
        ax, [(90.6, 14.9), (95.5, 14.9), (95.5, 48.1), (90.6, 48.1)],
        label="", kind="sequential", lw=2.45
    )
    draw_polyline_arrow(
        ax, [(95.5, 48.1), (95.5, 55.2), (63.2, 55.2), (63.2, 51.8)],
        label="Recurrencia estricta t−1 → t: historial [t−h..t−1] (Ts_i, Ts_o, qs_i, qs_o) y estados t−1, t−2",
        kind="sequential", lw=2.45, label_xy=(77.5, 55.2), fontsize=7.35
    )

    # Salida acumulada hacia ThermalOutput
    draw_polyline_arrow(
        ax, [(60.5, 12.2), (60.5, 9.0)],
        label="Almacena estado horario [t, 0..N) y métricas de convergencia [t]",
        kind="parallel", label_xy=(60.5, 10.2), fontsize=7.4
    )

    save_both(fig, "grafo_dependencias_thermal.png")


def main() -> None:
    build_view_graph()
    build_rad_graph()
    build_thermal_graph()


if __name__ == "__main__":
    main()
