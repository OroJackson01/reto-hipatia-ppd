#!/usr/bin/env python3
"""Generación de gráficas de rendimiento y escalabilidad (Bloque 5).

Genera 5 figuras PNG a 300 DPI en `benchmarks/plots/` a partir de los CSV en `benchmarks/results/`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SIZE_ORDER = ["base", "medium", "large", "xlarge"]
SIZE_CELLS_THERMAL = {"base": 61, "medium": 180, "large": 400, "xlarge": 800}


def load_csv(path: Path) -> list[dict]:
  if not path.exists():
    raise FileNotFoundError(f"No se encontró el archivo: {path}")
  with path.open("r", newline="", encoding="utf-8") as f:
    return list(csv.DictReader(f))


def _ordered_sizes(rows: list[dict]) -> list[str]:
  present = {r["problem_size"] for r in rows}
  return [s for s in SIZE_ORDER if s in present]


def _ordered_skies(rows: list[dict]) -> list[str]:
  present = {r["sky_model"] for r in rows}
  ordered = [s for s in ("isotropic", "anisotropic") if s in present]
  return ordered or sorted(present)


def _has_positive(values: list[float]) -> bool:
  return any(not np.isnan(v) and v > 0 for v in values)


def plot_01_language_gain(summary_rows: list[dict], out_dir: Path) -> None:
  """01: Comparativa logarítmica de tiempos y ganancia de lenguaje."""
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  sky = "isotropic" if "isotropic" in skies else skies[0]
  rows = [r for r in summary_rows if r["sky_model"] == sky]
  sizes = _ordered_sizes(rows)
  if not sizes:
    return

  has_mpi = any(r["impl"] == "3_MPI_Cpp" for r in rows)
  py_times, cpp_times, omp_times, mpi_times = [], [], [], []
  omp_labels, mpi_labels = [], []
  for sz in sizes:
    py_r = [r for r in rows if r["problem_size"] == sz and r["impl"] == "0_Secuencial_Python"]
    cpp_r = [r for r in rows if r["problem_size"] == sz and r["impl"] == "1_Secuencial_Cpp"]
    omp_r = [r for r in rows if r["problem_size"] == sz and r["impl"] == "2_OpenMP_Cpp"]
    mpi_r = [r for r in rows if r["problem_size"] == sz and r["impl"] == "3_MPI_Cpp"]
    omp_best = min(omp_r, key=lambda r: float(r["t_total_median"])) if omp_r else None
    mpi_best = min(mpi_r, key=lambda r: float(r["t_total_median"])) if mpi_r else None

    py_times.append(float(py_r[0]["t_total_median"]) if py_r else np.nan)
    cpp_times.append(float(cpp_r[0]["t_total_median"]) if cpp_r else np.nan)
    omp_times.append(float(omp_best["t_total_median"]) if omp_best else np.nan)
    mpi_times.append(float(mpi_best["t_total_median"]) if mpi_best else np.nan)
    omp_labels.append(f"OpenMP ({omp_best['omp_threads']}h)" if omp_best else "2_OpenMP_Cpp")
    mpi_labels.append(
      f"MPI ({mpi_best['mpi_ranks']}r×{mpi_best['omp_threads']}h)" if mpi_best else "3_MPI_Cpp"
    )

  gpu_times, gpu_labels = [], []
  for sz in sizes:
    gpu_r = [r for r in rows if r["problem_size"] == sz and r["impl"] == "4_GPU_Cpp"]
    gpu_best = min(gpu_r, key=lambda r: float(r["t_total_median"])) if gpu_r else None
    gpu_times.append(float(gpu_best["t_total_median"]) if gpu_best else np.nan)
    gpu_labels.append(f"GPU CUDA+OMP ({gpu_best['omp_threads']}h)" if gpu_best else "4_GPU_Cpp")
  has_gpu = any(not np.isnan(v) for v in gpu_times)

  x = np.arange(len(sizes))
  n_series = 3 + int(has_mpi) + int(has_gpu)
  fig, ax = plt.subplots(figsize=(9 + 0.5 * (n_series - 3), 5.5))
  width = 0.8 / n_series
  offs = [(i - (n_series - 1) / 2) * width for i in range(n_series)]
  b1 = ax.bar(x + offs[0], py_times, width, label="0_Secuencial_Python", color="#4e79a7")
  b2 = ax.bar(x + offs[1], cpp_times, width, label="1_Secuencial_Cpp (-O2)", color="#f28e2b")
  b3 = ax.bar(x + offs[2], omp_times, width, label=omp_labels[0] if omp_labels else "2_OpenMP_Cpp", color="#59a14f")
  k = 3
  b4 = None
  if has_mpi:
    b4 = ax.bar(x + offs[k], mpi_times, width, label=mpi_labels[0] if mpi_labels else "3_MPI_Cpp", color="#76b7b2")
    k += 1
  if has_gpu:
    b5 = ax.bar(x + offs[k], gpu_times, width, label=gpu_labels[0], color="#b07aa1")
    for i in range(len(sizes)):
      if not np.isnan(py_times[i]) and not np.isnan(gpu_times[i]) and gpu_times[i] > 0:
        ax.annotate(
          f"{py_times[i] / gpu_times[i]:.1f}x",
          xy=(b5[i].get_x() + b5[i].get_width() / 2, gpu_times[i]),
          xytext=(0, 4), textcoords="offset points",
          ha="center", va="bottom", fontsize=8, fontweight="bold", color="#7a4a70",
        )

  if _has_positive(py_times + cpp_times + omp_times + mpi_times + gpu_times):
    ax.set_yscale("log")
  ax.set_xticks(x)
  ax.set_xticklabels(sizes)
  ax.set_ylabel("Tiempo total [s] (escala log)")
  ax.set_xlabel("Tamaño del problema (--problem-size)")
  ax.set_title(f"Ganancia de Lenguaje y Paralelismo ({sky})")
  ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.4)
  ax.legend()

  for i in range(len(sizes)):
    if not np.isnan(py_times[i]) and not np.isnan(cpp_times[i]) and cpp_times[i] > 0:
      gain = py_times[i] / cpp_times[i]
      ax.annotate(
        f"{gain:.1f}x",
        xy=(b2[i].get_x() + b2[i].get_width() / 2, cpp_times[i]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b05a00",
      )
    if not np.isnan(py_times[i]) and not np.isnan(omp_times[i]) and omp_times[i] > 0:
      gain_omp = py_times[i] / omp_times[i]
      ax.annotate(
        f"{gain_omp:.1f}x",
        xy=(b3[i].get_x() + b3[i].get_width() / 2, omp_times[i]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#2c6b27",
      )
    if b4 is not None and not np.isnan(py_times[i]) and not np.isnan(mpi_times[i]) and mpi_times[i] > 0:
      gain_mpi = py_times[i] / mpi_times[i]
      ax.annotate(
        f"{gain_mpi:.1f}x",
        xy=(b4[i].get_x() + b4[i].get_width() / 2, mpi_times[i]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#236b66",
      )

  fig.tight_layout()
  fig.savefig(out_dir / "01_language_gain_bar.png", dpi=300)
  plt.close(fig)


def plot_02_amdahl(summary_rows: list[dict], out_dir: Path) -> None:
  """02: Escalabilidad Fuerte (Amdahl) - Speedup S_N y Eficiencia E_N vs hilos OpenMP."""
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  sky = "isotropic" if "isotropic" in skies else skies[0]
  rows = [r for r in summary_rows if r["sky_model"] == sky and r["impl"] == "2_OpenMP_Cpp"]
  sizes = _ordered_sizes(rows)

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
  max_t = 1
  all_threads: set[int] = set()

  for sz in sizes:
    sz_rows = sorted(
      [r for r in rows if r["problem_size"] == sz and r["speedup_parallel"]],
      key=lambda r: int(r["omp_threads"]),
    )
    if not sz_rows:
      continue
    threads = [int(r["omp_threads"]) for r in sz_rows]
    speedups = [float(r["speedup_parallel"]) for r in sz_rows]
    effs = [float(r["efficiency"]) for r in sz_rows]
    max_t = max(max_t, max(threads))
    all_threads.update(threads)

    ax1.plot(threads, speedups, marker="o", linewidth=2, label=sz)
    ax2.plot(threads, effs, marker="s", linewidth=2, label=sz)

  ideal_x = np.linspace(1, max_t, 50)
  ax1.plot(ideal_x, ideal_x, "k--", alpha=0.6, label="Ideal ($S_N = N$)")
  ax1.set_title(f"Escalabilidad Fuerte: Speedup ($S_N$) [{sky}]")
  ax1.set_xlabel("Hilos OpenMP ($N$)")
  ax1.set_ylabel("Speedup Paralelo ($T_{1h} / T_{Nh}$)")
  if all_threads:
    ax1.set_xticks(sorted(all_threads))
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend()

  ax2.axhline(1.0, color="k", linestyle="--", alpha=0.6, label="Ideal ($E_N = 1.0$)")
  ax2.set_title(f"Eficiencia Paralela ($E_N = S_N / N$) [{sky}]")
  ax2.set_xlabel("Hilos OpenMP ($N$)")
  ax2.set_ylabel("Eficiencia ($E_N$)")
  ax2.set_ylim(0, 1.15)
  if all_threads:
    ax2.set_xticks(sorted(all_threads))
  ax2.grid(True, linestyle="--", alpha=0.4)
  ax2.legend()

  fig.tight_layout()
  fig.savefig(out_dir / "02_amdahl_strong_scaling.png", dpi=300)
  plt.close(fig)


def plot_03_gustafson(summary_rows: list[dict], out_dir: Path) -> None:
  """03: Escalabilidad por Tamaño (Gustafson) con hilos máximos."""
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  sky = "isotropic" if "isotropic" in skies else skies[0]
  rows = [r for r in summary_rows if r["sky_model"] == sky and r["impl"] == "2_OpenMP_Cpp"]
  sizes = _ordered_sizes(rows)

  speedups, effs, max_threads_used = [], [], []
  valid_sizes = []
  for sz in sizes:
    sz_rows = [r for r in rows if r["problem_size"] == sz and r["speedup_parallel"]]
    if not sz_rows:
      continue
    best = max(sz_rows, key=lambda r: int(r["omp_threads"]))
    valid_sizes.append(sz)
    speedups.append(float(best["speedup_parallel"]))
    effs.append(float(best["efficiency"]))
    max_threads_used.append(int(best["omp_threads"]))

  x = np.arange(len(valid_sizes))
  fig, ax1 = plt.subplots(figsize=(9, 5))

  color1 = "#1f77b4"
  ax1.plot(x, speedups, marker="o", color=color1, linewidth=2.2, label="Speedup máx. hilos ($S_N$)")
  ax1.set_ylabel("Speedup Paralelo ($S_N$)", color=color1)
  ax1.tick_params(axis="y", labelcolor=color1)
  ax1.set_xticks(x)
  ax1.set_xticklabels([f"{sz}\n({t}h)" for sz, t in zip(valid_sizes, max_threads_used)])
  ax1.set_xlabel("Tamaño del problema (hilos máximos)")
  ax1.grid(True, linestyle="--", alpha=0.4)

  ax2 = ax1.twinx()
  color2 = "#d62728"
  ax2.plot(x, effs, marker="^", linestyle="--", color=color2, linewidth=2, label="Eficiencia ($E_N$)")
  ax2.set_ylabel("Eficiencia ($E_N$)", color=color2)
  ax2.tick_params(axis="y", labelcolor=color2)
  ax2.set_ylim(0, 1.15)

  # Señalar punto de cruce (crossover) de Thermal (N_th >= 64 -> a partir de medium)
  if "base" in valid_sizes and len(valid_sizes) > 1:
    ax1.axvline(0.5, color="#2ca02c", linestyle=":", linewidth=2)
    ax1.text(
      0.53,
      max(speedups) * 0.85 if speedups else 1.0,
      "Crossover Thermal\n($N_{th} \\geq 64$)\nbase: secuencial\nmedium+: paralelo",
      fontsize=8.5,
      color="#2ca02c",
      bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#2ca02c", alpha=0.9),
    )

  ax1.set_title(f"Escalabilidad por Tamaño (Gustafson) [{sky}]")
  lines1, labels1 = ax1.get_legend_handles_labels()
  lines2, labels2 = ax2.get_legend_handles_labels()
  ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

  fig.tight_layout()
  fig.savefig(out_dir / "03_gustafson_size_scaling.png", dpi=300)
  plt.close(fig)


def plot_04_boxplots(raw_rows: list[dict], out_dir: Path) -> None:
  """04: Boxplots de dispersión entre repeticiones por configuración y tamaño."""
  skies = _ordered_skies(raw_rows)
  if not skies:
    return
  sky = "isotropic" if "isotropic" in skies else skies[0]
  rows = [r for r in raw_rows if r["sky_model"] == sky]
  sizes = _ordered_sizes(rows)
  if not sizes:
    return

  n_sizes = len(sizes)
  ncols = 2 if n_sizes > 1 else 1
  nrows = (n_sizes + 1) // 2
  fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.8 * nrows), squeeze=False)
  axes_flat = axes.flatten()

  for idx, sz in enumerate(sizes):
    ax = axes_flat[idx]
    sz_rows = [r for r in rows if r["problem_size"] == sz]

    configs = []
    for impl in ("0_Secuencial_Python", "1_Secuencial_Cpp", "2_OpenMP_Cpp", "3_MPI_Cpp", "4_GPU_Cpp"):
      impl_rows = [r for r in sz_rows if r["impl"] == impl]
      if not impl_rows:
        continue
      pairs = sorted({(int(r["mpi_ranks"]), int(r["omp_threads"])) for r in impl_rows})
      for rk, th in pairs:
        vals = [
          float(r["t_total_s"])
          for r in impl_rows
          if int(r["mpi_ranks"]) == rk and int(r["omp_threads"]) == th
        ]
        if impl.startswith("0_"):
          short = "Py"
        elif impl.startswith("1_"):
          short = "C++ 1h"
        elif impl.startswith("2_"):
          short = f"OMP {th}h"
        elif impl.startswith("4_"):
          short = f"GPU {th}h"
        else:
          short = f"MPI {rk}r×{th}h"
        configs.append((short, vals))

    if configs:
      labels = [c[0] for c in configs]
      data = [c[1] for c in configs]
      ax.boxplot(data, tick_labels=labels, patch_artist=True)
      if any(v > 0 for vals in data for v in vals):
        ax.set_yscale("log")
      ax.tick_params(axis="x", rotation=30, labelsize=9.5)
      ax.tick_params(axis="y", labelsize=9.5)
    ax.set_title(f"Tamaño: {sz}", fontsize=12, fontweight="bold")
    if idx % ncols == 0:
      ax.set_ylabel("Tiempo total [s] (log)", fontsize=10.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

  for idx in range(n_sizes, len(axes_flat)):
    axes_flat[idx].set_visible(False)

  fig.suptitle(f"Dispersión entre repeticiones ({sky})", fontsize=14, fontweight="bold")
  fig.tight_layout(rect=[0, 0, 1, 0.96])
  fig.savefig(out_dir / "04_boxplots_dispersion.png", dpi=200)
  plt.close(fig)


def plot_05_model_breakdown(summary_rows: list[dict], out_dir: Path) -> None:
  """05: Desglose apilado por submodelo (View, Rad, Thermal) comparando modos."""
  sizes = _ordered_sizes(summary_rows)
  skies = _ordered_skies(summary_rows)

  labels, v_vals, r_vals, th_vals = [], [], [], []
  for sz in sizes:
    for sky in skies:
      cell_rows = [r for r in summary_rows if r["problem_size"] == sz and r["sky_model"] == sky]
      omp_rows = [r for r in cell_rows if r["impl"] == "2_OpenMP_Cpp"]
      cpp_rows = [r for r in cell_rows if r["impl"] == "1_Secuencial_Cpp"]
      mpi_rows = [r for r in cell_rows if r["impl"] == "3_MPI_Cpp"]
      py_rows = [r for r in cell_rows if r["impl"] == "0_Secuencial_Python"]

      if omp_rows:
        target = max(omp_rows, key=lambda r: int(r["omp_threads"]))
        tag = f"OMP {target['omp_threads']}h"
      elif cpp_rows:
        target = cpp_rows[0]
        tag = "C++ 1h"
      elif mpi_rows:
        target = min(mpi_rows, key=lambda r: float(r["t_total_median"]))
        tag = f"MPI {target['mpi_ranks']}r×{target['omp_threads']}h"
      elif py_rows:
        target = py_rows[0]
        tag = "Python"
      else:
        continue

      labels.append(f"{sz}\n{sky[:4]}.\n({tag})")
      v_vals.append(float(target["t_view_mean"]))
      r_vals.append(float(target["t_rad_mean"]))
      th_vals.append(float(target["t_thermal_mean"]))

  if not labels:
    return

  x = np.arange(len(labels))
  v_arr = np.array(v_vals)
  r_arr = np.array(r_vals)
  th_arr = np.array(th_vals)

  fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(labels)), 5.5))
  ax.bar(x, v_arr, label="Hipatia View (Geometría)", color="#4e79a7")
  ax.bar(x, r_arr, bottom=v_arr, label="Hipatia Rad (Onda Corta)", color="#f28e2b")
  ax.bar(x, th_arr, bottom=v_arr + r_arr, label="Hipatia Thermal (Onda Larga)", color="#e15759")

  ax.set_xticks(x)
  ax.set_xticklabels(labels)
  ax.set_ylabel("Tiempo medio por submodelo [s]")
  ax.set_title("Desglose por Submodelo: View vs Rad vs Thermal (Isotropic vs Anisotropic)")
  ax.grid(True, axis="y", linestyle="--", alpha=0.4)
  ax.legend()

  fig.tight_layout()
  fig.savefig(out_dir / "05_model_breakdown_stacked.png", dpi=300)
  plt.close(fig)


def plot_06_gpu_vs_cpu(summary_rows: list[dict], out_dir: Path) -> None:
  """06: OpenMP (max. hilos) vs GPU, desglose View/Rad/Thermal por tamaño y cielo."""
  if not any(r["impl"] == "4_GPU_Cpp" for r in summary_rows):
    return
  sizes = _ordered_sizes(summary_rows)
  skies = _ordered_skies(summary_rows)
  fig, axes = plt.subplots(1, len(skies), figsize=(7 * len(skies), 5.5), squeeze=False)
  parts = [("t_view_mean", "View", "#4e79a7"), ("t_rad_mean", "Rad", "#f28e2b"), ("t_thermal_mean", "Thermal", "#e15759")]
  for ax, sky in zip(axes[0], skies):
    xt, xl, base_x = [], [], 0.0
    for sz in sizes:
      cell = [r for r in summary_rows if r["problem_size"] == sz and r["sky_model"] == sky]
      omp = [r for r in cell if r["impl"] == "2_OpenMP_Cpp"]
      gpu = [r for r in cell if r["impl"] == "4_GPU_Cpp"]
      if not omp or not gpu:
        continue
      pair = [(f"OMP {max(int(r['omp_threads']) for r in omp)}h", max(omp, key=lambda r: int(r["omp_threads"]))),
              ("GPU", gpu[0])]
      for j, (tag, r) in enumerate(pair):
        xpos = base_x + j * 0.45
        bottom = 0.0
        for key, lab, col in parts:
          v = float(r[key])
          ax.bar(xpos, v, 0.4, bottom=bottom, color=col, label=lab if (base_x == 0 and j == 0) else None)
          bottom += v
        ax.text(xpos, bottom, f"{bottom:.1f}s", ha="center", va="bottom", fontsize=8)
        xt.append(xpos)
        xl.append(f"{tag}\n{sz}" if j == 0 else f"{tag}")
      base_x += 1.3
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("Tiempo medio [s]")
    ax.set_title(f"OpenMP vs GPU (RTX 5060) - {sky}")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
  fig.tight_layout()
  fig.savefig(out_dir / "06_gpu_vs_openmp.png", dpi=300)
  plt.close(fig)


# ---------------------------------------------------------------------------
# Gráficas del Tema 4 (Evaluación del rendimiento)
# ---------------------------------------------------------------------------
SIZE_COLORS = {"base": "#4e79a7", "medium": "#59a14f", "large": "#f28e2b", "xlarge": "#e15759"}
SKY_ES = {"isotropic": "isotrópico", "anisotropic": "anisotrópico"}
MPI_PAIR_COLORS = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#76b7b2", "#b07aa1"]


def _omp_threads(summary_rows: list[dict], sky: str | None = None) -> list[int]:
  return sorted({
    int(r["omp_threads"])
    for r in summary_rows
    if r["impl"] == "2_OpenMP_Cpp" and (sky is None or r["sky_model"] == sky)
  })


def _idx(summary_rows: list[dict]) -> dict:
  return {
    (r["impl"], r["sky_model"], r["problem_size"], int(r["mpi_ranks"]), int(r["omp_threads"])): r
    for r in summary_rows
  }


def _t(idx: dict, impl: str, sky: str, size: str, rk: int, th: int) -> float:
  r = idx.get((impl, sky, size, rk, th))
  return float(r["t_total_mean"]) if r else float("nan")


def plot_07_phase_breakdown(summary_rows: list[dict], out_dir: Path) -> None:
  """07: T = T_view + T_rad + T_thermal para las configuraciones principales, por tamaño (un PNG por cielo)."""
  idx = _idx(summary_rows)
  omp_max = max(_omp_threads(summary_rows) or [12])
  gpu_threads = sorted({
    int(r["omp_threads"]) for r in summary_rows if r["impl"] == "4_GPU_Cpp"
  })
  gpu_max = max(gpu_threads) if gpu_threads else omp_max
  mpi_pairs_present = sorted({
    (int(r["mpi_ranks"]), int(r["omp_threads"]))
    for r in summary_rows
    if r["impl"] == "3_MPI_Cpp"
  })
  configs = [
    ("Python", "0_Secuencial_Python", 1, 1),
    ("C++ 1h", "1_Secuencial_Cpp", 1, 1),
    (f"OMP {omp_max}h", "2_OpenMP_Cpp", 1, omp_max),
    (f"GPU+{gpu_max}h", "4_GPU_Cpp", 1, gpu_max),
  ]
  for rk, th in mpi_pairs_present:
    configs.append((f"MPI\n{rk}r×{th}h", "3_MPI_Cpp", rk, th))
  parts = [("t_view_mean", "view", "#4e79a7"), ("t_rad_mean", "rad", "#f28e2b"), ("t_thermal_mean", "thermal", "#e15759")]
  for sky in _ordered_skies(summary_rows):
    fig, axes = plt.subplots(2, 2, figsize=(max(14, 1.8 * len(configs)), 10))
    axes_flat = axes.flatten()
    for sub_idx, (ax, size) in enumerate(zip(axes_flat, SIZE_ORDER)):
      max_y = 0.0
      for j, (lab, impl, rk, th) in enumerate(configs):
        r = idx.get((impl, sky, size, rk, th))
        if not r:
          continue
        bottom = 0.0
        for key, name, col in parts:
          v = float(r[key])
          ax.bar(j, v, 0.65, bottom=bottom, color=col, label=name if (size == "base" and j == 0) else None)
          bottom += v
        tot = float(r["t_total_mean"])
        max_y = max(max_y, bottom, tot)
        ax.text(j, bottom + max_y * 0.015, f"{tot:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
      if max_y > 0:
        ax.set_ylim(0, max_y * 1.15)
      ax.set_xticks(range(len(configs)))
      ax.set_xticklabels([c[0] for c in configs], fontsize=9.5)
      ax.tick_params(axis="y", labelsize=9.5)
      ax.set_title(f"Tamaño: {size}", fontsize=12, fontweight="bold")
      ax.grid(True, axis="y", linestyle="--", alpha=0.4)
      if sub_idx % 2 == 0:
        ax.set_ylabel("Tiempo medio [s]", fontsize=10.5)
      if size == "base":
        ax.legend(fontsize=10, loc="upper left")
    fig.suptitle(f"Desglose de tiempos por fase ($T_{{view}} + T_{{rad}} + T_{{thermal}}$) — cielo {SKY_ES.get(sky, sky)}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / f"07_desglose_fases_{sky}.png", dpi=200)
    plt.close(fig)


def plot_08_speedup(summary_rows: list[dict], out_dir: Path) -> None:
  """08: Speedup algorítmico (T_cpp1/T_N) y absoluto (T_py/T_N) vs hilos OpenMP, con recta ideal S=N."""
  idx = _idx(summary_rows)
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  fig, axes = plt.subplots(1, len(skies), figsize=(7.5 * len(skies), 5.5), squeeze=False)
  for ax, sky in zip(axes[0], skies):
    omp_threads = _omp_threads(summary_rows, sky)
    sizes = _ordered_sizes([r for r in summary_rows if r["sky_model"] == sky])
    for size in sizes:
      t_py = _t(idx, "0_Secuencial_Python", sky, size, 1, 1)
      t_cpp = _t(idx, "1_Secuencial_Cpp", sky, size, 1, 1)
      alg_pts = [
        (n, t_cpp / t)
        for n in omp_threads
        for t in [_t(idx, "2_OpenMP_Cpp", sky, size, 1, n)]
        if not np.isnan(t_cpp) and not np.isnan(t) and t > 0
      ]
      abs_pts = [
        (n, t_py / t)
        for n in omp_threads
        for t in [_t(idx, "2_OpenMP_Cpp", sky, size, 1, n)]
        if not np.isnan(t_py) and not np.isnan(t) and t > 0
      ]
      if alg_pts:
        ax.plot([p[0] for p in alg_pts], [p[1] for p in alg_pts], "o-", color=SIZE_COLORS[size], label=f"{size}: algorítmico ($T_{{C++1}}/T_N$)")
      if abs_pts:
        ax.plot([p[0] for p in abs_pts], [p[1] for p in abs_pts], "s--", color=SIZE_COLORS[size], alpha=0.7, label=f"{size}: absoluto ($T_{{Py}}/T_N$)")
    if omp_threads:
      ax.plot([omp_threads[0], omp_threads[-1]], [omp_threads[0], omp_threads[-1]], "k:", linewidth=2, label="Ideal lineal ($S_N=N$)")
      ax.set_xticks(omp_threads)
    ax.set_xlabel("Hilos OpenMP ($N$)")
    ax.set_ylabel("Speedup $S_N$")
    ax.set_title(f"Speedup OpenMP - cielo {SKY_ES.get(sky, sky)}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, ncol=2)
  fig.tight_layout()
  fig.savefig(out_dir / "08_speedup_absoluto_algoritmico.png", dpi=300)
  plt.close(fig)


def _mpi_pairs(summary_rows: list[dict], sky: str) -> list[tuple[str, int, str]]:
  mpi_rows = [r for r in summary_rows if r["impl"] == "3_MPI_Cpp" and r["sky_model"] == sky]
  ranks_by_th: dict[int, set[int]] = {}
  for r in mpi_rows:
    ranks_by_th.setdefault(int(r["omp_threads"]), set()).add(int(r["mpi_ranks"]))
  common_th = sorted(th for th, rks in ranks_by_th.items() if 1 in rks and 2 in rks)
  return [
    (f"2r×{th}h vs 1r×{th}h", th, MPI_PAIR_COLORS[i % len(MPI_PAIR_COLORS)])
    for i, th in enumerate(common_th)
  ]


def _plot_omp_and_mpi(summary_rows: list[dict], out_dir: Path, fname: str, kind: str) -> None:
  """Fila superior: OpenMP vs hilos. Fila inferior: MPI rk=1 -> rk=2. kind: 'eff' (E_N) o 'par' (P)."""
  idx = _idx(summary_rows)
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  fig, axes = plt.subplots(2, len(skies), figsize=(7.5 * len(skies), 10), squeeze=False)
  for c, sky in enumerate(skies):
    ax = axes[0][c]
    omp_threads = _omp_threads(summary_rows, sky)
    sizes = _ordered_sizes([r for r in summary_rows if r["sky_model"] == sky])
    for size in sizes:
      t_cpp = _t(idx, "1_Secuencial_Cpp", sky, size, 1, 1)
      t1 = _t(idx, "2_OpenMP_Cpp", sky, size, 1, 1)
      pts = []
      for n in omp_threads:
        t = _t(idx, "2_OpenMP_Cpp", sky, size, 1, n)
        if np.isnan(t) or t <= 0:
          continue
        if kind == "eff":
          if not np.isnan(t_cpp):
            pts.append((n, t_cpp / (n * t)))
        else:
          if not np.isnan(t1):
            pts.append((n, t1 / t))
      if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=SIZE_COLORS[size], label=size)
    if kind == "eff":
      ax.axhline(1.0, color="k", linestyle=":", label="Ideal ($E_N=1$)")
      ax.set_ylabel("Eficiencia $E_N = T_{C++1}/(N\\cdot T_N)$")
      ax.set_ylim(0, 1.15)
      ax.set_title(f"Eficiencia OpenMP - {SKY_ES.get(sky, sky)}")
    else:
      if omp_threads:
        ax.plot([omp_threads[0], omp_threads[-1]], [omp_threads[0], omp_threads[-1]], "k:", label="Ideal ($P=N$)")
      ax.set_ylabel("Paralelabilidad $P = TP_1/TP_N$ (OpenMP 1h vs $N$h)")
      ax.set_title(f"Paralelabilidad OpenMP - {SKY_ES.get(sky, sky)}")
    ax.set_xlabel("Hilos OpenMP ($N$)")
    if omp_threads:
      ax.set_xticks(omp_threads)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[1][c]
    pairs = _mpi_pairs(summary_rows, sky)
    width = 0.76 / max(1, len(pairs))
    for j, (lab, th, col) in enumerate(pairs):
      vals = []
      valid_idx = []
      for s_i, size in enumerate(sizes):
        t1 = _t(idx, "3_MPI_Cpp", sky, size, 1, th)
        t2 = _t(idx, "3_MPI_Cpp", sky, size, 2, th)
        if np.isnan(t1) or np.isnan(t2) or t2 <= 0:
          continue
        p = t1 / t2
        vals.append(p / 2 if kind == "eff" else p)
        valid_idx.append(s_i)
      if not vals:
        continue
      xs = np.array(valid_idx, dtype=float) + (j - (len(pairs) - 1) / 2) * width
      bars = ax.bar(xs, vals, width, color=col, label=lab)
      for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1.0 if kind == "eff" else 2.0, color="k", linestyle=":", label="Ideal")
    ax.set_xticks(np.arange(len(sizes)))
    ax.set_xticklabels(sizes)
    ax.set_xlabel("Tamaño del problema")
    ax.set_ylabel("$E_N = P/2$ (MPI 1 → 2 ranks)" if kind == "eff" else "$P = TP_{1r}/TP_{2r}$ (MPI)")
    ax.set_title(f"{'Eficiencia' if kind == 'eff' else 'Paralelabilidad'} MPI - {SKY_ES.get(sky, sky)}")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(out_dir / fname, dpi=300)
  plt.close(fig)


def plot_09_efficiency(summary_rows: list[dict], out_dir: Path) -> None:
  """09: Eficiencia E_N = S_N/N para OpenMP y MPI (rk 1 vs 2)."""
  _plot_omp_and_mpi(summary_rows, out_dir, "09_eficiencia.png", "eff")


def plot_10_parallelizability(summary_rows: list[dict], out_dir: Path) -> None:
  """10: Paralelabilidad P = TP_1/TP_N frente a la propia ejecución con 1 unidad."""
  _plot_omp_and_mpi(summary_rows, out_dir, "10_paralelabilidad.png", "par")


def plot_11_amdahl(summary_rows: list[dict], out_dir: Path) -> None:
  """11: Curvas de Amdahl S_N <= 1/(s + (1-s)/N) con s estimada al máximo de hilos; cota 1/s por tamaño."""
  idx = _idx(summary_rows)
  skies = _ordered_skies(summary_rows)
  if not skies:
    return
  fig, axes = plt.subplots(1, len(skies), figsize=(7.5 * len(skies), 5.5), squeeze=False)
  for ax, sky in zip(axes[0], skies):
    omp_threads = _omp_threads(summary_rows, sky)
    sizes = _ordered_sizes([r for r in summary_rows if r["sky_model"] == sky])
    ns = np.linspace(1, max(32, max(omp_threads) if omp_threads else 12), 200)
    for size in sizes:
      t1 = _t(idx, "2_OpenMP_Cpp", sky, size, 1, 1)
      if np.isnan(t1) or t1 <= 0:
        continue
      pts = [
        (n, t1 / t)
        for n in omp_threads
        for t in [_t(idx, "2_OpenMP_Cpp", sky, size, 1, n)]
        if not np.isnan(t) and t > 0
      ]
      if not pts:
        continue
      n_max, s_max = pts[-1]
      if n_max > 1 and s_max > 0:
        s = (1 / s_max - 1 / n_max) / (1 - 1 / n_max)
        if s > 0:
          ax.plot(ns, 1 / (s + (1 - s) / ns), "-", color=SIZE_COLORS[size], label=f"{size}: $S$={s:.2f}, cota $1/S$={1 / s:.1f}x")
          ax.axhline(1 / s, color=SIZE_COLORS[size], linestyle=":", alpha=0.6)
      ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=SIZE_COLORS[size])
    if omp_threads:
      ax.set_xticks(omp_threads)
    ax.set_xlabel("Hilos OpenMP ($N$)")
    ax.set_ylabel("Speedup $S_N$ (vs OpenMP 1h)")
    ax.set_title(f"Ley de Amdahl - {SKY_ES.get(sky, sky)} (puntos = medidos)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(out_dir / "11_amdahl_curvas.png", dpi=300)
  plt.close(fig)


def main() -> int:
  parser = argparse.ArgumentParser(description="Genera gráficas PNG (300 DPI) del Bloque 5")
  parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
  parser.add_argument("--plots-dir", type=Path, default=REPO_ROOT / "benchmarks" / "plots")
  args = parser.parse_args()

  args.plots_dir.mkdir(parents=True, exist_ok=True)
  raw_rows = load_csv(args.results_dir / "raw_benchmarks.csv")
  summary_rows = load_csv(args.results_dir / "summary_benchmarks.csv")

  plot_01_language_gain(summary_rows, args.plots_dir)
  plot_02_amdahl(summary_rows, args.plots_dir)
  plot_03_gustafson(summary_rows, args.plots_dir)
  plot_04_boxplots(raw_rows, args.plots_dir)
  plot_05_model_breakdown(summary_rows, args.plots_dir)
  plot_06_gpu_vs_cpu(summary_rows, args.plots_dir)

  plot_07_phase_breakdown(summary_rows, args.plots_dir)
  plot_08_speedup(summary_rows, args.plots_dir)
  plot_09_efficiency(summary_rows, args.plots_dir)
  plot_10_parallelizability(summary_rows, args.plots_dir)
  plot_11_amdahl(summary_rows, args.plots_dir)

  print(f"Gráficas generadas correctamente en: {args.plots_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
