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

    ax1.plot(threads, speedups, marker="o", linewidth=2, label=sz)
    ax2.plot(threads, effs, marker="s", linewidth=2, label=sz)

  ideal_x = np.linspace(1, max_t, 50)
  ax1.plot(ideal_x, ideal_x, "k--", alpha=0.6, label="Ideal ($S_N = N$)")
  ax1.set_title(f"Escalabilidad Fuerte: Speedup ($S_N$) [{sky}]")
  ax1.set_xlabel("Hilos OpenMP ($N$)")
  ax1.set_ylabel("Speedup Paralelo ($T_{1h} / T_{Nh}$)")
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend()

  ax2.axhline(1.0, color="k", linestyle="--", alpha=0.6, label="Ideal ($E_N = 1.0$)")
  ax2.set_title(f"Eficiencia Paralela ($E_N = S_N / N$) [{sky}]")
  ax2.set_xlabel("Hilos OpenMP ($N$)")
  ax2.set_ylabel("Eficiencia ($E_N$)")
  ax2.set_ylim(0, 1.15)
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
  fig, axes = plt.subplots(1, n_sizes, figsize=(4.5 * max(1, n_sizes), 5), squeeze=False)

  for idx, sz in enumerate(sizes):
    ax = axes[0, idx]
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
      ax.tick_params(axis="x", rotation=35)
    ax.set_title(f"Tamaño: {sz}")
    ax.set_ylabel("Tiempo total [s] (log)" if idx == 0 else "")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

  fig.suptitle(f"Dispersión entre Repeticiones ({sky})", fontsize=12)
  fig.tight_layout()
  fig.savefig(out_dir / "04_boxplots_dispersion.png", dpi=300)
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

  print(f"6 gráficas generadas correctamente en: {args.plots_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
