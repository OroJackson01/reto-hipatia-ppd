#!/usr/bin/env python3
"""Benchmarks locales en un solo nodo: Python, C++ secuencial y OpenMP (excluye MPI y GPU)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmarks as engine  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Suite local en un solo nodo: 0_Secuencial_Python, 1_Secuencial_Cpp y 2_OpenMP_Cpp "
      "(excluye 3_MPI_Cpp y 4_GPU_Cpp; fusiona resultados en raw_benchmarks.csv y summary_benchmarks.csv)."
    )
  )
  engine.add_common_arguments(parser)
  parser.add_argument(
    "--impls",
    nargs="+",
    choices=engine.LOCAL_IMPLS,
    default=list(engine.LOCAL_IMPLS),
    help="Implementaciones locales a ejecutar (por defecto: las tres locales).",
  )
  parser.add_argument(
    "--omp-threads",
    nargs="+",
    type=int,
    default=list(engine.DEFAULT_OMP_THREADS),
    help="Barrido de hilos OpenMP para 2_OpenMP_Cpp (por defecto: 1 2 4 8 12).",
  )
  parser.add_argument(
    "--python-reps",
    type=int,
    default=None,
    help="Repeticiones específicas para 0_Secuencial_Python (por defecto = --reps).",
  )
  parser.add_argument(
    "--skip-slow-python",
    action="store_true",
    help="Omite 0_Secuencial_Python en tamaño xlarge.",
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
