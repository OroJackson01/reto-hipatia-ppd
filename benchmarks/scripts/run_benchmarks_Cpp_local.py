#!/usr/bin/env python3
"""Benchmarks locales exclusivos de C++: 1_Secuencial_Cpp y 2_OpenMP_Cpp (sin repetir Python)."""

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
      "Ejecuta únicamente 1_Secuencial_Cpp y 2_OpenMP_Cpp en nodo local y fusiona/actualiza "
      "los resultados en raw_benchmarks.csv y summary_benchmarks.csv conservando Python y MPI."
    )
  )
  engine.add_common_arguments(parser)
  parser.add_argument(
    "--impls",
    nargs="+",
    choices=engine.CPP_LOCAL_IMPLS,
    default=list(engine.CPP_LOCAL_IMPLS),
    help="Implementaciones C++ locales a medir (por defecto: 1_Secuencial_Cpp 2_OpenMP_Cpp).",
  )
  parser.add_argument(
    "--omp-threads",
    nargs="+",
    type=int,
    default=list(engine.DEFAULT_OMP_THREADS),
    help="Barrido de hilos OpenMP para 2_OpenMP_Cpp (por defecto: 1 2 4 8 12).",
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
