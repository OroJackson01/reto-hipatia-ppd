#!/usr/bin/env python3
"""Benchmarks exclusivos de 0_Secuencial_Python con fusión incremental en los CSV comunes."""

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
      "Ejecuta únicamente 0_Secuencial_Python y fusiona/actualiza sus mediciones "
      "en raw_benchmarks.csv y summary_benchmarks.csv sin borrar C++ ni MPI."
    )
  )
  engine.add_common_arguments(parser)
  parser.add_argument(
    "--skip-slow-python",
    action="store_true",
    help="Omite 0_Secuencial_Python en tamaño xlarge.",
  )
  args = parser.parse_args(argv)
  args.impls = [engine.IMPL_PY]
  args.omp_threads = [1]
  args.python_reps = None
  return args


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
