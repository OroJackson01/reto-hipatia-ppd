#!/usr/bin/env python3
"""Suite combinada (local + MPI, excluyendo 4_GPU_Cpp por defecto) sobre el motor común."""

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
    description="Suite completa de Benchmarks Hipatia (locales + 3_MPI_Cpp; excluye 4_GPU_Cpp por defecto)."
  )
  engine.add_common_arguments(parser)
  parser.add_argument(
    "--impls",
    nargs="+",
    choices=engine.ALL_IMPLS,
    default=list(engine.DEFAULT_IMPLS_NO_GPU),
    help="Implementaciones a ejecutar (por defecto omite 4_GPU_Cpp).",
  )
  parser.add_argument(
    "--skip-slow-python",
    action="store_true",
    help="Omite 0_Secuencial_Python en tamaño xlarge.",
  )
  parser.add_argument(
    "--python-reps",
    type=int,
    default=None,
    help="Repeticiones específicas para 0_Secuencial_Python (por defecto = --reps).",
  )
  engine.add_mpi_arguments(parser, default_omp_threads=None)
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
