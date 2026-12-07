#!/usr/bin/env python3
"""Benchmarks aislados de 3_MPI_Cpp (local o distribuido vía mpiexec sobre Tailscale)."""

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
      "Ejecuta únicamente 3_MPI_Cpp (MPI + OpenMP) de forma aislada, compatible con clúster "
      "multinodo sobre Tailscale (--hostfile, --hosts, --mpi-extra-args) y fusionando resultados "
      "en raw_benchmarks.csv y summary_benchmarks.csv."
    )
  )
  engine.add_common_arguments(parser)
  engine.add_mpi_arguments(parser, default_omp_threads=None)
  args = parser.parse_args(argv)
  args.impls = [engine.IMPL_MPI]

  # --hosts "ip1:1,ip2:1" fija 2 slots: cada valor de --mpi-ranks se ajusta a ellos (ranks=1 usa
  # solo el primer host) y los que excedan los slots se descartan en vez de lanzar mal el lote.
  slots = engine.total_host_slots(args.hosts)
  if args.hosts and slots is not None:
    valid = [r for r in args.mpi_ranks if 1 <= r <= slots]
    dropped = [r for r in args.mpi_ranks if r not in valid]
    if dropped:
      print(
        f"AVISO: --mpi-ranks {dropped} excede los {slots} slots de --hosts '{args.hosts}'; se omiten.",
        file=sys.stderr,
        flush=True,
      )
    if not valid:
      parser.error(f"ningún valor de --mpi-ranks cabe en los {slots} slots de --hosts '{args.hosts}'.")
    args.mpi_ranks = valid
  return args


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
