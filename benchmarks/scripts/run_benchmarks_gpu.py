#!/usr/bin/env python3
"""Benchmarks aislados de 4_GPU_Cpp (Híbrido CPU OpenMP + GPU CUDA) con upsert incremental."""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import sys
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmarks as engine  # noqa: E402


def _print_gpu_backend_banner() -> None:
  """Informa si libhipatia_native en 4_GPU_Cpp está activa con CUDA o en fallback CPU OpenMP."""
  dll = engine.native_library_for(engine.IMPL_GPU)
  if dll is None:
    return
  engine.register_dll_dirs([str(dll.parent)])
  try:
    lib = ctypes.CDLL(str(dll))
    if hasattr(lib, "hipatia_gpu_device_name"):
      lib.hipatia_gpu_device_name.argtypes = []
      lib.hipatia_gpu_device_name.restype = ctypes.c_char_p
      raw_name = lib.hipatia_gpu_device_name()
      dev_name = raw_name.decode("utf-8", errors="replace") if raw_name else "desconocido"
      print(f"[4_GPU_Cpp] Dispositivo detectado por librería nativa: {dev_name}", flush=True)
  except OSError:
    pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Ejecuta únicamente 4_GPU_Cpp (Híbrido CPU OpenMP + GPU CUDA en FP64) y fusiona/actualiza "
      "los resultados en raw_benchmarks.csv y summary_benchmarks.csv sin sobrescribir otras suites."
    )
  )
  engine.add_common_arguments(parser)
  parser.add_argument(
    "--omp-threads",
    nargs="+",
    type=int,
    default=None,
    help="Hilos OpenMP en host para Thermal y preparación CPU (por defecto: CPUs lógicas detectadas).",
  )
  parser.add_argument(
    "--profile-pcie",
    action="store_true",
    help="Activa HIPATIA_GPU_PROFILE=1 para reportar desglose PCIe (H2D/D2H) vs cómputo neto Kernel CUDA.",
  )
  args = parser.parse_args(argv)
  args.impls = [engine.IMPL_GPU]
  return args


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  if args.profile_pcie:
    os.environ["HIPATIA_GPU_PROFILE"] = "1"
  _print_gpu_backend_banner()
  return engine.run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
