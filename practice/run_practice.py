"""Command-line entry point for the student practice."""

from __future__ import annotations

import argparse
from pathlib import Path

from practice.infrastructure.runner import run_practice


def _parse_args():
  parser = argparse.ArgumentParser(
    description='Ejecuta secuencialmente los tres modelos y valida sus resultados.')
  parser.add_argument(
    '--sky-model', choices=('isotropic', 'anisotropic'), default='isotropic',
    help='Selecciona el cielo de Rad y Thermal; anisotropic usa Perez en Rad.')
  parser.add_argument(
    '--problem-size', '--size', dest='problem_size',
    choices=('base', 'medium', 'large', 'xlarge'), default='base',
    help='Selecciona el tamaño del problema para estudios de escalabilidad (base, medium, large, xlarge).')
  parser.add_argument(
    '--report', type=Path, default=Path(__file__).parent / 'outputs' / 'report.json')
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  run = run_practice(
    sky_model=args.sky_model,
    problem_size=args.problem_size,
    report_path=args.report,
  )

  print('\nVALIDACIÓN')
  for check in run.validation.checks:
    result = 'OK' if check.passed else 'ERROR'
    error = '' if check.maximum_absolute_error is None else (
      f' (error máximo: {check.maximum_absolute_error:.3e})')
    print(f'  [{result:5}] {check.name}: {check.details}{error}')

  print(f'  Informe:               {args.report.resolve()}')
  print(f'\nRESULTADO GLOBAL: {"CORRECTO" if run.validation.passed else "INCORRECTO"}')
  if not run.validation.passed:
    raise SystemExit(1)


if __name__ == '__main__':
  main()

