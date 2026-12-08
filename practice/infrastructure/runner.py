"""Fixed end-to-end runner: load, delegate execution, collect and validate."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from practice.infrastructure.contracts import PracticeRun
from practice.infrastructure.input_loader import load_practice_inputs
from practice.infrastructure.validation import validate_results
from practice.student.execution import execute_models


def run_practice(
    *,
    sky_model: str = 'isotropic',
    problem_size: str = 'base',
    report_path: Path | None = None,
) -> PracticeRun:
  """Run loading, student code and validation as separate phases.

  This is the assignment's main function, but it contains no model. Its only
  call into student-editable code is ``execute_models(inputs)``.
  """
  # Fixed phase 1: load captures and rebuild input objects.
  inputs = load_practice_inputs(sky_model=sky_model, problem_size=problem_size)

  # This call is the deliberate boundary between fixed infrastructure and the
  # code students may optimise, parallelise or distribute.
  results = execute_models(inputs)

  # Fixed phase 2: validate returned values rather than files that student code
  # could write directly into the golden-reference directories.
  validation = validate_results(results, sky_model=sky_model, problem_size=problem_size)

  run = PracticeRun(
    results=results,
    validation=validation,
  )
  if report_path is not None:
    # The report records correctness only. Students must design their own
    # measurements and performance metrics separately.
    _write_report(run, Path(report_path), sky_model, problem_size)
  return run


def _write_report(run: PracticeRun, path: Path, sky_model: str, problem_size: str = 'base') -> None:
  path = path.resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  document = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'sky_model': sky_model,
    'problem_size': problem_size,
    'passed': run.validation.passed,
    'checks': [asdict(check) for check in run.validation.checks],
  }
  encoded = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
  path.write_text(encoded, encoding='utf-8')


__all__ = ['run_practice']

