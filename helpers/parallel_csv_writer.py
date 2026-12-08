"""
Shared helper for writing large dense CSV files faster than np.savetxt by
splitting the text-formatting work (CPU-bound, not I/O-bound) across
processes instead of doing it on a single core.
"""

import os
import multiprocessing as mp
import numpy as np

# Below this many total array elements (rows x columns), a single np.savetxt
# call is already fast enough that spinning up worker processes isn't worth
# it. Measured break-even is around 9-10M elements (~1.3-1.5s serial), where
# parallelizing already roughly halves the time.
# Cells needed to trigger parallel = MIN_ELEMENTS_FOR_PARALLEL / other_dimension
#
# - global_irradiance.csv is (8760 timesteps, n_cells):
#     5,000,000 / 8760  ~= 570 cells
# - weights_sky_patches.csv is (n_sky_patches, n_cells), and n_sky_patches
#   is ~1141 at 'high' resolution:
#     5,000,000 / 1141  ~= 4,380 cells
MIN_ELEMENTS_FOR_PARALLEL = 5_000_000


def _write_csv_chunk(args):
    """Format one row-chunk exactly like np.savetxt(fmt=fmt, delimiter=delimiter)
    and write it to its own temp file. Runs in a worker process."""
    data_chunk, fmt, delimiter, path = args
    with open(path, 'wb') as f:
        lines = [delimiter.join(fmt % v for v in row) for row in data_chunk]
        f.write('\n'.join(lines).encode('utf-8'))
        f.write(b'\n')
    return path


def savetxt_parallel(path, data, fmt, delimiter, header_bytes=b''):
    """
    Write `data` (2-D array) as a delimited text file, byte-for-byte
    identical to:
        with open(path, 'wb') as f:
            f.write(header_bytes)
            np.savetxt(f, data, fmt=fmt, delimiter=delimiter)
    but formats the rows across multiple processes when `data` is large
    enough to make that worthwhile. Falls back to plain np.savetxt for
    small arrays, or if multiprocessing raises for any reason.
    """
    if data.size >= MIN_ELEMENTS_FOR_PARALLEL and data.shape[0] > 1:
        try:
            n_workers = min(os.cpu_count() or 1, data.shape[0])
            chunks = np.array_split(data, n_workers, axis=0)
            tmp_paths = [f"{path}.part{i}.tmp" for i in range(n_workers)]
            with mp.Pool(n_workers) as pool:
                pool.map(_write_csv_chunk, [(c, fmt, delimiter, p) for c, p in zip(chunks, tmp_paths)])
            with open(path, 'wb') as out:
                out.write(header_bytes)
                for tmp_path in tmp_paths:
                    with open(tmp_path, 'rb') as part:
                        out.write(part.read())
                    os.remove(tmp_path)
            return
        except Exception:
            pass  # fall through to the single-process path below

    with open(path, 'wb', buffering=8 * 1024 * 1024) as f:
        f.write(header_bytes)
        np.savetxt(f, data, fmt=fmt, delimiter=delimiter)
