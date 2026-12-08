import numpy as np

from helpers.parallel_csv_writer import savetxt_parallel


def _savetxt_sparse_aware(path, matrix, fmt, header):
    """
    Write a dense CSV identical to np.savetxt(matrix, fmt=fmt), but skip
    formatting for cells that are exactly zero (view factors are typically
    ~98% zero, since most cell pairs cannot see each other). Only the nonzero
    cells go through the fmt conversion; zero cells reuse one pre-formatted
    string. Output is byte-identical to np.savetxt, just faster to build.
    """
    n_rows, n_cols = matrix.shape
    zero_str = fmt % 0.0
    lines = [header]
    for i in range(n_rows):
        row = matrix[i]
        nz = np.flatnonzero(row)
        if nz.size == 0:
            lines.append(','.join([zero_str] * n_cols))
            continue
        row_strs = [zero_str] * n_cols
        for j in nz:
            row_strs[j] = fmt % row[j]
        lines.append(','.join(row_strs))
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
        f.write('\n')


def save_view_outputs(district, output_path):
    """
    Write five csv files into output_path:
      - view_factors_ref.csv               view factors between every pair of cells, plus the
                                       Sink and Sky columns, rounded to 4 decimals
      - cosine_zenith_sky_patches.csv  cos(zenith) of each sky patch, one row per patch
      - weights_sky_patches.csv        sky patch weights, one row per sky patch and one
                                       column per cell
      - viewed_surfaces.csv            what each cell sees in each patch (sky, sink, self, the id
                                       of the cell hit, or none for a shared-wall cell), one row
                                       per patch (Patch_ID first) and one column per cell
      - transmissivity_patches_ref.csv     transmissivity of each cell along each patch, same layout

    :param district:    District with the view factors and the patch data already calculated.
    :param output_path: Folder the csv files are written to.
    """

    output_path.mkdir(parents=True, exist_ok=True)
    view_factors_obj = district.urban_surfaces_view_factors
    patches = district.patches_data['patch_data']

    # Keep cell order stable for weight exports and column headers.
    viewed_columns = []
    cells_in_order = []
    for urban_surface in district.urban_surfaces:
        cells = urban_surface.cells
        for cell in cells:
            viewed_columns.append(cell.id)
            cells_in_order.append(cell)

    # Prepare view factors data
    view_factors = view_factors_obj.values
    surface_index = view_factors_obj.surface_index

    # Reconstruct column headers in the correct order:
    # Sort cell indices, then add Sink and Sky at the end
    cell_columns = []
    for cell_id, idx in surface_index.items():
        if cell_id not in ['Sink', 'Sky']:
            cell_columns.append((idx, cell_id))
    # Sort by index to maintain correct order
    cell_columns.sort(key=lambda x: x[0])
    vf_columns = [col[1] for col in cell_columns] + ['Sink', 'Sky']

    # Round values first to reduce memory usage
    view_factors_rounded = np.round(view_factors, 4)

    # Save view factors directly. The matrix is typically ~98% zero (most cell
    # pairs cannot see each other), so a sparse-aware writer that only formats
    # nonzero cells is used instead of np.savetxt, which formats every cell.
    _savetxt_sparse_aware(output_path / 'view_factors_ref.csv', view_factors_rounded, '%.4f',
                          ','.join(str(c) for c in vf_columns))

    # Save sky patches metadata with cosZenith
    patches_data = district.patches_data
    patch_elevations = patches[:, 2].astype(float)
    sky_mask = patch_elevations > 0.0
    sky_indices = np.where(sky_mask)[0]

    cosine_zenith_patches = patches_data['cosine_zenith_patches']
    sky_patches_array = np.column_stack([
        patches[sky_indices, 0].astype(int),
        cosine_zenith_patches[sky_indices].astype(float),
    ])
    np.savetxt(output_path / 'cosine_zenith_sky_patches.csv', sky_patches_array, fmt='%d,%.6f', delimiter=',',
               header='Patch_ID,cosZenith', comments='')

    # Save weights_sky_patches with rows = sky patches and columns = cell ids
    weights_sky_patches = np.column_stack([cell.weights_sky_patches for cell in cells_in_order])
    header_bytes = (','.join(viewed_columns) + '\n').encode('utf-8')
    savetxt_parallel(output_path / 'weights_sky_patches.csv', weights_sky_patches, fmt='%.6f', delimiter=',',
                     header_bytes=header_bytes)

    # Save what every cell sees in every patch (labels) and the transmissivity along it, rows = all the patches (sky
    # and sink) and columns = cell ids, for validations. A hit stores the flat index of the cell hit, written here as
    # its cell id
    patch_ids = patches[:, 0].astype(int)
    labels = np.empty((len(patch_ids), len(cells_in_order)), dtype=object)
    for j, cell in enumerate(cells_in_order):
        labels[:, j] = [viewed_columns[v] if isinstance(v, (int, np.integer)) else str(v).lower()
                        for v in cell.viewed_surfaces]
    with open(output_path / 'viewed_surfaces.csv', 'w') as f:
        f.write('Patch_ID,' + ','.join(viewed_columns) + '\n')
        f.write('\n'.join(f'{patch_id},' + ','.join(row) for patch_id, row in zip(patch_ids, labels)) + '\n')

    transmissivity_patches = np.column_stack([patch_ids] + [cell.transmissivity_patches for cell in cells_in_order])
    savetxt_parallel(output_path / 'transmissivity_patches_ref.csv', transmissivity_patches, fmt='%.6g', delimiter=',',
                     header_bytes=('Patch_ID,' + ','.join(viewed_columns) + '\n').encode('utf-8'))
