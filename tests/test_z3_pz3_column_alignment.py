"""Native Tk regression: PZ3 headers, counters and status cells share one grid."""
from test_z3_simple_views import native, fixture_plates


def column_geometry(host):
    groups = [
        [*host.gold_export_filter_rows, host.gold_export_filter_total_row],
        [*host.gold_export_source_rows, host.gold_export_source_total_row],
    ]
    result = []
    for rows in groups:
        table = rows[0]['frame'].master
        header = table.grid_slaves(row=0, column=0)[0]
        result.append({'header': {
            str(column): (header.winfo_rootx() + header.grid_bbox(column, 0)[0],
                          header.grid_bbox(column, 0)[2])
            for column in (2, 3, 4)}, 'rows': [{
                key: (row[key].winfo_rootx(), row[key].winfo_width())
                for key in ('plate_label', 'char_label', 'badge')
            } for row in rows]})
    return result


def assert_columns_aligned(geometry):
    rows = [row for group in geometry for row in group['rows']]
    for key in ('plate_label', 'char_label', 'badge'):
        assert len({tuple(row[key]) for row in rows}) == 1, (key, rows)
    for group in geometry:
        for column, key in ((2, 'plate_label'), (3, 'char_label'), (4, 'badge')):
            hx, hw = group['header'][str(column)]
            x, width = group['rows'][0][key]
            assert abs((hx + hw / 2) - (x + width / 2)) <= 1, (column, hx, hw, x, width)


def test_counters_and_badges_align_after_resize_and_content_change(native, tmp_path):
    root, host, _ = native
    path, metadata = fixture_plates(tmp_path)
    host.preview_dir_var.set(str(path)); host.preview_metadata = metadata
    host._ensure_dataset_tab_built(); host._select_subtab(host.tab_dataset)
    host._refresh_pz3_dataset_mode_ui(); root.update()
    for width in (1536, 1200, 1920):
        root.geometry(f'{width}x900+0+0'); root.update()
        assert_columns_aligned(column_geometry(host))
    # Presentation-only values: no annotations, counters or scoring are persisted.
    host.gold_export_filter_rows[0]['char_label'].configure(text='60000')
    host.gold_export_source_rows[0]['badge'].configure(text='POMINIĘTE')
    root.update()
    assert_columns_aligned(column_geometry(host))
