"""Shared helpers for tabular (CSV and Excel) extraction."""

from typing import Any, Dict, List, Tuple


def _is_numeric_string(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _looks_like_header(row: List[str]) -> bool:
    """Heuristic: a row is a header if it has at least one non-empty non-numeric cell."""
    non_empty = [cell for cell in row if cell]
    if not non_empty:
        return False
    return any(not _is_numeric_string(cell) for cell in non_empty)


def normalize_table_rows(
    raw_rows: List[Tuple[int, List[Any]]],
) -> Tuple[List[str], List[Tuple[int, Dict[str, str], str]]]:
    """Identify headers and build structured row records from (row_number, cells).

    Returns (headers, [(row_number, row_data, formatted_text), ...]).
    """
    if not raw_rows:
        return [], []

    first_row_num, first_raw_cells = raw_rows[0]
    first_cells = [str(c).strip() if c is not None else "" for c in first_raw_cells]

    if len(raw_rows) > 1 and _looks_like_header(first_cells):
        headers = [
            cell if cell else f"column_{idx + 1}"
            for idx, cell in enumerate(first_cells)
        ]
        data_rows = raw_rows[1:]
    else:
        col_count = max(len(cells) for _, cells in raw_rows)
        headers = [f"column_{idx + 1}" for idx in range(col_count)]
        data_rows = raw_rows

    structured: List[Tuple[int, Dict[str, str], str]] = []
    for row_num, cells in data_rows:
        str_cells = [str(c).strip() if c is not None else "" for c in cells]
        if not any(str_cells):
            continue

        row_dict: Dict[str, str] = {}
        parts: List[str] = []
        width = max(len(headers), len(str_cells))
        for idx in range(width):
            header = headers[idx] if idx < len(headers) else f"column_{idx + 1}"
            value = str_cells[idx] if idx < len(str_cells) else ""
            row_dict[header] = value
            if value:
                parts.append(f"{header}: {value}")

        if parts:
            structured.append((row_num, row_dict, " | ".join(parts)))

    # Edge case: single-row header-only table
    if not structured and len(raw_rows) == 1 and any(first_cells):
        headers = [
            cell if cell else f"column_{idx + 1}"
            for idx, cell in enumerate(first_cells)
        ]
        row_dict = {h: h for h in headers}
        structured.append((first_row_num, row_dict, " | ".join(headers)))

    return headers, structured
