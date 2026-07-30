"""Build JSON-ready chart payloads for time-series answers.

No plotting library involved — this just shapes x/y data into a small,
consistent dict that a frontend (or a future UI for this project) can feed
straight into whatever charting library it likes.
"""

from __future__ import annotations

from typing import Any


def build_line_chart_payload(
    title: str,
    x_values: list[Any],
    y_values: list[float],
    y_label: str | None = None,
    source: str | None = None,
) -> dict:
    """Build a JSON-ready line chart payload from parallel x/y lists.

    `x_values` and `y_values` must be the same length — typically dates or
    years for `x_values`, and the corresponding numeric readings for
    `y_values`.

    Returns:
        {
            "type": "line",
            "title": title,
            "x": [...],
            "y": [...],
            "y_label": y_label,
            "source": source,
        }
    """
    if len(x_values) != len(y_values):
        raise ValueError(
            f"x_values and y_values must be the same length (got {len(x_values)} and {len(y_values)})."
        )

    return {
        "type": "line",
        "title": title,
        "x": list(x_values),
        "y": list(y_values),
        "y_label": y_label,
        "source": source,
    }
