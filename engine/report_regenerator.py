import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import json
from pathlib import Path
from typing import Any, Dict, Optional

from html_report_generator import (HTMLReportGenerator, _names, axis_rows, even_axes_title, text_metric_lines,
                                   text_verdict_lines, text_video_lines)


REQUIRED_TOP_LEVEL_KEYS = ("video1", "video2", "comparison")
REQUIRED_VIDEO_KEYS = ("filename", "metadata")


class InvalidReportError(ValueError):
    """Raised when a comparison report JSON is malformed or missing required fields."""


def _validate_report(data: Any) -> Dict[str, Any]:
    """Validate the top-level structure of a comparison report.

    Returns the validated dict, or raises InvalidReportError with a clear message
    instead of crashing later with a KeyError deep in rendering code.
    """
    if not isinstance(data, dict):
        raise InvalidReportError(
            f"Report root must be a JSON object, got {type(data).__name__}"
        )
    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in data]
    if missing:
        raise InvalidReportError(
            f"Report is missing required top-level keys: {missing}"
        )
    for vk in ("video1", "video2"):
        v = data[vk]
        if not isinstance(v, dict):
            raise InvalidReportError(f"'{vk}' must be an object, got {type(v).__name__}")
        v_missing = [k for k in REQUIRED_VIDEO_KEYS if k not in v]
        if v_missing:
            raise InvalidReportError(
                f"'{vk}' is missing required keys: {v_missing}"
            )
        meta = v.get("metadata")
        if not isinstance(meta, dict) or "video" not in meta:
            raise InvalidReportError(
                f"'{vk}.metadata.video' is required"
            )
    if not isinstance(data["comparison"], dict):
        raise InvalidReportError("'comparison' must be an object")
    return data


def _write_video_summary(f, video_data: Dict[str, Any], label: str, score_override: Optional[float] = None,
                         comparison: Optional[Dict[str, Any]] = None, name: Optional[str] = None) -> None:
    score = score_override if score_override is not None else video_data.get('total_score')
    f.write("\n".join(text_video_lines(video_data, label, score, comparison, name=name)) + "\n")


def _write_wrapped_list(f, title: str, items: list, bullet: str = "•") -> None:
    f.write(f"{title}\n")
    f.write("-" * 70 + "\n")
    for item in items:
        if len(item) > 68:
            words = item.split()
            line = f"{bullet} "
            for word in words:
                if len(line) + len(word) > 68:
                    f.write(f"{line}\n")
                    line = "  " + word + " "
                else:
                    line += word + " "
            if line.strip():
                f.write(f"{line.strip()}\n")
        else:
            f.write(f"{bullet} {item}\n")
    f.write("\n")


def regenerate_reports(json_path: Path, reports_dir: Path) -> None:
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InvalidReportError(f"Report at {json_path} is not valid JSON: {e}") from e
    data = _validate_report(raw)
    comparison = data["comparison"]

    # A saved result is the source of truth: its own averages are kept. Only a report that has none gets
    # the average of its compared (active) axes, never the inactive axis's placeholder.
    active = [a for a in axis_rows(comparison) if a["active"]]
    if active and comparison.get("axis_avg_score_v1") is None and comparison.get("axis_avg_score_v2") is None:
        axis_avg_v1 = sum(a.get("score_v1", 0) for a in active) / len(active)
        axis_avg_v2 = sum(a.get("score_v2", 0) for a in active) / len(active)
        comparison["axis_avg_score_v1"] = axis_avg_v1
        comparison["axis_avg_score_v2"] = axis_avg_v2
        data["comparison"] = comparison

        data["video1"]["total_score"] = axis_avg_v1
        data["video2"]["total_score"] = axis_avg_v2
        data["video1"]["video_quality_score"] = axis_avg_v1
        data["video2"]["video_quality_score"] = axis_avg_v2

    # Rewrite JSON
    json_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    # HTML report
    html_path = reports_dir / "comparison_report.html"
    HTMLReportGenerator().generate_report(
        data,
        output_path=str(html_path),
        video1_path=str(data["video1"]["filename"]),
        video2_path=str(data["video2"]["filename"]),
    )

    # Text report
    txt_path = reports_dir / "comparison_report.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("4K VIDEO COMPARATOR REPORT\n")
        f.write("=" * 70 + "\n\n")

        v1 = data["video1"]
        v2 = data["video2"]
        names = _names(data)
        _write_video_summary(f, v1, "VIDEO 1", score_override=comparison.get("axis_avg_score_v1"), comparison=comparison,
                             name=names["video1"])
        _write_video_summary(f, v2, "VIDEO 2", score_override=comparison.get("axis_avg_score_v2"), comparison=comparison,
                             name=names["video2"])

        # Same verdict and metric wording as the main text report, read from the result's own fields.
        f.write("\n".join(text_verdict_lines(data)) + "\n")
        f.write("\n".join(text_metric_lines(data)) + "\n")

        hdr_warnings = comparison.get("hdr_warnings", [])
        if hdr_warnings:
            _write_wrapped_list(f, "⚠️  HDR QUALITY WARNINGS:", hdr_warnings)

        tradeoffs = comparison.get("tradeoffs", [])
        if tradeoffs:
            _write_wrapped_list(f, f"{even_axes_title(comparison).upper()}:", tradeoffs)


if __name__ == "__main__":
    import argparse

    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Regenerate HTML/TXT reports from a comparison_report.json")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Path to comparison_report.json (default: <project>/reports/comparison_report.json, falling back to <project>/comparison_report.json)",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Directory to write regenerated reports to (default: same directory as the JSON file)",
    )
    args = parser.parse_args()

    if args.json is not None:
        json_path = args.json
        reports_dir = args.reports_dir or json_path.parent
    else:
        reports_dir = args.reports_dir or (project_root / "reports")
        json_path = reports_dir / "comparison_report.json"
        if not json_path.exists():
            json_path = project_root / "comparison_report.json"
            reports_dir = args.reports_dir or json_path.parent

    if not json_path.exists():
        raise SystemExit(f"Report JSON not found: {json_path}")
    reports_dir.mkdir(parents=True, exist_ok=True)
    regenerate_reports(json_path, reports_dir)
