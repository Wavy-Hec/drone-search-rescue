"""Make the figures and the text summary of a survey run again. Needs only numpy and matplotlib.

python scripts/plot_survey.py runs/<name> --theme dark
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_lab.plotting import make_all_plots
from drone_lab.survey_summary import format_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run folder of survey_map.py or synthetic_survey.py.")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    if not (run_dir / "map_meta.json").exists():
        parser.error(f"{run_dir} is not a survey run directory (no map_meta.json)")
    figures = make_all_plots(run_dir, theme=args.theme)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        text = format_summary(json.loads(summary_path.read_text()))
        (run_dir / "summary.txt").write_text(text)
        print(text)
    for path in figures:
        print(f"[plot_survey] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
