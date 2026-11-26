import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "results" / "usability" / "results_template.csv"


def test_usability_results_template_has_required_columns():
    required = [
        "participant_id",
        "date",
        *(column
          for task in range(1, 8)
          for column in (
              f"task{task}_completed",
              f"task{task}_time_s",
              f"task{task}_errors",
              f"task{task}_quotes",
          )),
        *(f"sus_q{item}" for item in range(1, 11)),
        "sus_score",
        "notes",
    ]
    with TEMPLATE.open("r", encoding="utf-8", newline="") as handle:
        columns = next(csv.reader(handle))
    assert list(columns) == required
