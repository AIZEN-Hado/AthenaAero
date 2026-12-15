import json
from pathlib import Path

import pytest

from athena.cli import main
from athena.data.alert_review import parse_review
from athena.metrics import audit_alerts


def test_cli_scores_alerts_against_reviewed_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    review = {
        "review_window_s": [0, 3600],
        "presence_intervals_s": [[600, 660], [1200, 1260], [1800, 1860]],
        "alert_times_s": [300, 610, 614, 1200, 1260, 2000],
    }
    monkeypatch.chdir(tmp_path)
    Path("review.json").write_text(json.dumps(review))
    main(["audit-alerts", "review.json"])
    path = Path(capsys.readouterr().out.strip())
    assert json.loads(path.with_name("review.json").read_text()) == review
    report = json.loads(path.read_text())
    assert report == pytest.approx(
        {
            "presence_episodes": 3,
            "alerted_episodes": 2,
            "missed_episodes": 1,
            "episode_recall": 2 / 3,
            "repeat_alerts": 1,
            "false_alerts": 3,
            "reviewed_negative_hours": 0.95,
            "false_alerts_per_negative_hour": 3 / 0.95,
            "median_first_alert_delay_s": 5,
            "max_first_alert_delay_s": 10,
        }
    )


def test_reports_missing_denominators() -> None:
    document = {
        "review_window_s": [0, 20],
        "presence_intervals_s": [[0, 20]],
        "alert_times_s": [3, 7],
    }
    positive = audit_alerts(*parse_review(json.dumps(document)))
    assert positive["episode_recall"] == 1
    assert positive["false_alerts_per_negative_hour"] is None

    document["presence_intervals_s"] = []
    negative = audit_alerts(*parse_review(json.dumps(document)))
    assert negative["episode_recall"] is None
    assert negative["median_first_alert_delay_s"] is None
    assert negative["false_alerts"] == 2
    assert negative["false_alerts_per_negative_hour"] == 360


def test_rejects_an_alert_outside_reviewed_time() -> None:
    review = json.dumps(
        {
            "review_window_s": [4, 8],
            "presence_intervals_s": [[4, 6]],
            "alert_times_s": [8],
        }
    )
    with pytest.raises(ValueError, match="half-open review window"):
        parse_review(review)
