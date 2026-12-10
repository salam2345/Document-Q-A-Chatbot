import json

from plot_results import latest_runs, plot_per_question, plot_scores, to_number


def make_run(config, accuracy, correct_flags):
    return {
        "summary": {
            "config": config,
            "accuracy": accuracy,
            "retrieval_hit_rate": "80%",
            "refusal_accuracy": "n/a",
        },
        "results": [{"id": i + 1, "correct": flag} for i, flag in enumerate(correct_flags)],
    }


def test_to_number():
    assert to_number("76%") == 76.0
    assert to_number("n/a") == 0.0


def test_latest_runs_keeps_newest_file_per_config(tmp_path):
    (tmp_path / "20260101-000000_baseline.json").write_text(json.dumps(make_run("baseline", "40%", [True])))
    (tmp_path / "20260102-000000_baseline.json").write_text(json.dumps(make_run("baseline", "52%", [True])))
    (tmp_path / "20260102-000000_improved.json").write_text(json.dumps(make_run("improved", "76%", [True])))

    runs = latest_runs(tmp_path)

    assert runs["baseline"]["summary"]["accuracy"] == "52%"
    assert runs["improved"]["summary"]["accuracy"] == "76%"


def test_charts_are_written(tmp_path):
    runs = {
        "baseline": make_run("baseline", "50%", [True, False]),
        "improved": make_run("improved", "100%", [True, True]),
    }
    plot_scores(runs, tmp_path / "scores.png")
    plot_per_question(runs, tmp_path / "per_question.png")

    assert (tmp_path / "scores.png").stat().st_size > 0
    assert (tmp_path / "per_question.png").stat().st_size > 0
