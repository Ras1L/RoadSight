from pathlib import Path

from presentation.main_window import MainWindow


def test_model_weights_path_is_project_root_relative(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    project_root = Path(__file__).resolve().parents[1]
    assert MainWindow._model_weights_path() == (
        project_root / "model" / "exp1" / "best.pt"
    )