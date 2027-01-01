import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

import run
from src import device

PROJECT = Path(__file__).resolve().parent.parent


def call(*words):
    return subprocess.run([sys.executable, "run.py", *words], cwd=PROJECT,
                          capture_output=True, text=True, encoding="utf-8")


def test_without_a_step_it_lists_the_commands():
    result = call()
    assert result.returncode == 0
    assert "python run.py check" in result.stdout


def test_a_wrong_photo_name_says_what_to_do(monkeypatch):
    monkeypatch.setattr(run, "model_path", lambda recipe: None)
    monkeypatch.setattr(run, "load_model", lambda path, device: None)
    try:
        run.step_predict(["missing.jpg"])
    except SystemExit as stop:
        assert "no file called missing.jpg" in str(stop)
        assert "predict data/dataset-resized/glass/glass1.jpg" in str(stop)
    else:
        raise AssertionError("it should have stopped")


def test_every_step_leads_to_the_next_one():
    seen, step = [], "check"
    while step in run.NEXT_STEP:
        seen.append(step)
        step = run.NEXT_STEP[step]
    assert seen == ["check", "data", "filters", "shapes", "train plain",
                    "train augmented", "evaluate"]
    assert step == "predict my.jpg"


def test_a_photo_with_a_hidden_ending_is_listed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("my.jpg.jpg").touch()
    monkeypatch.setattr(run, "load_trained_model", lambda device: None)
    with pytest.raises(SystemExit, match="my.jpg.jpg"):
        run.step_predict(["my.jpg"])


def test_a_damaged_photo_is_explained(tmp_path, monkeypatch):
    photo = tmp_path / "half.jpg"
    Image.effect_noise((200, 200), 90).save(photo)
    photo.write_bytes(photo.read_bytes()[:3000])
    monkeypatch.setattr(run, "load_trained_model", lambda device: None)
    with pytest.raises(SystemExit, match="damaged"):
        run.step_predict([str(photo)])


def test_weights_of_another_model_are_explained(tmp_path, monkeypatch):
    weights = tmp_path / "model_augmented.pt"
    torch.save({"something": torch.ones(1)}, weights)
    monkeypatch.setattr(run, "model_path", lambda recipe: weights)
    with pytest.raises(SystemExit, match="Train it again"):
        run.load_trained_model(torch.device("cpu"))


def test_too_few_photos_are_explained(monkeypatch):
    monkeypatch.setattr(run, "get_photo_folder", lambda: None)
    monkeypatch.setattr(run, "list_photos", lambda folder: [])
    with pytest.raises(SystemExit, match="needs at least 10"):
        run.load_splits()


def test_zero_epochs_are_refused():
    result = call("train", "plain", "--epochs", "0")
    assert result.returncode != 0
    assert "from 1 up" in result.stderr


def test_a_gpu_that_fails_falls_back_to_the_cpu(monkeypatch, capsys):
    def too_old(*args, **kwargs):
        raise RuntimeError("no kernel image is available")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(device.torch, "ones", too_old)
    assert device.pick_device().type == "cpu"
    assert "no kernel image" in capsys.readouterr().out
