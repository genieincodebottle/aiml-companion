import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from src.convolution import VERTICAL_EDGES, convolve, max_pool, relu
from src.data import list_photos, make_loaders, split_photos
from src.device import describe_device, pick_device
from src.evaluate import class_report, confusion_matrix, predict_all, print_report
from src.model import WasteCNN, count_weights
from src.predict import classify, load_model
from src.settings import CLASSES
from src.train import fit, train_one_epoch

CPU = torch.device("cpu")


@pytest.mark.parametrize("stride, padding", [(1, 0), (1, 1), (2, 1)])
def test_hand_written_convolution_equals_pytorch(stride, padding):
    image = np.random.default_rng(0).random((9, 12), dtype=np.float32)
    expected = F.conv2d(torch.tensor(image)[None, None],
                        torch.tensor(VERTICAL_EDGES)[None, None],
                        stride=stride, padding=padding)[0, 0].numpy()
    np.testing.assert_allclose(convolve(image, VERTICAL_EDGES, stride, padding),
                               expected, atol=1e-5)


def test_relu_and_pooling_equal_pytorch():
    image = np.random.default_rng(0).standard_normal((8, 6)).astype(np.float32)
    tensor = torch.tensor(image)[None, None]
    np.testing.assert_array_equal(relu(image), F.relu(tensor)[0, 0].numpy())
    np.testing.assert_array_equal(max_pool(image), F.max_pool2d(tensor, 2)[0, 0].numpy())


def test_shapes_and_weight_count():
    model = WasteCNN()
    photos = torch.zeros(2, 3, 128, 128)
    assert model.features(photos).shape == (2, 128, 8, 8)
    assert model(photos).shape == (2, len(CLASSES))
    assert count_weights(model) == 1_146_918


def test_model_can_memorise_one_batch():
    """If this fails, the training loop is broken, whatever the dataset."""
    torch.manual_seed(0)
    images, labels = torch.randn(12, 3, 128, 128), torch.arange(12) % 6
    model = WasteCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(40):
        loss, accuracy = train_one_epoch(model, [(images, labels)],
                                         nn.CrossEntropyLoss(), optimizer, CPU)
    assert accuracy == 1.0 and loss < 0.1


def test_train_save_load_and_predict(photo_folder, tmp_path):
    torch.manual_seed(0)
    splits = split_photos(list_photos(photo_folder))
    loaders = make_loaders(splits, augment_training=True)
    model = WasteCNN(dropout=0.3)
    history = fit(model, loaders, CPU, epochs=6)
    json.dumps(history)                             # must be plain numbers
    truth, predicted, confidence = predict_all(model, loaders["test"], CPU)
    assert (truth == predicted).float().mean() > 0.8

    torch.save(model.state_dict(), tmp_path / "model.pt")
    loaded = load_model(tmp_path / "model.pt", CPU)
    answers = classify(loaded, splits["test"][0][0], CPU)
    assert answers[0][0] == CLASSES[predicted[0]]
    assert answers[0][1] == pytest.approx(confidence[0].item(), abs=1e-4)
    assert sum(probability for _, probability in answers) == pytest.approx(1, abs=1e-4)


def test_predict_accepts_a_tall_photo(tmp_path):
    Image.new("RGB", (300, 900), "brown").save(tmp_path / "tall.jpg")
    assert len(classify(WasteCNN().eval(), tmp_path / "tall.jpg", CPU)) == 6


def test_confusion_matrix_and_report(capsys):
    truth, predicted = torch.tensor([0, 0, 0, 1]), torch.tensor([0, 0, 1, 1])
    matrix = confusion_matrix(truth, predicted)
    assert matrix[0, 0] == 2 and matrix[0, 1] == 1 and matrix[1, 1] == 1
    report = class_report(matrix)
    assert report[0]["recall"] == pytest.approx(2 / 3)
    assert report[0]["precision"] == 1.0
    assert report[1]["precision"] == 0.5
    assert report[5]["recall"] == 0.0               # no photos, and no crash
    print_report(matrix)
    printed = capsys.readouterr().out
    assert "1 x cardboard called glass" in printed and " 0 x" not in printed
    print_report(confusion_matrix(truth, truth))
    assert "no mistakes" in capsys.readouterr().out


def test_device_check_runs(capsys):
    describe_device(pick_device())
    assert "sum 1,000,000,000" in capsys.readouterr().out
