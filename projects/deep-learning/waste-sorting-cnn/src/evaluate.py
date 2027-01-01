"""Count what the model gets right and wrong, class by class."""
import torch

from src.settings import CLASSES


@torch.no_grad()
def predict_all(model, loader, device):
    """Return the true labels, the predicted labels and the confidences."""
    model.eval()
    truth, predicted, confidence = [], [], []
    for images, labels in loader:
        probabilities = model(images.to(device)).softmax(dim=1).cpu()
        best = probabilities.max(dim=1)
        truth.append(labels)
        predicted.append(best.indices)
        confidence.append(best.values)
    return torch.cat(truth), torch.cat(predicted), torch.cat(confidence)


def confusion_matrix(truth, predicted):
    """Row = the true class, column = the predicted class, cell = number of photos."""
    matrix = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.int64)
    for true_class, predicted_class in zip(truth, predicted):
        matrix[true_class, predicted_class] += 1
    return matrix


def class_report(matrix):
    """Recall and precision for every class, from the confusion matrix."""
    rows = []
    for number, name in enumerate(CLASSES):
        correct = matrix[number, number].item()
        photos = matrix[number].sum().item()        # photos that are this class
        answers = matrix[:, number].sum().item()    # times the model said this class
        rows.append({
            "class": name,
            "photos": photos,
            "recall": correct / photos if photos else 0.0,
            "precision": correct / answers if answers else 0.0,
        })
    return rows


def print_report(matrix):
    """Print accuracy, the table per class and the three most common mistakes."""
    accuracy = matrix.diag().sum().item() / matrix.sum().item()
    print(f"accuracy {accuracy:.1%} on {matrix.sum().item()} photos\n")
    print(f"{'class':<12}{'photos':>7}{'recall':>9}{'precision':>11}")
    for row in class_report(matrix):
        print(f"{row['class']:<12}{row['photos']:>7}"
              f"{row['recall']:>9.1%}{row['precision']:>11.1%}")

    mistakes = [(matrix[t, p].item(), CLASSES[t], CLASSES[p])
                for t in range(len(CLASSES)) for p in range(len(CLASSES))
                if t != p and matrix[t, p] > 0]
    print("\nmost common mistakes" if mistakes else "\nno mistakes")
    for count, true_name, predicted_name in sorted(mistakes, reverse=True)[:3]:
        print(f"  {count:>3} x {true_name} called {predicted_name}")
