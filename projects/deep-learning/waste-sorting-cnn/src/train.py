"""The training loop."""
import copy
import time

import torch
from torch import nn

from src.settings import LEARNING_RATE


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """Show the model every training photo once and update the weights."""
    model.train()                                   # dropout on
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        scores = model(images)                      # 1. forward pass
        loss = loss_function(scores, labels)        # 2. how wrong are the scores?
        optimizer.zero_grad()                       # 3. clear the old gradients
        loss.backward()                             # 4. backpropagation
        optimizer.step()                            # 5. move every weight a little

        total_loss += loss.item() * len(labels)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def measure(model, loader, loss_function, device):
    """Loss and accuracy on photos the model does not learn from."""
    model.eval()                                    # dropout off
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores = model(images)
        total_loss += loss_function(scores, labels).item() * len(labels)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def fit(model, loaders, device, epochs):
    """Train, and keep the weights from the epoch with the best validation accuracy."""
    model.to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    best_accuracy, best_weights = 0.0, None

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_accuracy = train_one_epoch(
            model, loaders["train"], loss_function, optimizer, device)
        val_loss, val_accuracy = measure(model, loaders["val"], loss_function, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy,
        })

        marker = ""
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = copy.deepcopy(model.state_dict())
            marker = "  <- best so far"
        print(f"epoch {epoch:3d}  "
              f"train loss {train_loss:.3f} acc {train_accuracy:.1%}  "
              f"val loss {val_loss:.3f} acc {val_accuracy:.1%}  "
              f"{time.time() - start:4.1f}s{marker}", flush=True)

    model.load_state_dict(best_weights)
    return history
