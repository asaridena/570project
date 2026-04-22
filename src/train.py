import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, num_correct, num_samples = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        num_correct += outputs.argmax(1).eq(labels).sum().item()
        num_samples += images.size(0)
    return total_loss / num_samples, 100.0 * num_correct / num_samples


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * x.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += x.size(0)
    return total_loss / total, 100.0 * correct / total


def run_experiment(model, train_dataset, test_dataset, epochs, lr=0.01, momentum=0.9, weight_decay=0.0, batch_size=128, lr_decay=0.95, device=None, verbose=True):
    model = model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=256, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    if verbose:
        pbar = tqdm(range(epochs), desc="Training", unit="epoch")
    else:
        pbar = range(epochs)

    for epoch in pbar:
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        if verbose:
            pbar.set_postfix(tr_loss=f"{tr_loss:.3f}", tr_acc=f"{tr_acc:.1f}%", te_acc=f"{te_acc:.1f}%")

    return history
