import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dataset import CorruptedCIFAR10, get_transforms
from src.model import SimpleCNN
from src.train import run_experiment
from src.utils import (set_seed, get_device, save_history, print_summary, plot_training_curves, plot_accuracy_comparison)
from torchvision import datasets


def main():
    set_seed(42)
    device = get_device()

    train_tf, test_tf = get_transforms(augment=False)
    test_dataset = datasets.CIFAR10("./data", train=False, transform=test_tf, download=True)

    # true labels
    print("\ntrue labels")
    train_true = CorruptedCIFAR10("./data", train=True, corruption=0.0, transform=train_tf, download=True)
    print(f"  dataset size: {len(train_true)}, actual corruption: {train_true.actual_corruption_rate():.1%}")
    model_true = SimpleCNN()
    print(f"  parameters: {model_true.count_parameters():,}")

    history_true = run_experiment(
        model=model_true,
        train_dataset=train_true,
        test_dataset=test_dataset,
        epochs=100,
        lr=0.01,
        momentum=0.9,
        weight_decay=0.0,
        batch_size=128,
        lr_decay=0.95,
        device=device,
    )
    print_summary(history_true, "True Labels")
    save_history(history_true, "results/core/history_true_labels.json")

    # random labels -- needs more epochs to converge
    print("\nrandom labels")
    train_random = CorruptedCIFAR10("./data", train=True, corruption=1.0, transform=train_tf, download=True)
    print(f"  actual corruption: {train_random.actual_corruption_rate():.1%}")
    model_random = SimpleCNN()

    history_random = run_experiment(
        model=model_random,
        train_dataset=train_random,
        test_dataset=test_dataset,
        epochs=200,
        lr=0.01,
        momentum=0.9,
        weight_decay=0.0,
        batch_size=128,
        lr_decay=0.95,
        device=device,
    )
    print_summary(history_random, "Random Labels")
    save_history(history_random, "results/core/history_random_labels.json")

    print("\ngenerating figures...")

    plot_training_curves(
        [history_true, history_random],
        ["True Labels", "Random Labels"],
        title="Training Loss: True vs Random Labels",
        ylabel="Training Loss",
        key="train_loss",
        savepath="results/core/fig_training_loss.png",
    )

    plot_training_curves(
        [history_true, history_random],
        ["True Labels", "Random Labels"],
        title="Training Accuracy: True vs Random Labels",
        ylabel="Accuracy (%)",
        key="train_acc",
        savepath="results/core/fig_training_accuracy.png",
    )

    plot_training_curves(
        [history_true, history_random],
        ["True Labels", "Random Labels"],
        title="Test Accuracy: True vs Random Labels",
        ylabel="Accuracy (%)",
        key="test_acc",
        savepath="results/core/fig_test_accuracy.png",
    )

    plot_accuracy_comparison(
        [history_true, history_random],
        ["True Labels", "Random Labels"],
        savepath="results/core/fig_accuracy_comparison.png",
    )

    print("done. results in results/core/")


if __name__ == "__main__":
    main()
