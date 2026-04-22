import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dataset import CorruptedCIFAR10, get_transforms
from src.model import SimpleCNN
from src.train import run_experiment
from src.utils import (
    set_seed, get_device, save_history, load_history, print_summary,
    plot_corruption_sweep, plot_training_curves, plot_convergence_time
)
from torchvision import datasets


def main():
    set_seed(42)
    device = get_device()

    train_tf, test_tf = get_transforms(augment=False)
    test_dataset = datasets.CIFAR10("./data", train=False, transform=test_tf, download=True)

    corruption_rates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    all_histories = []
    all_labels = []
    test_errors = []

    for rate in corruption_rates:
        out_path = f"results/corruption_sweep/history_c{rate:.1f}.json"

        if os.path.exists(out_path):
            print(f"corruption={rate:.0%} already done, loading...")
            history = load_history(out_path)
            all_histories.append(history)
            all_labels.append(f"corruption={rate:.0%}")
            test_errors.append(100.0 - history["test_acc"][-1])
            continue

        print(f"\ncorruption rate: {rate:.0%}")
        train_ds = CorruptedCIFAR10("./data", train=True, corruption=rate, transform=train_tf, download=True, seed=42)
        print(f"  actual corruption: {train_ds.actual_corruption_rate():.2%}")
        model = SimpleCNN()
        if rate < 0.5:
            epochs = 100
        elif rate < 1.0:
            epochs = 150
        else:
            epochs = 200

        history = run_experiment(
            model=model,
            train_dataset=train_ds,
            test_dataset=test_dataset,
            epochs=epochs,
            lr=0.01,
            momentum=0.9,
            weight_decay=0.0,
            batch_size=128,
            lr_decay=0.95,
            device=device,
        )

        label = f"corruption={rate:.0%}"
        print_summary(history, label)
        save_history(history, out_path)
        all_histories.append(history)
        all_labels.append(label)
        test_errors.append(100.0 - history["test_acc"][-1])

    print("\ngenerating figures...")

    plot_corruption_sweep(
        corruption_rates, test_errors,
        savepath="results/corruption_sweep/fig_corruption_vs_test_error.png",
    )

    plot_convergence_time(
        corruption_rates, all_histories,
        savepath="results/corruption_sweep/fig_convergence_time.png",
    )

    plot_training_curves(
        all_histories, all_labels,
        title="Training Loss Across Corruption Levels",
        ylabel="Training Loss",
        key="train_loss",
        savepath="results/corruption_sweep/fig_training_loss_all.png",
    )

    plot_training_curves(
        all_histories, all_labels,
        title="Test Accuracy Across Corruption Levels",
        ylabel="Accuracy (%)",
        key="test_acc",
        savepath="results/corruption_sweep/fig_test_accuracy_all.png",
    )

    print("\ncorruption sweep summary")
    print(f"  {'Rate':<12} {'Train Acc':<14} {'Test Acc':<14} {'Test Error':<14}")
    print(f"  {'-'*50}")
    for rate, hist, te in zip(corruption_rates, all_histories, test_errors):
        print(f"  {rate:<12.0%} {hist['train_acc'][-1]:<14.2f} "
              f"{hist['test_acc'][-1]:<14.2f} {te:<14.2f}")
    print("\ndone. results in results/corruption_sweep/")


if __name__ == "__main__":
    main()
