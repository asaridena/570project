import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.dataset import (CorruptedCIFAR10, ShuffledPixelCIFAR10, GaussianNoiseCIFAR10, RandomPixelCIFAR10, get_transforms)
from src.model import SimpleCNN
from src.train import run_experiment
from src.utils import (set_seed, get_device, save_history, load_history, print_summary, plot_training_curves, plot_figure1a)
from torchvision import datasets


def main():
    set_seed(42)
    device = get_device()

    train_tf, test_tf = get_transforms(augment=False)
    test_dataset = datasets.CIFAR10("./data", train=False, transform=test_tf, download=True)

    experiments = {}

    # baseline: true labels
    path = "results/noise/history_true_labels.json"
    if os.path.exists(path):
        print("true labels already done, loading...")
        experiments["True Labels"] = load_history(path)
    else:
        ds = CorruptedCIFAR10("./data", train=True, corruption=0.0, transform=train_tf, download=True)
        model = SimpleCNN()
        hist = run_experiment(model=model, train_dataset=ds, test_dataset=test_dataset,
                              epochs=100, device=device)
        print_summary(hist, "True Labels")
        save_history(hist, path)
        experiments["True Labels"] = hist

    # random labels
    path = "results/noise/history_random_labels.json"
    if os.path.exists(path):
        print("random labels already done, loading...")
        experiments["Random Labels"] = load_history(path)
    else:
        ds = CorruptedCIFAR10("./data", train=True, corruption=1.0, transform=train_tf, download=True)
        model = SimpleCNN()
        hist = run_experiment(model=model, train_dataset=ds, test_dataset=test_dataset,
                              epochs=200, device=device)
        print_summary(hist, "Random Labels")
        save_history(hist, path)
        experiments["Random Labels"] = hist

    # shuffled pixels -- same permutation applied to every image
    path = "results/noise/history_shuffled_pixels.json"
    if os.path.exists(path):
        print("shuffled pixels already done, loading...")
        experiments["Shuffled Pixels"] = load_history(path)
    else:
        ds = ShuffledPixelCIFAR10("./data", train=True, transform=train_tf, download=True)
        model = SimpleCNN()
        hist = run_experiment(model=model, train_dataset=ds, test_dataset=test_dataset, epochs=100, device=device)
        print_summary(hist, "Shuffled Pixels")
        save_history(hist, path)
        experiments["Shuffled Pixels"] = hist

    # gaussian noise inputs with random labels
    path = "results/noise/history_gaussian_noise.json"
    if os.path.exists(path):
        print("gaussian noise already done, loading...")
        experiments["Gaussian Noise"] = load_history(path)
    else:
        ds = GaussianNoiseCIFAR10("./data", train=True, corruption=1.0, transform=None, download=True)
        model = SimpleCNN()
        hist = run_experiment(model=model, train_dataset=ds, test_dataset=test_dataset, epochs=200, device=device)
        print_summary(hist, "Gaussian Noise")
        save_history(hist, path)
        experiments["Gaussian Noise"] = hist

    # random pixels -- different permutation per image
    path = "results/noise/history_random_pixels.json"
    if os.path.exists(path):
        print("random pixels already done, loading...")
        experiments["Random Pixels"] = load_history(path)
    else:
        ds = RandomPixelCIFAR10("./data", train=True, transform=train_tf, download=True)
        model = SimpleCNN()
        hist = run_experiment(model=model, train_dataset=ds, test_dataset=test_dataset,epochs=100, device=device)
        print_summary(hist, "Random Pixels")
        save_history(hist, path)
        experiments["Random Pixels"] = hist

    print("\ngenerating figures...")

    histories = list(experiments.values())
    labels = list(experiments.keys())

    plot_training_curves(
        histories, labels,
        title="Training Loss: Various Input Conditions",
        ylabel="Training Loss",
        key="train_loss",
        savepath="results/noise/fig_noise_training_loss.png",
    )

    plot_training_curves(
        histories, labels,
        title="Training Accuracy: Various Input Conditions",
        ylabel="Accuracy (%)",
        key="train_acc",
        savepath="results/noise/fig_noise_training_accuracy.png",
    )

    # figure 1a from the paper: 5-condition training accuracy
    fig1a_order = ["True Labels", "Random Labels", "Shuffled Pixels", "Random Pixels", "Gaussian Noise"]
    fig1a_hists = []
    fig1a_labels = []
    for k in fig1a_order:
        if k in experiments:
            fig1a_hists.append(experiments[k])
            fig1a_labels.append(k)
    plot_figure1a(fig1a_hists, fig1a_labels, savepath="results/noise/fig_figure1a_unified.png")

    print("\nnoise experiment summary")
    print(f"  {'Condition':<22} {'Train Acc':<14} {'Test Acc':<14}")
    print(f"  {'-'*48}")
    for name, hist in experiments.items():
        print(f"  {name:<22} {hist['train_acc'][-1]:<14.2f} {hist['test_acc'][-1]:<14.2f}")

    print("\ndone. results in results/noise/")


if __name__ == "__main__":
    main()
