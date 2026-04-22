import os
import json
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  #plots save to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic mode can slow things down but needed for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
    return device


def save_history(history, filepath):
    with open(filepath, "w") as f:
        json.dump(history, f)


def load_history(filepath):
    with open(filepath) as f:
        return json.load(f)


def print_summary(history, label=""):
    tr = history["train_acc"][-1]
    te = history["test_acc"][-1]
    print(f"\n{label}")
    print(f"  train acc: {tr:.2f}%  test acc: {te:.2f}%  gap: {tr-te:.2f}%\n")


def plot_training_curves(histories, labels, key, title="", ylabel="", savepath=None):
    # TODO: plot_training_curves, plot_figure1a, and plot_corruption_sweep are same. Merge at some point.
    fig, ax = plt.subplots(figsize=(8, 5))
    for hist, label in zip(histories, labels):
        ax.plot(range(1, len(hist[key]) + 1), hist[key], label=label, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_comparison(histories, labels, savepath=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(labels))
    w = 0.35
    train_accs = [h["train_acc"][-1] for h in histories]
    test_accs  = [h["test_acc"][-1]  for h in histories]
    ax.bar(x - w/2, train_accs, w, label="Train", alpha=0.85)
    ax.bar(x + w/2, test_accs,  w, label="Test",  alpha=0.85)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Train vs Test Accuracy")
    ax.set_ylim(0, 115)
    ax.legend()
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_corruption_sweep(corruption_rates, test_errors, savepath=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(corruption_rates, test_errors, "o-", linewidth=2, markersize=8)
    ax.axhline(90, color="red", linestyle="--", alpha=0.5, label="Random chance (90%)")
    ax.set(xlabel="Label Corruption Rate", ylabel="Test Error (%)",
           title="Generalization Error vs Label Corruption",
           xlim=(-0.05, 1.05), ylim=(0, 100))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_time(corruption_rates, histories, threshold=99.0, savepath=None):
    epochs_to_converge = []
    for hist in histories:
        ep = None
        for i, a in enumerate(hist["train_acc"]):
            if a >= threshold:
                ep = i + 1
                break
        if ep is None:
            ep = len(hist["train_acc"])
        epochs_to_converge.append(ep)

    if epochs_to_converge[0]:
        baseline = epochs_to_converge[0]
    else:
        baseline = 1
    relative = []
    for e in epochs_to_converge:
        relative.append(e / baseline)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(corruption_rates, relative, "o-", linewidth=2, markersize=8)
    ax.set(xlabel="Label Corruption Rate",
           ylabel=f"Relative Convergence Time (baseline = {threshold:.0f}% train acc)",
           title="Convergence Slowdown vs Label Corruption Rate",
           xlim=(-0.05, 1.05))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_figure1a(histories, labels, savepath=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    for hist, label in zip(histories, labels):
        ax.plot(range(1, len(hist["train_acc"]) + 1), hist["train_acc"], label=label, linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Training Accuracy (%)", title="Training Accuracy Under Various Input Conditions (Figure 1a)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_regularization_ablation(results_df, savepath=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    w = 0.35
    ax.bar(x - w/2, results_df["train_acc"], w, label="Train", alpha=0.85)
    ax.bar(x + w/2, results_df["test_acc"],  w, label="Test",  alpha=0.85)
    ax.set(xticks=x, xticklabels=results_df["condition"], ylabel="Accuracy (%)", title="Regularization Ablation (True Labels)", ylim=(0, 115))
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
