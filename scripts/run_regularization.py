import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from src.dataset import CorruptedCIFAR10, get_transforms
from src.model import SimpleCNN
from src.train import run_experiment
from src.utils import (set_seed, get_device, save_history, load_history, print_summary, plot_regularization_ablation)
from torchvision import datasets


def main():
    set_seed(42)
    device = get_device()

    test_tf_no_aug = get_transforms(augment=False)[1]
    test_dataset = datasets.CIFAR10("./data", train=False, transform=test_tf_no_aug, download=True)

    # (label, corruption, weight_decay, augment, dropout)
    conditions = [
        ("True + WD + Aug", 0.0, 0.001, True,  0.5),
        ("True + WD", 0.0, 0.001, False, 0.0),
        ("True + Aug", 0.0, 0.0,   True,  0.0),
        ("True (no reg)", 0.0, 0.0,   False, 0.0),
        ("Random (no reg)", 1.0, 0.0,   False, 0.0),
        ("Random + WD", 1.0, 0.001, False, 0.0),
    ]

    results = []
    all_histories = {}

    for label, corruption, wd, augment, dropout in conditions:
        # strip special chars from label so we can use it as a filename
        safe_label = label.replace(" ", "_").replace("+", "")
        safe_label = safe_label.replace("(", "").replace(")", "")
        out_path = f"results/regularization/{safe_label}.json"

        if os.path.exists(out_path):
            print(f"{label} already done, loading...")
            history = load_history(out_path)
            results.append({
                "condition": label,
                "corruption": corruption,
                "weight_decay": wd,
                "augmentation": augment,
                "train_acc": history["train_acc"][-1],
                "test_acc": history["test_acc"][-1],
                "train_loss": history["train_loss"][-1],
            })
            all_histories[label] = history
            continue

        print(f"\ncondition: {label}")
        print(f"  corruption={corruption}, weight_decay={wd}, augment={augment}, dropout={dropout}")

        train_tf, _ = get_transforms(augment=augment)

        train_ds = CorruptedCIFAR10(
            "./data", train=True, corruption=corruption,
            transform=train_tf, download=True, seed=42
        )

        model = SimpleCNN(dropout=dropout)

        if corruption > 0.5:
            epochs = 200
        else:
            epochs = 100

        history = run_experiment(
            model=model,
            train_dataset=train_ds,
            test_dataset=test_dataset,
            epochs=epochs,
            lr=0.01,
            momentum=0.9,
            weight_decay=wd,
            batch_size=128,
            lr_decay=0.95,
            device=device,
        )

        print_summary(history, label)
        save_history(history, out_path)

        results.append({
            "condition": label,
            "corruption": corruption,
            "weight_decay": wd,
            "augmentation": augment,
            "train_acc": history["train_acc"][-1],
            "test_acc": history["test_acc"][-1],
            "train_loss": history["train_loss"][-1],
        })
        all_histories[label] = history

    df = pd.DataFrame(results)
    print("\nregularization ablation results")
    print(df.to_string(index=False))

    df.to_csv("results/regularization/ablation_results.csv", index=False)

    true_df = df[df["corruption"] == 0.0].reset_index(drop=True)
    plot_regularization_ablation(
        true_df,
        savepath="results/regularization/fig_regularization_ablation.png",
    )

    print("\ndone. results in results/regularization/")


if __name__ == "__main__":
    main()
