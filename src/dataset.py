import copy
import random
import numpy as np
import torch
from torchvision import datasets, transforms


class CorruptedCIFAR10(datasets.CIFAR10):
    """CIFAR-10 with a fraction of labels replaced by uniformly random ones."""

    def __init__(self, root, train=True, corruption=0.0, transform=None, download=True, seed=42):
        super().__init__(root, train=train, transform=transform, download=download)
        self.corruption = corruption
        # deepcopy because self.targets is a plain list and gets modified in place below;
        # without this both original_targets and targets point to the same object
        self.original_targets = copy.deepcopy(self.targets)
        if corruption > 0.0:
            rng = random.Random(seed)
            n_corrupt = int(corruption * len(self.targets))
            idxs = list(range(len(self.targets)))
            rng.shuffle(idxs)
            for i in idxs[:n_corrupt]:
                self.targets[i] = rng.randint(0, 9)

    def actual_corruption_rate(self):
        # can't just return self.corruption because randint(0,9) might pick the original label
        num_changed = 0
        for orig, corrupted in zip(self.original_targets, self.targets):
            if orig != corrupted:
                num_changed += 1
        return num_changed / len(self.targets)


class ShuffledPixelCIFAR10(datasets.CIFAR10):
    """Same random pixel permutation applied to every image (true labels kept)."""

    def __init__(self, root, train=True, transform=None, download=True, seed=42):
        super().__init__(root, train=train, transform=transform, download=download)
        rng = np.random.RandomState(seed)
        self.perm = rng.permutation(32 * 32)

    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        C, H, W = img.shape
        flat = img.view(C, -1)
        shuffled = flat[:, self.perm]
        return shuffled.view(C, H, W), target


class RandomPixelCIFAR10(datasets.CIFAR10):
    """Different random pixel permutation applied to each image (true labels kept)."""

    def __init__(self, root, train=True, transform=None, download=True, seed=42):
        super().__init__(root, train=train, transform=transform, download=download)
        self.seed = seed

    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        rng = np.random.RandomState(self.seed + index)
        perm = rng.permutation(32 * 32)
        C, H, W = img.shape
        return img.view(C, -1)[:, perm].view(C, H, W), target


class GaussianNoiseCIFAR10(datasets.CIFAR10):
    """Images replaced by Gaussian noise; labels optionally randomized."""

    def __init__(self, root, train=True, corruption=0.0, transform=None, download=True, seed=42):
        super().__init__(root, train=train, transform=transform, download=download)
        if corruption > 0.0:
            rng = random.Random(seed)
            n_corrupt = int(corruption * len(self.targets))
            idxs = list(range(len(self.targets)))
            rng.shuffle(idxs)
            for i in idxs[:n_corrupt]:
                self.targets[i] = rng.randint(0, 9)

    def __getitem__(self, index):
        _, target = super().__getitem__(index)
        # TODO: double-check whether normalizing again after sampling is correct here
        mean = [0.4914, 0.4822, 0.4465]
        std  = [0.2470, 0.2435, 0.2616]
        img = torch.zeros(3, 32, 32)
        for c in range(3):
            img[c] = torch.randn(32, 32) * std[c] + mean[c]
        img = transforms.Normalize(mean, std)(img)
        return img, target


def get_transforms(augment=False):
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])

    test_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, test_tf
