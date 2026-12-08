"""Tiny ImageNet-200 loading utilities (Section~A5: dataset-generality check).

Standard tiny-imagenet-200 layout:
  <root>/wnids.txt                          -- 200 class ids, one per line
  <root>/train/<wnid>/images/<wnid>_N.JPEG  -- 500 train images per class
  <root>/val/images/val_N.JPEG              -- 10000 val images (all classes)
  <root>/val/val_annotations.txt            -- tab-separated: filename, wnid, bbox...

Mirrors data/cifar10.py's interface: returns (train_set, test_set), each with
a `.targets` list of int class indices so dirichlet_partition (data/partition.py)
works unchanged. 64x64x3 images (vs CIFAR-10's 32x32x3); ResNet9's
AdaptiveMaxPool2d head is resolution-agnostic, so no architecture change is
needed, only num_classes=200.
"""
import os

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

# Published Tiny-ImageNet-200 per-channel statistics.
TINYIMAGENET_MEAN = (0.4802, 0.4481, 0.3975)
TINYIMAGENET_STD = (0.2302, 0.2265, 0.2262)


class TinyImageNet(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.transform = transform
        with open(os.path.join(root, "wnids.txt")) as f:
            self.wnids = [line.strip() for line in f if line.strip()]
        self.wnid_to_idx = {w: i for i, w in enumerate(self.wnids)}

        self.samples = []
        self.targets = []
        if train:
            for wnid in self.wnids:
                img_dir = os.path.join(root, "train", wnid, "images")
                label = self.wnid_to_idx[wnid]
                for fname in sorted(os.listdir(img_dir)):
                    self.samples.append(os.path.join(img_dir, fname))
                    self.targets.append(label)
        else:
            ann_path = os.path.join(root, "val", "val_annotations.txt")
            img_dir = os.path.join(root, "val", "images")
            with open(ann_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    fname, wnid = parts[0], parts[1]
                    self.samples.append(os.path.join(img_dir, fname))
                    self.targets.append(self.wnid_to_idx[wnid])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def load_tinyimagenet(root, augment=True):
    train_tfms = [T.ToTensor(), T.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD)]
    if augment:
        train_tfms = [T.RandomCrop(64, padding=8), T.RandomHorizontalFlip()] + train_tfms
    train_tf = T.Compose(train_tfms)
    test_tf = T.Compose([T.ToTensor(), T.Normalize(TINYIMAGENET_MEAN, TINYIMAGENET_STD)])

    train_set = TinyImageNet(root, train=True, transform=train_tf)
    test_set = TinyImageNet(root, train=False, transform=test_tf)
    return train_set, test_set
