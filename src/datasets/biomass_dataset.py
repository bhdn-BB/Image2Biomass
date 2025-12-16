import os
import torch
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ..utils.balancing_colors import balance_color_channel

class BiomassDataset(torch.utils.data.Dataset):

    def __init__(
            self,
            dataframe,
            base_path,
            metadata_cols,
            target_cols,
            train=True,
            balancing_color=None,
            transform=None,
            mixup_params=None,
    ) -> None:

        self.df = dataframe
        self.base_path = base_path
        self.train = train
        self.metadata_cols = metadata_cols
        self.target_cols = target_cols
        self.balancing_colors = balancing_color

        # self.image2sequence = self.df.groupby('image_path').indices
        # self.image_keys = list(self.image2sequence.keys())

        self.transform = transform or A.Compose([ToTensorV2()])
        self.mixup_params = mixup_params or {
            "prob": 0.0,
            "alpha": 0.0,
            "hard_target": False
        }

    def __len__(self) -> int:
        return self.df.shape[0]

    def load_item(self, idx):
        row = self.df.iloc[idx]
        image_path = row['image_path']
        path = os.path.join(self.base_path, image_path)
        image = Image.open(path).convert("RGB")
        image = self.transform(image=np.array(image))["image"]
        targets = torch.from_numpy(
            row[self.target_cols].to_numpy(dtype=np.float32)
        )
        metadata = row[self.metadata_cols].to_dict()
        return image, targets, metadata

    def apply_mixup(self, image, targets):
        if np.random.rand() > self.mixup_params["prob"]:
            return image, targets
        alpha = self.mixup_params["alpha"]
        lam = np.random.beta(alpha, alpha)
        j = np.random.randint(0, self.__len__())
        mix_image_path = self.df.iloc[j]['image_path']
        image2, targets2, _ = self.load_item(mix_image_path)
        image = lam * image + (1 - lam) * image2
        targets = lam * targets + (1 - lam) * targets2
        if self.mixup_params["hard_target"]:
            idx = targets.argmax() if len(targets.shape) > 0 else int(targets > 0.5)
            targets = torch.zeros_like(targets)
            targets[idx] = 1.0
        return image, targets

    def __getitem__(self, idx):
        image, targets, metadata = self.load_item(idx)
        if self.balancing_colors is not None:
            image = balance_color_channel(image, self.balancing_colors)
        if self.train and self.mixup_params and self.mixup_params["alpha"] > 0:
            image, targets = self.apply_mixup(image, targets)
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print("train flag:", self.train)
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print("targets shape", targets.shape)
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        if self.train:
            return image, {"targets": targets, "metadata": metadata}
        else:
            print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
            print(type(image))
            print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
            return image
