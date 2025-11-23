import os
import torch
from PIL import Image
import numpy as np
from ..configs import METADATA
import albumentations as A
from albumentations.pytorch import ToTensorV2


class BiomassDataset(torch.utils.data.Dataset):

    def __init__(
            self,
            dataframe,
            base_path,
            train=True,
            transform=None
    ):
        self.df = dataframe
        self.base_path = base_path
        self.train = train
        self.transform = transform or A.Compose([ToTensorV2()])
        self.image2sequence = self.df.groupby('image_path').indices

    def __len__(self) -> int:
        return len(self.image2sequence)

    def __getitem__(self, idx):
        image_path = list(self.image2sequence.keys())[idx]
        indices = self.image2sequence[image_path]
        rows = self.df.iloc[indices]
        path = os.path.join(self.base_path, image_path)
        image = Image.open(path).convert("RGB")
        image = self.transform(image=np.array(image))['image']
        if self.train:
            targets = torch.tensor(
                rows['target'].values, dtype=torch.float32
            )
            metadata = rows[METADATA].to_dict(orient='records')
            return image, {'targets': targets, 'metadata': metadata}
        else:
            return image