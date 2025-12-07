import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_image_augmentations():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.CLAHE(clip_limit=1.0, tile_grid_size=(8,8), p=0.3),
        A.RandomBrightnessContrast(
            brightness_limit=0.02,
            contrast_limit=0.02,
            p=0.3
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])