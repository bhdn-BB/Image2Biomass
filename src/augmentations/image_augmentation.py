import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_image_augmentations():

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,  # зсув ±10%
            scale_limit=0.2,  # масштаб ±20%
            rotate_limit=15,  # обертання ±15°
            p=0.7
        ),
        A.Affine(
            translate_percent={"x":0.1, "y":0.1},
            scale=(0.9, 1.1),
            rotate=15,
            shear=10,
            p=0.5
        ),
        A.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5
        ),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
