import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision.transforms import transforms
from tqdm import tqdm

from src.scripts.patching import split_image


def compute_embeddings_timm(model_name, weights_path, df, cfg):
    print(f"Computing Embeddings for {len(df)} images...")

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        global_pool="avg"
    )

    state_dict = torch.load(weights_path, map_location=cfg.DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.to(cfg.DEVICE).eval()

    preprocess = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])

    embeddings = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img = cv2.imread(row["image_path"])
        if img is None:
            embeddings.append(np.zeros(model.num_features, dtype=np.float32))
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        patches = split_image(img, cfg.PATCH_SIZE, cfg.OVERLAP)

        patch_vecs = []

        for p in patches:
            p_img = Image.fromarray(p)
            x = preprocess(p_img).unsqueeze(0).to(cfg.DEVICE)

            with torch.no_grad():
                feat = model(x)

            patch_vecs.append(feat.squeeze(0).cpu().numpy())

        img_embed = np.mean(patch_vecs, axis=0)
        embeddings.append(img_embed)

    torch.cuda.empty_cache()
    return np.stack(embeddings)