from typing import Optional, Dict

import torch

from src.models.mas_model import MasModel


class Inference:

    def __init__(self, inference_cfg, quantization_cfg):
        self.inference_cfg = inference_cfg
        self.quantization_cfg = quantization_cfg


    def load_model(
            self,
            model_path: Optional[str],
            model_cfg: Optional[Dict]
    ) -> MasModel:
            checkpoint = torch.load(model_path, map_location=self.inference_cfg['device'], weights_only=False)
            model_cfg = {**model_cfg}
            model = MasModel(**model_cfg)
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
                state_dict = {k: v for k, v in state_dict.items() if "loss_function" not in k}
                model.load_state_dict(state_dict, strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            model = model.to(self.inference_cfg['device'])
            return model

