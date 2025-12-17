import torch
from abc import ABC, abstractmethod


class Backbone(ABC, torch.nn.Module):

    def __init__(
            self,
            model_name: str,
            pretrained: bool
    ):
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained

    @abstractmethod
    def __get_backbone(self):
        pass

    @abstractmethod
    def forward(self, x):
        pass