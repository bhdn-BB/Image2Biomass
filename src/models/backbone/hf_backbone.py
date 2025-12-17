from backbone import Backbone
from transformers import AutoModel


class BackboneHF(Backbone):

    def __init__(
            self,
            model_name: str,
            pretrained: bool = True
    ):
        super().__init__(model_name, pretrained)
        self.model = self.__get_backbone()

    def __get_backbone(self):
        model = AutoModel.from_pretrained(self.model_name)
        assert model is not None,\
            "Model not initialized. Call get_model() first."
        return model

    def forward(self, x):
        return self.model(x)
