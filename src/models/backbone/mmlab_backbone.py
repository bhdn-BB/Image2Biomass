from backbone import Backbone
from mmpretrain import get_model


class BackboneMMLab(Backbone):

    def __init__(
            self,
            model_name: str,
            pretrained: bool = True
    ):
        super().__init__(model_name, pretrained)
        self.model = self.__get_backbone()

    def __get_backbone(self):
        model = get_model(
            self.model_name,
            pretrained=self.pretrained
        )
        assert model is not None,\
            "Model not initialized. Call get_model() first."
        return model

    def forward(self, x):
        return self.model(x)
