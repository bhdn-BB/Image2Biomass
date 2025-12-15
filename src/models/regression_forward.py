import torch.nn as nn

class RegressionForward(nn.Module):
    def __init__(
            self,
            loss_function,
            output_key="preds",
            input_key="targets"
    ):
        super().__init__()
        self.loss_function = loss_function
        self.output_key = output_key
        self.input_key = input_key

    def forward(self, runner, batch, epoch=None):
        print(">>>>>>>>>>>>>>>>>>>>>>")
        print(type(batch))
        print(">>>>>>>>>>>>>>>>>>>>>>")
        images, targets_dict = batch
        targets = targets_dict[self.input_key]
        output = runner.model(images)
        inputs = {
            "images": images,
            "targets": targets,
        }
        losses = {
            "loss": self.loss_function(
                output[self.output_key],
                inputs[self.input_key],
            )
        }
        return losses, inputs, output