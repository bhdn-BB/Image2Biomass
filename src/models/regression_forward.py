import torch.nn as nn

image_interpolate = lambda image: nn.functional.interpolate(
    image.float() / 255.0,
    size=(518, 518),
    mode="bilinear",
    align_corners=False,
)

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
        images, targets_dict = batch
        interpolated_images = image_interpolate(images)

        if interpolated_images.ndim == 3:
            interpolated_images = interpolated_images.unsqueeze(0)

        targets = targets_dict[self.input_key]
        output = runner.model(interpolated_images, return_emb=False)
        inputs = {
            "specs": interpolated_images,
            "targets": targets,
        }
        losses = {
            "loss": self.loss_function(
                output[self.output_key],
                inputs[self.input_key],
            )
        }
        return losses, inputs, output