class AuxiliaryRegressionForward:

    def __init__(
            self,
            loss_function,
            output_key="preds",
            input_key="targets",
            batch_key="specs",
            aux_loss_weights=None
    ):
        self.loss_function = loss_function
        self.output_key = output_key
        self.input_key = input_key
        self.batch_key = batch_key
        self.aux_loss_weights = aux_loss_weights

    def __call__(self, trainer, batch, epoch=None):

        images = batch['image']
        targets = batch[self.input_key]

        predictions, aux_losses_dict = trainer.model(images, targets)

        main_loss = self.loss_function(predictions, targets)

        losses = {'loss': main_loss}

        total_loss = main_loss
        for aux_name, aux_loss in aux_losses_dict.items():
            weight = self.aux_loss_weights.get(aux_name, 0.0)
            weighted_loss = weight * aux_loss
            total_loss = total_loss + weighted_loss

            losses[f'aux_{aux_name}'] = aux_loss
            losses[f'weighted_aux_{aux_name}'] = weighted_loss

        losses['loss'] = total_loss

        inputs = {
            self.batch_key: images,
            self.input_key: targets
        }

        outputs = {
            self.output_key: predictions
        }

        return losses, inputs, outputs