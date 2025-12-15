import lightning


class LitRegressionTrainer(lightning.LightningModule):
    def __init__(
        self,
        model,
        forward,
        optimizer,
        scheduler,
        scheduler_params,
        batch_key,
        metric_input_key,
        metric_output_key,
        val_metrics,
        train_metrics=None,
    ):
        super().__init__()

        self.model = model
        self._forward = forward
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._scheduler_params = scheduler_params
        self._batch_key = batch_key

        self._metric_input_key = metric_input_key
        self._metric_output_key = metric_output_key
        self._val_metrics = val_metrics
        self._train_metrics = train_metrics

    def _aggregate(self, losses, inputs, outputs):
        united = {}
        united.update(losses)
        united.update({"input_" + k: v for k, v in inputs.items()})
        united.update({"output_" + k: v for k, v in outputs.items()})
        return united

    def training_step(self, batch, batch_idx):
        print(type(batch))
        if isinstance(batch, tuple):
            print(len(batch), type(batch[0]), type(batch[1]))
        losses, inputs, outputs = self._forward(self, batch, epoch=self.current_epoch)
        if self._train_metrics is not None:
            self._train_metrics.update(
                outputs[self._metric_output_key],
                inputs[self._metric_input_key]
            )
        self.log_dict(
            {f"train/avg_{k}": v for k, v in losses.items()},
            on_step=False,
            on_epoch=True,
            batch_size=inputs[self._batch_key].shape[0],
            sync_dist=True,
            prog_bar=True
        )
        return self._aggregate(losses, inputs, outputs)

    def validation_step(self, batch, batch_idx):
        print(type(batch))
        if isinstance(batch, tuple):
            print(len(batch), type(batch[0]), type(batch[1]))
        losses, inputs, outputs = self._forward(self, batch, epoch=self.current_epoch)
        if self._val_metrics is not None:
            self._val_metrics.update(
                outputs[self._metric_output_key],
                inputs[self._metric_input_key]
            )
        self.log_dict(
            {f"valid/avg_{k}": v for k, v in losses.items()},
            on_step=False,
            on_epoch=True,
            batch_size=inputs[self._batch_key].shape[0],
            sync_dist=True
        )
        return self._aggregate(losses, inputs, outputs)

    def on_validation_epoch_end(self):
        if self._val_metrics is None:
            return
        metric_values = self._val_metrics.compute()
        self.log_dict(
            {"valid/" + k: v for k, v in metric_values.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._val_metrics.reset()

    def on_train_epoch_end(self):
        if self._train_metrics is None:
            return
        metric_values = self._train_metrics.compute()
        self.log_dict(
            {"train/" + k: v for k, v in metric_values.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._train_metrics.reset()

    def configure_optimizers(self):
        return {
            "optimizer": self._optimizer,
            "lr_scheduler": {
                "scheduler": self._scheduler,
                **self._scheduler_params
            }
        }