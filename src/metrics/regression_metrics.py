import torchmetrics

KEY2REGRESSION_METRICS = {
    "mse": torchmetrics.MeanSquaredError,
    "mae": torchmetrics.MeanAbsoluteError,
    "rmse": torchmetrics.MeanSquaredError,
    "mape": torchmetrics.MeanAbsolutePercentageError,
    "smape": torchmetrics.SymmetricMeanAbsolutePercentageError,
    "r2": torchmetrics.R2Score,
    "ev": torchmetrics.ExplainedVariance,
}
