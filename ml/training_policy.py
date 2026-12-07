"""Prespecified policy for new experiments; legacy artifacts remain readable."""

POLICY = {
    "version": "balanced-validation-v2",
    "class_balance": "inverse training frequency, effective example-weight mean 1",
    "loss": "mean of per-example weighted cross entropy; equal language weight",
    "epoch_selection": [
        "mean validation accepted top1 minus unknown false acceptance",
        "mean raw validation macro recall",
        "negative mean class-balanced validation cross entropy",
    ],
    "exact_tie": "retain earlier epoch",
}
