"""Validation search ranges for the FabricPC encoder."""

TUNING_RANGES = {
    "batch_size": (16, 32, 64),
    "learning_rate": (0.0001, 0.001, 0.01),
    "eta_infer": (0.025, 0.05, 0.1),
    "hidden_activation": ("sigmoid", "tanh", "relu"),
}

SMOKE_RANGES = {
    "batch_size": (32,),
    "learning_rate": (0.001,),
    "eta_infer": (0.05,),
    "hidden_activation": ("tanh",),
}
