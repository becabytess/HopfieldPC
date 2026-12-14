"""Validation search ranges for FabricPC and its memory models."""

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


# Common read settings for fixed, EMA, momentum, Kalman, hybrid, and JKU banks.
PROTOTYPE_READ_RANGES = {
    "beta": (0.5, 1.0, 2.0, 10.0, 20.0),
    "memory_strength": (0.05, 0.125, 0.25, 0.5),
    "retrieval_steps": (1, 2, 3),
}

JKU_RANGES = {
    "lookup_learning_rate": (0.0001, 0.001, 0.01),
    "lookup_weight_decay": (0.0, 0.01, 0.1),
}
