"""Building blocks for hybrid neural networks using Flax.

This module provides neural network components for hybrid models.
"""

import flax.linen as nn


def create_network(model_config):
    """Create a neural network from configuration.

    Args:
        model_config (dict): Configuration dictionary with 'layers' and 'final_nonlin'

    Returns:
        tuple: (init_fn, apply_fn) for the network
    """

    layers = model_config["layers"]
    final_nonlin = model_config["final_nonlin"]

    model = MLPFlax(layers[1:], dropout_rate=0, final_nonlin=final_nonlin)
    return model.init, model.apply


class MLPFlax(nn.Module):
    """Multi-layer perceptron implemented in Flax.

    Attributes:
        features: List of feature sizes for each layer
        dropout_rate: Dropout rate (currently unused)
        deterministic: Whether to run in deterministic mode
        final_nonlin: Whether to apply softplus activation to final layer
    """

    features: list[int]
    dropout_rate: float
    deterministic: bool = False
    final_nonlin: bool = False

    def setup(self):
        """Initialize layers and batch normalization."""
        self.layers = [nn.Dense(feat) for feat in self.features]
        self.batch_norms = [
            nn.BatchNorm(use_running_average=None) for _ in self.features
        ]
        # self.dropout = nn.Dropout(rate=self.dropout_rate, deterministic=None)

    def __call__(self, x, train: bool):
        for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
            if i < len(self.layers) - 1:
                x = layer(x)
                x = bn(x, use_running_average=not train)
                x = nn.relu(x)
            else:
                x = layer(x)
        # Apply final activation if specified
        if self.final_nonlin:
            x = nn.softplus(x)
        return x
