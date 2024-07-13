from jax import grad, vmap, random, jit
from jax import numpy as jnp
import jax
import flax.linen as nn
from typing import Sequence

def create_network(model_config):

    layers = model_config['layers']
    final_nonlin = model_config['final_nonlin']

    model = MLP_flax([64, 64 ,1], dropout_rate=0, final_nonlin=final_nonlin)
    
    return model.init, model.apply

class MLP_flax(nn.Module):
    features: list[int]
    dropout_rate: float
    deterministic: bool = False
    final_nonlin: bool = False

    def setup(self):
        self.layers = [nn.Dense(feat) for feat in self.features]
        self.batch_norms = [nn.BatchNorm(use_running_average=None) for _ in self.features]
        #self.dropout = nn.Dropout(rate=self.dropout_rate, deterministic=None)
        if self.final_nonlin:
            self.final_activation = nn.softplus
        else:
            self.final_activation = lambda x: x

    def __call__(self, x, train: bool):
        for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
            x = layer(x)
            x = bn(x, use_running_average=not train)
            x = nn.relu(x)
            #if i < len(self.layers) - 1:  # Apply dropout to all layers except the last
            #    x = self.dropout(x, deterministic=not train)
            x = self.final_activation(x)
        return x


def MLP(layers):
    def activation(x):
        return jnp.tanh(x)
        #return jnp.maximum(x, 0)
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            glorot_stddev = 1. / jnp.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev*random.normal(k1, (d_in, d_out))
            b = jnp.zeros(d_out)
            return W, b
        key, *keys = random.split(rng_key, len(layers))
        params = list(map(init_layer, keys, layers[:-1], layers[1:]))
        return params
    def apply(params, inputs):
        for W, b in params[:-1]:
            outputs = jnp.dot(inputs, W) + b
            inputs = activation(outputs)
        W, b = params[-1]
        outputs = jnp.dot(inputs, W) + b
        return outputs
    return init, apply

def MLPDropout(layers, final_nonlin=False):
    if final_nonlin:
        final_activation = jax.nn.softplus
    else:
        final_activation = lambda x: x
    
    def activation(x):
        return jnp.tanh(x)
        #return jnp.relu(x)
        #return jnp.maximum(x, 0)
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            glorot_stddev = 1. / jnp.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev*random.normal(k1, (d_in, d_out))
            b = jnp.zeros(d_out)
            return W, b
            
        key, *keys = random.split(rng_key, len(layers))
        params = list(map(init_layer, keys, layers[:-1], layers[1:]))
        
        return params
    def dropout(inputs, p, rng_key):
        k1, k2 = random.split(rng_key)
        return inputs * random.bernoulli(k1, p=1.0-p, shape=[inputs.shape[0]]) * (1.0/(1-p))
    def apply(params, inputs, p, rng_key):
        for W, b in params[:-1]:
            outputs = jnp.dot(inputs, W) + b
            outputs = activation(outputs)
            inputs = dropout(outputs, p, rng_key)
        W, b = params[-1]
        outputs = final_activation(jnp.dot(inputs, W) + b)
        return outputs
    def apply_eval(params, inputs):
        for W, b in params[:-1]:
            outputs = jnp.dot(inputs, W) + b
            inputs = activation(outputs)
        W, b = params[-1]
        outputs = final_activation(jnp.dot(inputs, W) + b)
        return outputs
    return init, apply, apply_eval



