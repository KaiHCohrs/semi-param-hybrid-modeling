#!/bin/bash

# Define the variables
noise=0.1
sample_size=128
equation_name="jin"
equation_number="1"
equation_version="a"
config="base_model.yaml"

# Run the Python script with the specified arguments
python scripts/hybrid_nn.py --noise "$noise" --sample_size "$sample_size" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "beta"
