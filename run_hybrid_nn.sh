#!/bin/bash

# Define the variables
noise=0.001
sample_size=128
file_name="problems_hybrid_noneq_add.json"
equation_name="jin"
equation_number="1"
equation_version="1"
config="base_model.yaml"
type="hybrid_nn"

# Run the Python script with the specified arguments
python scripts/hybrid_nn.py --noise "$noise" --weight_decay 10 --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "debug"