#!/bin/bash

# Define the variables
noise=0.0001
sample_size=32
equation_name="vladislavleva"
equation_number="8"
equation_version="6"
config="base_model.yaml"
file_name="problems_hybrid_eq_multipl.json"

# Run the Python script with the specified arguments
python scripts/hybrid_BMS.py --noise "$noise" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "full_BMS" --index "eq_gamma"
