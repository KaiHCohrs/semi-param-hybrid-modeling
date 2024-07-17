#!/bin/bash

# Define the variables
noise=0.001
sample_size=32
equation_name="jin"
equation_number="1"
equation_version="1"
config="base_model.yaml"
file_name="problems_hybrid_noneq_add.json"

# Run the Python script with the specified arguments
python scripts/hybrid_BMS.py --noise "$noise" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "hybrid_BMS" --index "performance_test"
