#!/bin/bash

# Define the variables
noise=0.01
sample_size=128
equation_name="vladislavleva"
equation_number="1"
equation_version="1"
config="base_model.yaml"
file_name="problems_hybrid_noneq_multipl.json"

# Run the Python script with the specified arguments
python scripts/hybrid_BMS.py --noise "$noise" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "hybrid_BMS" --index "test"
