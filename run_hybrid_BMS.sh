#!/bin/bash

# Define the variables
noise=0.0001
sample_size=64
equation_name="respiration"
equation_number="1"
equation_version="1"
data_file_name="respiration_syn.csv"
config="debug_model.yaml"
file_name="respiration_problem_noneq.json"
index="debug"
model_type="hybrid_BMS"

# Run the Python script with the specified arguments
python scripts/hybrid_BMS.py --noise "$noise" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$model_type" --index "$index" --data_file_name "$data_file_name"
