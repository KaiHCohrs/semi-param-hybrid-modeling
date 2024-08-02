#!/bin/bash

# Define the variables
noise=0.01
sample_size=512
file_name="problems_hybrid_noneq_add.json"
equation_name="jin"
equation_number="1"
equation_version="1"
config="base_model.yaml"
type="hybrid_nn"
weight_decay="0"
OPTIMIZER="adam"
BS=256
LRNET=0.01
LRPARAM=0.1
index="debug4"
data_file_name="respiration_obs.csv"


# Run the Python script with the specified arguments
python scripts/hybrid_nn.py --noise "$noise" --weight_decay "$weight_decay" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "$index"  --optimizer $OPTIMIZER --bs $BS --lr_param $LRPARAM --lr_net $LRNET #--data_file_name "$data_file_name"