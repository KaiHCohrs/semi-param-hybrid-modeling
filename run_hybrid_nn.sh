#!/bin/bash

# Define the variables
noise=0.01
sample_size=512
file_name="respiration_problem_noneq.json"
equation_name="respiration"
equation_number="1"
equation_version="1"
config="base_model.yaml"
type="partial_physics"
weight_decay="None"
#OPTIMIZER="adam"
#BS=256
#LRNET=0.01
#LRPARAM=0.1
index="debug"
data_file_name="respiration_syn2.csv"


# Run the Python script with the specified arguments
#python scripts/hybrid_nn.py --noise "$noise" --weight_decay "$weight_decay" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "$index"  --optimizer $OPTIMIZER --bs $BS --lr_param $LRPARAM --lr_net $LRNET #--data_file_name "$data_file_name"
python scripts/hybrid_nn.py --noise "$noise" --weight_decay "$weight_decay" --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "$index"  --data_file_name "$data_file_name"