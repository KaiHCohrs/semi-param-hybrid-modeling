#!/bin/bash

# Define the variables
noise=0.01
sample_size=512
file_name="problems_hybrid_eq_add.json"
equation_name="jin"
equation_number="1"
equation_version="1"
config="base_model.yaml"
type="hybrid_nn"
OPTIMIZER="sgd"
BS=64
LRNET=0.1
LRPARAM=0.001
index="debug"

# Run the Python script with the specified arguments
python scripts/hybrid_nn.py --noise "$noise" --weight_decay 10 --sample_size "$sample_size" --file_name "$file_name" --equation_name "$equation_name" --equation_number "$equation_number" --equation_version "$equation_version" --config "$config" --model_type "$type" --index "$index"  --optimizer $OPTIMIZER --bs $BS --lr_param $LRPARAM --lr_net $LRNET