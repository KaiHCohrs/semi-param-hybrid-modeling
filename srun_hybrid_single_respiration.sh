#!/bin/bash
#SBATCH --job-name=hybrid_nn_jobs
#SBATCH --output=outputs/hybrid_nn_jobs_%A_%a.out
#SBATCH --error=outputs/hybrid_nn_jobs_%A_%a.err
#SBATCH --exclude=nodo[02]

# Load necessary modules if needed
# module load python

config=base_model.yaml

# Read command line arguments for equation details
equation_name=$1
equation_number=$2
equation_version=$3
file_name=$4
index=$5
REG_VALUE=$6
NOISE=$7
SAMPLE_SIZE=$8
MODEL=$9
data_file_name=${10}
SEED=${11}

# Activate the conda environment
source ~/mambaforge/etc/profile.d/conda.sh
conda activate fluxpart-nn

# Define your Python script command
if [ "$MODEL" = "hybrid_nn" ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise $NOISE --sample_size $SAMPLE_SIZE --weight_decay $REG_VALUE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $MODEL --config $config --index $index --data_file_name $data_file_name --seed $SEED"
elif [ "$MODEL" = "full_nn" ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise $NOISE --sample_size $SAMPLE_SIZE --weight_decay $REG_VALUE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $MODEL --config $config --index $index --data_file_name $data_file_name --seed $SEED"
elif [ "$MODEL" = "partial_physics" ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise $NOISE --sample_size $SAMPLE_SIZE --weight_decay $REG_VALUE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $MODEL --config $config --index $index --data_file_name $data_file_name --seed $SEED"
elif [ "$MODEL" = "full_physics_wp" ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise $NOISE --sample_size $SAMPLE_SIZE --weight_decay $REG_VALUE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $MODEL --config $config --index $index --data_file_name $data_file_name --seed $SEED"
elif [ "$MODEL" = 'hybrid_BMS' ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_BMS.py --noise $NOISE --sample_size $SAMPLE_SIZE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --config $config --model_type $MODEL --index $index --data_file_name $data_file_name --seed $SEED"
elif [ "$MODEL" = 'full_BMS' ]; then
    PYTHON_SCRIPT="python3 scripts/hybrid_BMS.py --noise $NOISE --sample_size $SAMPLE_SIZE --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --config $config --model_type $MODEL --index $index --data_file_name $data_file_name --seed $SEED"
fi

# Print out the current job details
echo "Running job with Model: $MODEL, Noise: $NOISE, Sample Size: $SAMPLE_SIZE, weight decay $REG_VALUE, Equation Name: $equation_name, Equation Number: $equation_number, Equation Version: $equation_version, Seed: $SEED,"

# Execute your Python script command
$PYTHON_SCRIPT