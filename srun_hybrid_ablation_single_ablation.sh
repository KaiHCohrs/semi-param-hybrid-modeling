#!/bin/bash
#SBATCH --job-name=hybrid_nn_jobs
#SBATCH --output=outputs_abl/hybrid_nn_jobs_%A_%a.out
#SBATCH --error=outputs_abl/hybrid_nn_jobs_%A_%a.err
#SBATCH --array=0-15 # 39 # 79 # Adjust according to the number of combinations (4 noise levels * 4 sample sizes)
#SBATCH --exclude=nodo[02]

# Load necessary modules if needed
# module load python

# Define your noise levels and sample sizes
OPTIMIZERS=("adam", "sgd") # ("adamf") # ("adam" "sgd")
BSS=(32) #(32 64 128 256 512)
TYPES=("partial_physics" "full_physics_wp")
LRPARAMS=(0.0001 0.001 0.01 0.1)

config=base_model.yaml

# Calculate array index
INDEX=$SLURM_ARRAY_TASK_ID

# Calculate the number of items in each array
NUM_OPTIMIZERS=${#OPTIMIZERS[@]}
NUM_BSS=${#BSS[@]}
NUM_TYPES=${#TYPES[@]}
NUM_LRPARAMS=${#LRPARAMS[@]}

# Total combinations
TOTAL_COMBINATIONS=$((NUM_OPTIMIZERS * NUM_BSS * NUM_TYPES * NUM_LRPARAMS))

# Ensure the SLURM_ARRAY_TASK_ID does not exceed the total combinations
if (( INDEX >= TOTAL_COMBINATIONS )); then
  echo "Error: INDEX exceeds TOTAL_COMBINATIONS"
  exit 1
fi

# Calculate indices
OPTIMIZER_INDEX=$((INDEX / (NUM_BSS * NUM_TYPES * NUM_LRPARAMS)))
REMAINING_INDEX=$((INDEX % (NUM_BSS * NUM_TYPES * NUM_LRPARAMS)))
BS_INDEX=$((REMAINING_INDEX / (NUM_TYPES * NUM_LRPARAMS)))
REMAINING_INDEX=$((REMAINING_INDEX % (NUM_TYPES * NUM_LRPARAMS)))
TYPE_INDEX=$((REMAINING_INDEX / NUM_LRPARAMS))
LRPARAM_INDEX=$((REMAINING_INDEX % NUM_LRPARAMS))

# Retrieve optimizer, batch size, model type, and learning rate parameter values
OPTIMIZER=${OPTIMIZERS[$OPTIMIZER_INDEX]}
BS=${BSS[$BS_INDEX]}
TYPE=${TYPES[$TYPE_INDEX]}
LRPARAM=${LRPARAMS[$LRPARAM_INDEX]}

# Read command line arguments for equation details
equation_name=$1
equation_number=$2
equation_version=$3
file_name=$4
index=$5


# Activate the conda environment
source ~/mambaforge/etc/profile.d/conda.sh
conda activate fluxpart-nn

# Define your Python script command
PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise 0.01 --sample_size 32 --weight_decay None --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $TYPE --config $config --index $index --optimizer $OPTIMIZER --bs $BS --lr_param $LRPARAM --lr_net 0.01"

# Print out the current job details
echo "Running job with Noise: 0.01, Sample Size: 32, Model type: $TYPE, Equation Name: $equation_name, Equation Number: $equation_number, Equation Version: $equation_version, Optimizer: $OPTIMIZER, Batch Size: $BS, Learning Rate Param: $LRPARAM, Learning Rate Net: 0.01".

# Execute your Python script command
$PYTHON_SCRIPT