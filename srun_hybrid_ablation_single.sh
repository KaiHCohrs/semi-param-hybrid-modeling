#!/bin/bash
#SBATCH --job-name=hybrid_nn_jobs
#SBATCH --output=outputs/hybrid_nn_jobs_%A_%a.out
#SBATCH --error=outputs/hybrid_nn_jobs_%A_%a.err
#SBATCH --array=0-63   # Adjust according to the number of combinations (4 noise levels * 4 sample sizes)

# Load necessary modules if needed
# module load python

# Define your noise levels and sample sizes
NOISE_LEVELS=(0.0001 0.001 0.01 0.1)
SAMPLE_SIZES=(32 128 512 2024)
types=("full_nn" "partial_physics" "full_physics_wp")
equation_name="jin"
equation_number=1
equation_version=f
config=base_model.yaml

# Calculate array index
INDEX=$SLURM_ARRAY_TASK_ID

# Calculate noise, sample size, and regularization indices
NUM_NOISE_LEVELS=${#NOISE_LEVELS[@]}
NUM_SAMPLE_SIZES=${#SAMPLE_SIZES[@]}
NUM_types=${#types[@]}

NOISE_INDEX=$(( INDEX % NUM_NOISE_LEVELS ))
SAMPLE_INDEX=$(( (INDEX / NUM_NOISE_LEVELS) % NUM_SAMPLE_SIZES ))
type_INDEX=$(( INDEX / (NUM_NOISE_LEVELS * NUM_SAMPLE_SIZES) ))

# Retrieve noise, sample size, and regularization values
NOISE=${NOISE_LEVELS[$NOISE_INDEX]}
SAMPLE_SIZE=${SAMPLE_SIZES[$SAMPLE_INDEX]}
type_VALUE=${types[$type_INDEX]}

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
PYTHON_SCRIPT="python3 scripts/hybrid_nn.py --noise $NOISE --sample_size $SAMPLE_SIZE --weight_decay None --file_name $file_name --equation_name $equation_name --equation_number $equation_number --equation_version $equation_version --model_type $type_VALUE --config $config --index $index"

# Print out the current job details
echo "Running job with Noise: $NOISE, Sample Size: $SAMPLE_SIZE, Model type: $type_VALUE, Equation Name: $equation_name, Equation Number: $equation_number, Equation Version: $equation_version"

# Execute your Python script command
$PYTHON_SCRIPT