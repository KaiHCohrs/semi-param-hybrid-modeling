#!/bin/bash

challenge_name="problems_hybrid_eq_multipl"
file_path_challenge="challenges/$challenge_name.txt"
file_name="$challenge_name.json"
index="eq_beta"
reg=true

# Read the file line by line, skipping the header
tail -n +2 "$file_path_challenge" | while read -r line; do
  # Skip empty lines
  if [[ -z "$line" ]]; then
    continue
  fi

  # Extract the name, number, and version from the line
  set -- $line
  name=$1
  number=$2
  version=$3

  if [ "$reg" = true ]; then
    sbatch srun_hybrid_nn_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg"
  else
    sbatch srun_hybrid_nn_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg"
    sbatch srun_hybrid_ablation_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg"
  fi
done
