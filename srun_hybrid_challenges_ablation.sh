#!/bin/bash

experiment="lrbsablation3"
for scenario in eq noneq; do
  for operator in add multipl; do
    challenge_name="problems_hybrid_${scenario}_${operator}"
    index="${scenario}_${experiment}"

    file_path_challenge="challenges/$challenge_name.txt"
    file_name="$challenge_name.json"

    # Read the file line by line, skipping the header
    first_line=true
    while read -r line; do
      # Skip the first line (header)
      if [ "$first_line" = true ]; then
        first_line=false
        continue
      fi

      # Skip empty lines
      if [[ -z "$line" ]]; then
        continue
      fi

      # Extract the name, number, and version from the line
      set -- $line
      name=$1
      number=$2
      version=$3

      if [ "$scenario" = "eq" ]; then
        echo
        #sbatch srun_hybrid_wd_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg"
        #sbatch srun_hybrid_BMS_single.sh "$name" "$number" "$version" "$file_name" "$index"
        #sbatch srun_hybrid_nn_single.sh "$name" "$number" "$version" "$file_name" "$index"
      else
        sbatch srun_hybrid_ablation_single_ablation.sh "$name" "$number" "$version" "$file_name" "$index"
        #sbatch srun_hybrid_BMS_single.sh "$name" "$number" "$version" "$file_name" "$index"
        sbatch srun_hybrid_nn_single_ablation.sh "$name" "$number" "$version" "$file_name" "$index"
      fi
    done < "$file_path_challenge"
  done
done