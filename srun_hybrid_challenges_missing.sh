#!/bin/bash

# Define the input file
input_file="results/check_lists/psi_fails.txt"

# Read the file line by line
while IFS=, read -r col1 col2 col3 col4 col5 col6 col7 col8 col9; do
    # Trim leading and trailing spaces from each column
    problem_name=$(echo $col1 | xargs)
    operator=$(echo $col2 | xargs)
    scenario=$(echo $col3 | xargs)
    file_ext=$(echo $col4 | xargs)
    model_type=$(echo $col5 | xargs)
    reg=$(echo $col6 | xargs)
    noise_level=$(echo $col7 | xargs)
    sample_size=$(echo $col8 | xargs)
    index=$(echo $col9 | xargs)

    challenge_name="problems_hybrid_${scenario}_${operator}"

    file_path_challenge="challenges/$challenge_name.txt"
    file_name="$challenge_name.json"

    IFS=_ read -r name number version <<< "$problem_name"

    # Check the value of the third column
    if [ "$model_type" = "all" ]; then
      if [ "$scenario" = "eq" ]; then
        if [ "$file_ext" = "NN" ]; then
          echo
          #sbatch srun_hybrid_nn_single.sh "$name" "$number" "$version" "$file_name" "$index"
          #sbatch srun_hybrid_wd_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg"
        elif [ "$file_ext" = "BMS" ]; then
          echo
          #sbatch srun_hybrid_BMS_single.sh "$name" "$number" "$version" "$file_name" "$index"
        fi      
      elif [ "$scenario" = "noneq" ]; then
        if [ "$file_ext" = "NN" ]; then
          echo
          #sbatch srun_hybrid_nn_single.sh "$name" "$number" "$version" "$file_name" "$index"
        elif [ "$file_ext" = "BMS" ]; then
          echo
          #sbatch srun_hybrid_BMS_single.sh "$name" "$number" "$version" "$file_name" "$index"
        elif [ "$file_ext" = "ablation" ]; then
          echo
          #sbatch srun_hybrid_ablation_single.sh "$name" "$number" "$version" "$file_name" "$index"
        fi
      fi
    else
        sbatch srun_hybrid_single.sh "$name" "$number" "$version" "$file_name" "$index" "$reg" "$noise_level" "$sample_size" "$model_type"
        #echo $name $number $version $file_name $index $reg $noise_level $sample_size $model_type
    fi
done < "$input_file"