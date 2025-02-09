#!/bin/bash

#root="syn"
#data_file_name="respiration_${root}.csv"
fin='mu42'
for root in obs1 syn2 syn3; do
  data_file_name="respiration_${root}.csv"
  for scenario in eq noneq; do
    challenge_name="respiration_problem_${scenario}"
    file_name="$challenge_name.json"
    index="${root}_${fin}_${scenario}"
    if [ "$scenario" = "eq" ]; then
      echo
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "0.01" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "0.1" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "1" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "10" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name"
    else
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "full_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "full_BMS" "$data_file_name"
      sbatch srun_hybrid_single.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "partial_physics" "$data_file_name"
    fi
  done
done

for root in obs syn syn1; do
  data_file_name="respiration_${root}.csv"
  for scenario in eq noneq; do
    challenge_name="respiration_problem_${scenario}"
    file_name="$challenge_name.json"
    index="${root}_${fin}_${scenario}"
    if [ "$scenario" = "eq" ]; then
      echo
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "0.01" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "0.1" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "1" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "10" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name"
    else
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "full_nn" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name"
      #sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "full_BMS" "$data_file_name"
      sbatch srun_hybrid_single.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "partial_physics" "$data_file_name"
    fi
  done
done