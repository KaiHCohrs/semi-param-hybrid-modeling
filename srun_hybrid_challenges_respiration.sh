#!/bin/bash

#root="syn"
#data_file_name="respiration_${root}.csv"
SEED="20"
fin="xi${SEED}"
for root in "obs_nw_${SEED}" "syn_nw1_${SEED}" "syn_nw2_${SEED}"; do
  data_file_name="respiration_${root}.csv"
  for scenario in eq noneq; do
    challenge_name="respiration_problem_${scenario}"
    file_name="$challenge_name.json"
    index="${root}_${fin}_${scenario}"
    if [ "$scenario" = "eq" ]; then
      echo
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "0.01" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED" 
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "0.1" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "1" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "10" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name" "$SEED"
    else
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "full_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "full_BMS" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "1" "$file_name" "$index" "None" "0.001" "512" "partial_physics" "$data_file_name" "$SEED"
    fi
  done
done

for root in "obs_w_${SEED}" "syn_w1_${SEED}" "syn_w2_${SEED}"; do
  data_file_name="respiration_${root}.csv"
  for scenario in eq noneq; do
    challenge_name="respiration_problem_${scenario}"
    file_name="$challenge_name.json"
    index="${root}_${fin}_${scenario}"
    if [ "$scenario" = "eq" ]; then
      echo
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "0.01" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "0.1" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "1" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "10" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name" "$SEED"
    else
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "0.0" "0.001" "512" "hybrid_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "full_nn" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "hybrid_BMS" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "full_BMS" "$data_file_name" "$SEED"
      sbatch srun_hybrid_single_respiration.sh "respiration" "1" "2" "$file_name" "$index" "None" "0.001" "512" "partial_physics" "$data_file_name" "$SEED"
    fi
  done
done