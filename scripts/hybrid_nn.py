import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from hybridmodeling.models.models import EnsembleHybridJNN, EnsembleHybridJNNFLX, EnsembleHybridJNNFLX2
from scipy.stats import norm
import json
import yaml
import jax.numpy as jnp
import time

def convert_wd(value):
    if value == "None":
        value = None
    else:
        value = float(value)
    return value


def main(noise, sample_size, weight_decay, file_name, equation_name, equation_number, equation_version, config, model_type, index):
    file =  f'{equation_name}_{equation_number}_noise{noise}_train{sample_size}_data.csv'
    data_path = Path(__file__).parent.parent.parent / 'SR-Data-Fabric' / 'data' / file
    base_path =  Path(__file__).parent.parent
    
    if index is None:
        index = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")
    
    # Load the data
    data = pd.read_csv(data_path)
    
    # Open results and check if already exist
    if weight_decay is not None:
        results_path = base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_NN_results_{index}.csv"
    else:
        results_path = base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_ablation_results_{index}.csv"
        
    # Load the csv from results_path if existent
    if results_path.exists():
        df = pd.read_csv(results_path)
        if weight_decay is None:
            if df[(df['noise_level'] == noise) & (df['sample_size'] == sample_size) & (df['type'] == model_type)].shape[0] > 0:
                print(f"Results already exist for noise level {noise}, sample size {sample_size} and model_type {model_type}")
                return
        else:
            if df[(df['noise_level'] == noise) & (df['sample_size'] == sample_size) & (df['weight_decay'] == weight_decay)].shape[0] > 0:
                print(f"Results already exist for noise level {noise}, sample size {sample_size} and weight decay {weight_decay}")
                return
    
        if df['noise_level'].nunique() == 1 and df['sample_size'].nunique() == 1:
            print(f"Results already exist for noise level {noise} and sample size {sample_size}")
            return
        else:
            print(f"Results already exist for noise level {noise} and sample size {sample_size}")
    
    
    equation_configs = json.load(open(base_path / f"data/{file_name}"))
    configs = yaml.load(open(base_path / f"configurations/{config}"), Loader=yaml.FullLoader)
    model_config = configs['model_config']
    trainer_config  = configs['trainer_config']
    if weight_decay is not None:
        trainer_config['weight_decay'] = weight_decay
        
    # find from the list of configs in equation configs the one that has "name" equal to f'{equation_name}_{equation_number}_{equation_version}'
    equation_config = next((config for config in equation_configs if config['name'] == f'{equation_name}_{equation_number}_{equation_version}'), None)

    # The parameters that are not in the equation_config['parameters'] are considered as fixed parameters
    for p, v in equation_config['parameter_values'].items(): 
        if p not in equation_config['parameters']:
            equation_config['fp'] = equation_config['fp'].replace(p, str(v))
    
    if model_type == 'full_nn':
        trainer_config["init_lr_net"] = 10*trainer_config["init_lr_net"]
        equation_config['type'] = "fa"
        inputs = sum([1 for i in range(10) if f"x{i}" in equation_config['equation_gt']])
        equation_config['fa_input'] = list(range(inputs))
        equation_config['parameters'] = []
    elif model_type == 'full_physics_wp':
        equation_config['fp'] = equation_config['equation_gt']
        for p, v in equation_config['parameter_values'].items(): 
            if p not in equation_config['parameters']:
                equation_config['fp'] = equation_config['fp'].replace(p, str(v))
        equation_config['type'] = "fp"
    elif model_type == 'full_physics_wop':
        equation_config['parameters'] = equation_config['parameter_values'].keys()
        equation_config['fp'] = equation_config['equation_gt']
        equation_config['type'] = "fp"
    elif model_type == 'partial_physics':
        equation_config['type'] = "fp + b0"
        equation_config['parameters'].append('b0')
                
    for p, v in equation_config['parameter_values'].items():
        if p not in equation_config['parameters']:
            equation_config['type'] = equation_config['type'].replace(p, str(v))            
    
    # Initialize the hybrid model
    hybrid_nn = EnsembleHybridJNNFLX(model_config, trainer_config, equation_config)
    
    # Get the training data
    X_train = data[data['scenario']=='train'][['x0', 'x1']].values
    Y_train = data[data['scenario']=='train'][['y_obs']].values
    
    # Get the test data
    X_test = data[data['scenario']=='test'][['x0', 'x1']].values
    Y_test = data[data['scenario']=='test'][['y']].values
    
    # Get the OOD test data
    X_test_x0OOD = data[data['scenario']=='test_x0'][['x0', 'x1']].values
    Y_test_x0OOD = data[data['scenario']=='test_x0'][['y']].values
    
    X_test_x1OOD = data[data['scenario']=='test_x1'][['x0', 'x1']].values
    Y_test_x1OOD = data[data['scenario']=='test_x1'][['y']].values
    
    X_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['x0', 'x1']].values
    Y_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['y']].values
    
    # Fit the model on the training data
    hybrid_nn.fit(X_train, Y_train)
    
    if model_type in ['full_physics_wp', 'full_physics_wop', 'partial_physics']:
        Y_train = Y_train.flatten()
        Y_test = Y_test.flatten()
        Y_test_x0OOD = Y_test_x0OOD.flatten()
        Y_test_x1OOD = Y_test_x1OOD.flatten()
        Y_test_x0x1OOD = Y_test_x0x1OOD.flatten()
    
    score_train = hybrid_nn.v_score(X_train, Y_train)
    print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
    print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")
    
    X_train = data[data['scenario']=='train'][['x0', 'x1']].values
    Y_train = data[data['scenario']=='train'][['y']].values
    
    if model_type in ['full_physics_wp', 'full_physics_wop', 'partial_physics']:
        Y_train = Y_train.flatten()
    
    # Score the model on the test data
    score_train = hybrid_nn.v_score(X_train, Y_train)
    score_test = hybrid_nn.v_score(X_test, Y_test)
    score_test_x0OOD = hybrid_nn.v_score(X_test_x0OOD, Y_test_x0OOD)
    score_test_x1OOD = hybrid_nn.v_score(X_test_x1OOD, Y_test_x1OOD)
    score_test_x0x1OOD = hybrid_nn.v_score(X_test_x0x1OOD, Y_test_x0x1OOD)
    
    # Print the score
    print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
    print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")
    print(f"Test RMSE (OOD): {score_test[0].mean()} +/- {score_test[0].std()} (min: {score_test[0].min()}, max: {score_test[0].max()})")
    print(f"Test R2 (OOD): {score_test[1].mean()} +/- {score_test[1].std()} (min: {score_test[1].min()}, max: {score_test[1].max()})")
    print(f"Test RMSE (OOD x0): {score_test_x0OOD[0].mean()} +/- {score_test_x0OOD[0].std()} (min: {score_test_x0OOD[0].min()}, max: {score_test_x0OOD[0].max()})")
    print(f"Test R2 (OOD x0): {score_test_x0OOD[1].mean()} +/- {score_test_x0OOD[1].std()} (min: {score_test_x0OOD[1].min()}, max: {score_test_x0OOD[1].max()})")
    print(f"Test RMSE (OOD x1): {score_test_x1OOD[0].mean()} +/- {score_test_x1OOD[0].std()} (min: {score_test_x1OOD[0].min()}, max: {score_test_x1OOD[0].max()})")
    print(f"Test R2 (OOD x1): {score_test_x1OOD[1].mean()} +/- {score_test_x1OOD[1].std()} (min: {score_test_x1OOD[1].min()}, max: {score_test_x1OOD[1].max()})")
    print(f"Test RMSE (OOD x0x1): {score_test_x0x1OOD[0].mean()} +/- {score_test_x0x1OOD[0].std()} (min: {score_test_x0x1OOD[0].min()}, max: {score_test_x0x1OOD[0].max()})")
    print(f"Test R2 (OOD x0x1): {score_test_x0x1OOD[1].mean()} +/- {score_test_x0x1OOD[1].std()} (min: {score_test_x0x1OOD[1].min()}, max: {score_test_x0x1OOD[1].max()})")
    
    inferred_parameter = hybrid_nn.params_best
    
    # Store all performances with the inferred parameter values per index in a dataframe
    df = pd.DataFrame(inferred_parameter, columns=equation_config['parameter_values'].keys())

    for p, v in equation_config['parameter_values'].items():
        if p not in equation_config['parameters']:
            df[p] = None
                
    df['RMSE_train'] = score_train[0]
    df['R2_train'] = score_train[1]
    df['RMSE_test'] = score_test[0]
    df['R2_test'] = score_test[1]
    df['RMSE_test_x0OOD'] = score_test_x0OOD[0]
    df['R2_test_x0OOD'] = score_test_x0OOD[1]
    df['RMSE_test_x1OOD'] = score_test_x1OOD[0]
    df['R2_test_x1OOD'] = score_test_x1OOD[1]
    df['RMSE_test_x0x1OOD'] = score_test_x0x1OOD[0]
    df['R2_test_x0x1OOD'] = score_test_x0x1OOD[1]
    df['noise_level'] = noise
    df['sample_size'] = sample_size
    if weight_decay is not None:
        df['weight_decay'] = weight_decay
    else:
        df['type'] = model_type
    df['i'] = np.arange(model_config['ensemble_size'])
    
    # wait a random amount of time to avoid conflicts
    time.sleep(np.random.randint(1, 60))
    
    # Store in a csv in results folder with name {equation_name}_{equation_number}_{equation_version}_results.csv
    df.to_csv(results_path, mode='a',  header=not results_path.exists(), index=False)
    
    # Get parameter values from equation config
    parameter_values = np.array(list(equation_config['parameter_values'].values()))
    
    bias = np.mean(inferred_parameter, axis=0) - parameter_values
    spread = np.std(inferred_parameter, axis=0)
    mae = np.mean(np.abs(inferred_parameter - parameter_values), axis=0)
    mse = np.mean((inferred_parameter - parameter_values) ** 2, axis=0)
    mad = np.median(np.abs(inferred_parameter - np.median(inferred_parameter, axis=0)), axis=0)
    cv = spread / np.mean(inferred_parameter, axis=0)
    n = inferred_parameter.shape[0]
    mean_inferred = np.mean(inferred_parameter, axis=0)
    ci_half_width = norm.ppf(0.975) * (spread / np.sqrt(n))
    ci_lower = mean_inferred - ci_half_width
    ci_upper = mean_inferred + ci_half_width
    
    # find index of equation_config['parameters'] in equation_config['parameter_values']

    if equation_config['parameters'] == []:
        print("No parameters to infer")
    else:
        indices = np.array([list(equation_config['parameter_values'].keys()).index(p) for p in equation_config['parameters']])
        print("Parameters:", equation_config['parameters'])
        print("True values:", parameter_values[indices])
        print("Mean:", mean_inferred[indices])
        print("Bias:", bias[indices])
        print("Spread (Standard Deviation):", spread[indices])
        print("Mean Absolute Error (MAE):", mae[indices])
        print("Mean Squared Error (MSE):", mse[indices])
        print("Median Absolute Deviation (MAD):", mad[indices])
        print("Coefficient of Variation (CV):", cv[indices])
        print("95% Confidence Interval (CI):")
        print(" Lower bound:", ci_lower[indices])
        print(" Upper bound:", ci_upper[indices])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hybrid modeling experiment")
    parser.add_argument("--noise", type=float, required=True, help="Noise level in the data")
    parser.add_argument("--sample_size", type=int, required=True, help="Sample size for training")
    parser.add_argument("--weight_decay", type=str, default=0.0, help="Weight decay for the model")
    parser.add_argument("--file_name", type=str, required=True, help="Name of the file with equations")
    parser.add_argument("--equation_name", type=str, required=True, help="Name of the equation")
    parser.add_argument("--equation_number", type=str, required=True, help="Number of the equation")
    parser.add_argument("--equation_version", type=str, required=True, help="Version of the equation")
    parser.add_argument("--config", type=str, required=True, help="Configuration file")
    parser.add_argument("--model_type", type=str, default='hybrid', help="Special types of training: full_nn, full_physics_wp, full_physics_wop, partial_physics, hybrid")
    parser.add_argument("--index", type=str, default=None, help="Index to mark experiment.")

    args = parser.parse_args()
    args.weight_decay = convert_wd(args.weight_decay)
    
    main(args.noise, args.sample_size, args.weight_decay, args.file_name, args.equation_name, args.equation_number, args.equation_version, args.config, args.model_type, args.index)
    
    