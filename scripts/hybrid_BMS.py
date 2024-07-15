import argparse
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from hybridmodeling.models.models import EnsembleHybridJNN
from scipy.stats import norm
import json
import yaml

import warnings
import random as rd
warnings.filterwarnings('ignore')

current_dir = os.path.dirname(os.path.abspath(__file__))
module_path = os.path.join(current_dir, '../machine-scientist/')
sys.path.append(os.path.join(current_dir, '../machine-scientist/'))
sys.path.append(os.path.join(current_dir, '../machine-scientist/Prior/'))

from mcmc import *
from parallel import *
from fit_prior import read_prior_par
from ipywidgets import IntProgress
from IPython.display import display
from copy import deepcopy

def main(noise, sample_size, file_name, equation_name, equation_number, equation_version, config, model_type, index):
    file =  f'{equation_name}_{equation_number}_noise{noise}_train{sample_size}_data.csv'
    data_path = Path(__file__).parent.parent.parent / 'SR-Data-Fabric' / 'data' / file
    base_path =  Path(__file__).parent.parent

    if index is None:
        index = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")
    
    # Load the data
    data = pd.read_csv(data_path)
    
    equation_configs = json.load(open(base_path / f"data/{file_name}"))
    configs = yaml.load(open(base_path / f"configurations/{config}"), Loader=yaml.FullLoader)

    MCMC_config = configs['MCMC_config']

    # find from the list of configs in equation configs the one that has "name" equal to f'{equation_name}_{equation_number}_{equation_version}'
    equation_config = next((config for config in equation_configs if config['name'] == f'{equation_name}_{equation_number}_{equation_version}'), None)

    # Get the training data
    X_var = [col for col in data.columns if 'x' in col]
    
    X_train = data[data['scenario']=='train'][X_var].values
    Y_train = data[data['scenario']=='train'][['y_obs']].values
    
    # Get the test data
    X_test = data[data['scenario']=='test'][X_var].values
    Y_test = data[data['scenario']=='test'][['y']].values
    
    # Get the OOD test data
    X_test_x0OOD = data[data['scenario']=='test_x0'][X_var].values
    Y_test_x0OOD = data[data['scenario']=='test_x0'][['y']].values
    
    X_test_x1OOD = data[data['scenario']=='test_x1'][X_var].values
    Y_test_x1OOD = data[data['scenario']=='test_x1'][['y']].values
    
    X_test_x0x1OOD = data[data['scenario']=='test_x0x1'][X_var].values
    Y_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['y']].values
    
    # Read the hyperparameters for the prior
    prior_path = os.path.join(current_dir, '../machine-scientist/Prior/final_prior_param_sq.named_equations.nv13.np13.2016-09-01 17:05:57.196882.dat')
    prior_par = read_prior_par(prior_path)
    Ts = [1] + [1.04**k for k in range(1, 20)]
    
    fixed_term = equation_config['fp']
    
    for i in range(13):
        fixed_term = fixed_term.replace(f'a{i}', f'_a{i}_')
    if equation_config['type'] in ['fa + fp', 'fp + fa']:
        fixed_term_op = '+'
    elif equation_config['type'] in ['fa * fp', 'fp * fa']:
        fixed_term_op = '*'
    elif equation_config['type'] in ['fp / fa']:
        fixed_term_op = '/'
    elif equation_config['type'] in ['fa / fp']:
        fixed_term_op = '*'
        equation_config['fp'] = f'1 / ({equation_config["fp"]})'
    fa_input = [f'x{i}' for i in equation_config['fa_input']]
    # compute the difference between list X_var and [f'x{i}' for i in equation_config['fa_input']]
    extra_variables = [var for var in X_var if var not in fa_input]
    
    X_train = pd.DataFrame(X_train, columns=[f'x{i}' for i in range(X_train.shape[1])])
    Y_train = pd.Series(Y_train.flatten())

    if model_type == 'hybrid':
        pms = Parallel(
            Ts,
            variables=fa_input, # exclude eff from the list of features
            parameters=['b%d' % i for i in range(9)],
            x=X_train, y=Y_train,
            prior_par=prior_par,
            fixed_term=f'({fixed_term})',
            fixed_term_op=fixed_term_op, 
            extra_variables=extra_variables, # add eff as an extra feature, only used in the fixed factor
        )
    elif model_type == 'full_BMS':
        equation_config['type'] = "fa"
        pms = Parallel(
            Ts,
            variables=X_var,
            parameters=['b%d' % i for i in range(9)],
            x=X_train, y=Y_train,
            prior_par=prior_par,
        )

    # Number of MCMC steps
    nstep = int(MCMC_config['burn_in'] + MCMC_config['lag']*MCMC_config['samples'])

    # Draw a progress bar to keep track of the MCMC progress
    f = IntProgress(min=0, max=nstep, description='Running:') # instantiate the bar
    display(f)

    # MCMC
    models = list()
    dls = list()
    parameters = list()
    description_lengths, mdl, mdl_model = [], np.inf, None
    
    for i in range(nstep):
        # MCMC update
        pms.mcmc_step() # MCMC step within each T
        pms.tree_swap() # Attempt to swap two randomly selected consecutive temps
        # Add the description length to the trace
        description_lengths.append(pms.t1.E)
        
        # Add a trace of models and description lengths and parameters
        if i >= MCMC_config['burn_in']: # Burn-in phase
            if i % MCMC_config['lag'] == 0:
                models.append(deepcopy(pms.t1))
                dls.append(pms.t1.E)
                if model_type == 'hybrid':
                    parameters.append([pms.t1.__dict__['par_values']['d0'][f'_{parameter}_'] for parameter in equation_config['parameters']])
    
        # Check if this is the MDL expression so far
        if pms.t1.E < mdl:
            mdl, mdl_model = pms.t1.E, deepcopy(pms.t1)
        # Update the progress bar
        f.value += 1
    
    # Store best model
    models.append(mdl_model)
    dls.append(mdl)
    if model_type == 'hybrid':
        parameters.append([mdl_model.__dict__['par_values']['d0'][f'_{parameter}_'] for parameter in equation_config['parameters']])
    
    # Define posterior predictive model
    class EnsembleBMS():
        def __init__(self, models):
            self.models = models

        def predict(self, x):
            x = pd.DataFrame(x, columns=[f'x{i}' for i in range(x.shape[1])])
            return np.mean([model.predict(x) for model in models], axis=0)

        def posterior(self, x):
            x = pd.DataFrame(x, columns=[f'x{i}' for i in range(x.shape[1])])
            return np.array([model.predict(x) for model in models])
    
        def v_mean_squared_error(self, y_true, y_pred):
            y_true = np.broadcast_to(y_true, y_pred.shape)        
            squared_diff = (y_pred - y_true) ** 2
            mse = np.mean(squared_diff, axis=1)
            rmse = np.sqrt(mse)
            return rmse

        def v_r2_score(self, y_true, y_pred):
            y_true = np.broadcast_to(y_true, y_pred.shape)
            y_mean = np.mean(y_true, axis=1)
            total_ss = np.sum((y_true - y_mean[:, None]) ** 2, axis=1)
            residual_ss = np.sum((y_pred - y_true) ** 2, axis=1)
            r2_score = 1 - (residual_ss / total_ss)        
            return r2_score
    
        def v_score(self, x, y):
            y_pred = self.posterior(x)
            y = y.flatten()
            return  self.v_mean_squared_error(y, y_pred), self.v_r2_score(y, y_pred)

    bms_models = EnsembleBMS(models)
    
    X_train = data[data['scenario']=='train'][X_var].values
    Y_train = data[data['scenario']=='train'][['y_obs']].values
    
    score_train = bms_models.v_score(X_train, Y_train)
    print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
    print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")
    
    X_train = data[data['scenario']=='train'][X_var].values
    Y_train = data[data['scenario']=='train'][['y']].values
    
    # Score the model on the test data
    score_train = bms_models.v_score(X_train, Y_train)
    train_range = Y_train.max() - Y_train.min()
    train_mean = Y_train.mean()
    NRMSE_train_range = score_train[0] / train_range
    NRMSE_train_mean = score_train[0] / train_mean
    
    score_test = bms_models.v_score(X_test, Y_test)
    test_range = Y_test.max() - Y_test.min()
    test_mean = Y_test.mean()
    NRMSE_test_range = score_test[0] / test_range
    NRMSE_test_mean = score_test[0] / test_mean

    score_test_x0OOD = bms_models.v_score(X_test_x0OOD, Y_test_x0OOD)
    test_x0OOD_range = Y_test_x0OOD.max() - Y_test_x0OOD.min()
    test_x0OOD_mean = Y_test_x0OOD.mean()
    NRMSE_test_x0OOD_mean = score_test_x0OOD[0] / test_x0OOD_mean
    NRMSE_test_x0OOD_range = score_test_x0OOD[0] / test_x0OOD_range
    
    score_test_x1OOD = bms_models.v_score(X_test_x1OOD, Y_test_x1OOD)
    test_x1OOD_range = Y_test_x1OOD.max() - Y_test_x1OOD.min()
    test_x1OOD_mean = Y_test_x1OOD.mean()
    NRMSE_test_x1OOD_mean = score_test_x1OOD[0] / test_x1OOD_mean
    NRMSE_test_x1OOD_range = score_test_x1OOD[0] / test_x1OOD_range
    
    score_test_x0x1OOD = bms_models.v_score(X_test_x0x1OOD, Y_test_x0x1OOD)
    test_x0x1OOD_range = Y_test_x0x1OOD.max() - Y_test_x0x1OOD.min()
    test_x0x1OOD_mean = Y_test_x0x1OOD.mean()
    NRMSE_test_x0x1OOD_mean = score_test_x0x1OOD[0] / test_x0x1OOD_mean
    NRMSE_test_x0x1OOD_range = score_test_x0x1OOD[0] / test_x0x1OOD_range    
    
    # Print the score
    print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
    print(f"Train NRMSE (clean) range: {NRMSE_train_range.mean()} +/- {NRMSE_train_range.std()} (min: {NRMSE_train_range.min()}, max: {NRMSE_train_range.max()})")
    print(f"Train NRMSE (clean) mean: {NRMSE_train_mean.mean()} +/- {NRMSE_train_mean.std()} (min: {NRMSE_train_mean.min()}, max: {NRMSE_train_mean.max()})") 
    print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")
    print(f"Test RMSE (ID): {score_test[0].mean()} +/- {score_test[0].std()} (min: {score_test[0].min()}, max: {score_test[0].max()})")
    print(f"Test NRMSE (ID) range: {NRMSE_test_range.mean()} +/- {NRMSE_test_range.std()} (min: {NRMSE_test_range.min()}, max: {NRMSE_test_range.max()})")
    print(f"Test NRMSE (ID) mean: {NRMSE_test_mean.mean()} +/- {NRMSE_test_mean.std()} (min: {NRMSE_test_mean.min()}, max: {NRMSE_test_mean.max()})")
    print(f"Test R2 (ID): {score_test[1].mean()} +/- {score_test[1].std()} (min: {score_test[1].min()}, max: {score_test[1].max()})")
    print(f"Test RMSE (OOD x0): {score_test_x0OOD[0].mean()} +/- {score_test_x0OOD[0].std()} (min: {score_test_x0OOD[0].min()}, max: {score_test_x0OOD[0].max()})")
    print(f"Test NRMSE (OOD x0) range: {NRMSE_test_x0OOD_range.mean()} +/- {NRMSE_test_x0OOD_range.std()} (min: {NRMSE_test_x0OOD_range.min()}, max: {NRMSE_test_x0OOD_range.max()})")
    print(f"Test NRMSE (OOD x0) mean: {NRMSE_test_x0OOD_mean.mean()} +/- {NRMSE_test_x0OOD_mean.std()} (min: {NRMSE_test_x0OOD_mean.min()}, max: {NRMSE_test_x0OOD_mean.max()})")
    print(f"Test R2 (OOD x0): {score_test_x0OOD[1].mean()} +/- {score_test_x0OOD[1].std()} (min: {score_test_x0OOD[1].min()}, max: {score_test_x0OOD[1].max()})")
    print(f"Test RMSE (OOD x1): {score_test_x1OOD[0].mean()} +/- {score_test_x1OOD[0].std()} (min: {score_test_x1OOD[0].min()}, max: {score_test_x1OOD[0].max()})")
    print(f"Test NRMSE (OOD x1) range: {NRMSE_test_x1OOD_range.mean()} +/- {NRMSE_test_x1OOD_range.std()} (min: {NRMSE_test_x1OOD_range.min()}, max: {NRMSE_test_x1OOD_range.max()})")
    print(f"Test NRMSE (OOD x1) mean: {NRMSE_test_x1OOD_mean.mean()} +/- {NRMSE_test_x1OOD_mean.std()} (min: {NRMSE_test_x1OOD_mean.min()}, max: {NRMSE_test_x1OOD_mean.max()})")
    print(f"Test R2 (OOD x1): {score_test_x1OOD[1].mean()} +/- {score_test_x1OOD[1].std()} (min: {score_test_x1OOD[1].min()}, max: {score_test_x1OOD[1].max()})")
    print(f"Test RMSE (OOD x0x1): {score_test_x0x1OOD[0].mean()} +/- {score_test_x0x1OOD[0].std()} (min: {score_test_x0x1OOD[0].min()}, max: {score_test_x0x1OOD[0].max()})")
    print(f"Test NRMSE (OOD x0x1) range: {NRMSE_test_x0x1OOD_range.mean()} +/- {NRMSE_test_x0x1OOD_range.std()} (min: {NRMSE_test_x0x1OOD_range.min()}, max: {NRMSE_test_x0x1OOD_range.max()})")
    print(f"Test NRMSE (OOD x0x1) mean: {NRMSE_test_x0x1OOD_mean.mean()} +/- {NRMSE_test_x0x1OOD_mean.std()} (min: {NRMSE_test_x0x1OOD_mean.min()}, max: {NRMSE_test_x0x1OOD_mean.max()})")
    print(f"Test R2 (OOD x0x1): {score_test_x0x1OOD[1].mean()} +/- {score_test_x0x1OOD[1].std()} (min: {score_test_x0x1OOD[1].min()}, max: {score_test_x0x1OOD[1].max()})")
    
    inferred_parameter = np.array(parameters)
    
    # Store all performances with the inferred parameter values per index in a dataframe
    df = pd.DataFrame(inferred_parameter, columns=equation_config['parameters'])
    df['RMSE_train'] = score_train[0]
    df['R2_train'] = score_train[1]
    df['NRMSE_train_range'] = NRMSE_train_range
    df['NRMSE_train_mean'] = NRMSE_train_mean
    df['RMSE_test'] = score_test[0]
    df['NRMSE_test_range'] = NRMSE_test_range
    df['NRMSE_test_mean'] = NRMSE_test_mean
    df['R2_test'] = score_test[1]
    df['RMSE_test_x0OOD'] = score_test_x0OOD[0]
    df['NRMS_test_x0OOD_range'] = NRMSE_test_x0OOD_range
    df['NRMS_test_x0OOD_mean'] = NRMSE_test_x0OOD_mean
    df['R2_test_x0OOD'] = score_test_x0OOD[1]
    df['RMSE_test_x1OOD'] = score_test_x1OOD[0]
    df['NRMS_test_x1OOD_range'] = NRMSE_test_x1OOD_range
    df['NRMS_test_x1OOD_mean'] = NRMSE_test_x1OOD_mean
    df['R2_test_x1OOD'] = score_test_x1OOD[1]
    df['RMSE_test_x0x1OOD'] = score_test_x0x1OOD[0]
    df['NRMS_test_x0x1OOD_range'] = NRMSE_test_x0x1OOD_range
    df['NRMS_test_x0x1OOD_mean'] = NRMSE_test_x0x1OOD_mean
    df['R2_test_x0x1OOD'] = score_test_x0x1OOD[1]
    df['noise_level'] = noise
    df['sample_size'] = sample_size
    df["DL"] = dls
    df["Model"] = models
    df['model_type'] = model_type
    df['i'] = np.arange(MCMC_config['samples']+1)
    
    # Store in a csv in results folder with name {equation_name}_{equation_number}_{equation_version}_results.csv
    results_path = base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_BMS_results_{index}.csv"
    df.to_csv(results_path, mode='a',  header=not results_path.exists(), index=False)
    
    # Get parameter values from equation config
    parameter_values = np.array([equation_config['parameter_values'][parameter] for parameter in equation_config['parameters']])
    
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
    
    print("Parameters:", equation_config['parameters'])
    print("True values:", parameter_values)
    print("Mean:", mean_inferred)
    print("Bias:", bias)
    print("Spread (Standard Deviation):", spread)
    print("Mean Absolute Error (MAE):", mae)
    print("Mean Squared Error (MSE):", mse)
    print("Median Absolute Deviation (MAD):", mad)
    print("Coefficient of Variation (CV):", cv)
    print("95% Confidence Interval (CI):")
    print(" Lower bound:", ci_lower)
    print(" Upper bound:", ci_upper)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hybrid modeling experiment")
    parser.add_argument("--noise", type=float, required=True, help="Noise level in the data")
    parser.add_argument("--sample_size", type=int, required=True, help="Sample size for training")
    parser.add_argument("--file_name", type=str, required=True, help="Name of the file with equations")
    parser.add_argument("--equation_name", type=str, required=True, help="Name of the equation")
    parser.add_argument("--equation_number", type=str, required=True, help="Number of the equation")
    parser.add_argument("--equation_version", type=str, required=True, help="Version of the equation")
    parser.add_argument("--config", type=str, required=True, help="Configuration file")
    parser.add_argument("--model_type", type=str, default='hybrid', help="Special types of training: full_BMS, hybrid")
    parser.add_argument("--index", type=str, default=None, help="Index to mark experiment.")
    

    args = parser.parse_args()
    main(args.noise, args.sample_size, args.file_name, args.equation_name, args.equation_number, args.equation_version, args.config, args.model_type, args.index)