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
import datetime
import time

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

def all_scores(model, X, Y):
    score = model.v_score(X, Y)
    range = Y.max() - Y.min()
    mean = Y.mean()
    NRMSEr = score[0] / range
    NRMSEm = score[0] / mean
    return score, NRMSEr, NRMSEm

def main(noise, sample_size, file_name, equation_name, equation_number, equation_version, config, model_type, index, data_file_name, seed):
    if data_file_name is None:
        file =  f'{equation_name}_{equation_number}_correlation0.5u_noise{noise}_train{sample_size}_data.csv'
    else:
        file = data_file_name
    data_path = Path(__file__).parent.parent.parent / 'SR-Data-Fabric' / 'data' / file
    base_path =  Path(__file__).parent.parent

    if index is None:
        index = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")
    
    # Load the data
    data = pd.read_csv(data_path)

    # Open results and check if already exist
    results_path = base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_BMS_results_{index}.csv"
        
    # Load the csv from results_path if existent
    if results_path.exists():
        df = pd.read_csv(results_path)
        if df[(df['noise_level'] == noise) & (df['sample_size'] == sample_size) & (df['model_type'] == model_type)].shape[0] > 0:
            print(f"Results already exist for noise level {noise}, sample size {sample_size} and model_type {model_type}")
            return
    
    equation_configs = json.load(open(base_path / f"data/{file_name}"))
    configs = yaml.load(open(base_path / f"configurations/{config}"), Loader=yaml.FullLoader)

    MCMC_config = configs['MCMC_config']
    if seed is not None:
        MCMC_config['seed'] = seed
    
    # set a seed
    if 'seed' in MCMC_config.keys():
        seed = MCMC_config['seed']
        rd.seed(seed)
        np.random.seed(seed)
    else:
        rd.seed(42)
        np.random.seed(42)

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
    
    for p, v in equation_config['parameter_values'].items():
        if p not in equation_config['parameters']:
            equation_config['fp'] = equation_config['fp'].replace(p, str(v))
    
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

    if model_type == 'hybrid_BMS':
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
    
    start_time = time.time()
    max_runtime = 24 * 60 * 60
    
    for i in range(nstep):
        # print the current time
        if time.time() - start_time > max_runtime:
            print("Time limit reached")
            break
        
        if i % 100 == 0:
            print(f"Iteration {i}, Time running: {(time.time() - start_time)}")
        print(i)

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
                if model_type == 'hybrid_BMS':
                    parameters.append([pms.t1.__dict__['par_values']['d0'][f'_{parameter}_'] for parameter in equation_config['parameters']])
    
        # Check if this is the MDL expression so far
        if pms.t1.E < mdl:
            mdl, mdl_model = pms.t1.E, deepcopy(pms.t1)
        # Update the progress bar
        f.value += 1
    
    # Store best model
    models.append(mdl_model)
    dls.append(mdl)
    if model_type == 'hybrid_BMS':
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
    
    # Get all data
    X_train = data[data['scenario']=='train'][X_var].values
    X_test = data[data['scenario']=='test'][X_var].values
    X_test_x0OOD = data[data['scenario']=='test_x0'][X_var].values
    X_test_x1OOD = data[data['scenario']=='test_x1'][X_var].values
    X_test_x0x1OOD = data[data['scenario']=='test_x0x1'][X_var].values
    
    Y_test = data[data['scenario']=='test'][['y_obs']].values
    Y_train = data[data['scenario']=='train'][['y_obs']].values
    Y_test_x0OOD = data[data['scenario']=='test_x0'][['y_obs']].values
    Y_test_x1OOD = data[data['scenario']=='test_x1'][['y_obs']].values
    Y_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['y_obs']].values
    
    score_obs_train, NRMSEr_obs_train, NRMSEm_obs_train = all_scores(bms_models, X_train, Y_train)
    score_obs_test, NRMSEr_obs_test, NRMSEm_obs_test = all_scores(bms_models, X_test, Y_test)
    score_obs_test_x0OOD, NRMSEr_obs_test_x0OOD, NRMSEm_obs_test_x0OOD = all_scores(bms_models, X_test_x0OOD, Y_test_x0OOD)
    score_obs_test_x1OOD, NRMSEr_obs_test_x1OOD, NRMSEm_obs_test_x1OOD = all_scores(bms_models, X_test_x1OOD, Y_test_x1OOD)
    score_obs_test_x0x1OOD, NRMSEr_obs_test_x0x1OOD, NRMSEm_obs_test_x0x1OOD = all_scores(bms_models, X_test_x0x1OOD, Y_test_x0x1OOD)
    
    print(f"Train RMSE (obs): {score_obs_train[0].mean()} +/- {score_obs_train[0].std()} (min: {score_obs_train[0].min()}, max: {score_obs_train[0].max()})")
    print(f"Train R2 (obs): {score_obs_train[1].mean()} +/- {score_obs_train[1].std()} (min: {score_obs_train[1].min()}, max: {score_obs_train[1].max()})")

    Y_test = data[data['scenario']=='test'][['y']].values
    Y_train = data[data['scenario']=='train'][['y']].values
    Y_test_x0OOD = data[data['scenario']=='test_x0'][['y']].values
    Y_test_x1OOD = data[data['scenario']=='test_x1'][['y']].values
    Y_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['y']].values
    
    # Score the model on the clean data
    score_clean_train, NRMSEr_clean_train, NRMSEm_clean_train = all_scores(bms_models, X_train, Y_train)
    score_clean_test, NRMSEr_clean_test, NRMSEm_clean_test = all_scores(bms_models, X_test, Y_test)
    score_clean_test_x0OOD, NRMSEr_clean_test_x0OOD, NRMSEm_clean_test_x0OOD = all_scores(bms_models, X_test_x0OOD, Y_test_x0OOD)
    score_clean_test_x1OOD, NRMSEr_clean_test_x1OOD, NRMSEm_clean_test_x1OOD = all_scores(bms_models, X_test_x1OOD, Y_test_x1OOD)
    score_clean_test_x0x1OOD, NRMSEr_clean_test_x0x1OOD, NRMSEm_clean_test_x0x1OOD = all_scores(bms_models, X_test_x0x1OOD, Y_test_x0x1OOD)
    
    
    # Print the score
    print(f"Train RMSE (clean): {score_clean_train[0].mean()} +/- {score_clean_train[0].std()} (min: {score_clean_train[0].min()}, max: {score_clean_train[0].max()})")
    print(f"Train NRMSE (clean) range: {NRMSEr_clean_train.mean()} +/- {NRMSEr_clean_train.std()} (min: {NRMSEr_clean_train.min()}, max: {NRMSEr_clean_train.max()})")
    print(f"Train NRMSE (clean) mean: {NRMSEm_clean_train.mean()} +/- {NRMSEm_clean_train.std()} (min: {NRMSEm_clean_train.min()}, max: {NRMSEm_clean_train.max()})") 
    print(f"Train R2 (clean): {score_clean_train[1].mean()} +/- {score_clean_train[1].std()} (min: {score_clean_train[1].min()}, max: {score_clean_train[1].max()})")
    print(f"Test RMSE (ID): {score_clean_test[0].mean()} +/- {score_clean_test[0].std()} (min: {score_clean_test[0].min()}, max: {score_clean_test[0].max()})")
    print(f"Test NRMSE (ID) range: {NRMSEr_clean_test.mean()} +/- {NRMSEr_clean_test.std()} (min: {NRMSEr_clean_test.min()}, max: {NRMSEr_clean_test.max()})")
    print(f"Test NRMSE (ID) mean: {NRMSEm_clean_test.mean()} +/- {NRMSEm_clean_test.std()} (min: {NRMSEm_clean_test.min()}, max: {NRMSEm_clean_test.max()})")
    print(f"Test R2 (ID): {score_clean_test[1].mean()} +/- {score_clean_test[1].std()} (min: {score_clean_test[1].min()}, max: {score_clean_test[1].max()})")
    print(f"Test RMSE (OOD x0): {score_clean_test_x0OOD[0].mean()} +/- {score_clean_test_x0OOD[0].std()} (min: {score_clean_test_x0OOD[0].min()}, max: {score_clean_test_x0OOD[0].max()})")
    print(f"Test NRMSE (OOD x0) range: {NRMSEr_clean_test_x0OOD.mean()} +/- {NRMSEr_clean_test_x0OOD.std()} (min: {NRMSEr_clean_test_x0OOD.min()}, max: {NRMSEr_clean_test_x0OOD.max()})")
    print(f"Test NRMSE (OOD x0) mean: {NRMSEm_clean_test_x0OOD.mean()} +/- {NRMSEm_clean_test_x0OOD.std()} (min: {NRMSEm_clean_test_x0OOD.min()}, max: {NRMSEm_clean_test_x0OOD.max()})")
    print(f"Test R2 (OOD x0): {score_clean_test_x0OOD[1].mean()} +/- {score_clean_test_x0OOD[1].std()} (min: {score_clean_test_x0OOD[1].min()}, max: {score_clean_test_x0OOD[1].max()})")
    print(f"Test RMSE (OOD x1): {score_clean_test_x1OOD[0].mean()} +/- {score_clean_test_x1OOD[0].std()} (min: {score_clean_test_x1OOD[0].min()}, max: {score_clean_test_x1OOD[0].max()})")
    print(f"Test NRMSE (OOD x1) range: {NRMSEr_clean_test_x1OOD.mean()} +/- {NRMSEr_clean_test_x1OOD.std()} (min: {NRMSEr_clean_test_x1OOD.min()}, max: {NRMSEr_clean_test_x1OOD.max()})")
    print(f"Test NRMSE (OOD x1) mean: {NRMSEm_clean_test_x1OOD.mean()} +/- {NRMSEm_clean_test_x1OOD.std()} (min: {NRMSEm_clean_test_x1OOD.min()}, max: {NRMSEm_clean_test_x1OOD.max()})")
    print(f"Test R2 (OOD x1): {score_clean_test_x1OOD[1].mean()} +/- {score_clean_test_x1OOD[1].std()} (min: {score_clean_test_x1OOD[1].min()}, max: {score_clean_test_x1OOD[1].max()})")
    print(f"Test RMSE (OOD x0x1): {score_clean_test_x0x1OOD[0].mean()} +/- {score_clean_test_x0x1OOD[0].std()} (min: {score_clean_test_x0x1OOD[0].min()}, max: {score_clean_test_x0x1OOD[0].max()})")
    print(f"Test NRMSE (OOD x0x1) range: {NRMSEr_clean_test_x0x1OOD.mean()} +/- {NRMSEr_clean_test_x0x1OOD.std()} (min: {NRMSEr_clean_test_x0x1OOD.min()}, max: {NRMSEr_clean_test_x0x1OOD.max()})")
    print(f"Test NRMSE (OOD x0x1) mean: {NRMSEm_clean_test_x0x1OOD.mean()} +/- {NRMSEm_clean_test_x0x1OOD.std()} (min: {NRMSEm_clean_test_x0x1OOD.min()}, max: {NRMSEm_clean_test_x0x1OOD.max()})")
    print(f"Test R2 (OOD x0x1): {score_clean_test_x0x1OOD[1].mean()} +/- {score_clean_test_x0x1OOD[1].std()} (min: {score_clean_test_x0x1OOD[1].min()}, max: {score_clean_test_x0x1OOD[1].max()})")

    inferred_parameter = np.array(parameters)
    
    # Store all performances with the inferred parameter values per index in a dataframe
    df = pd.DataFrame(inferred_parameter, columns=equation_config['parameters'])
    # save clean scores
    df['RMSE_clean_train'], df['R2_clean_train'], df['NRMSEr_clean_train'], df['NRMSEm_clean_train'] = score_clean_train[0], score_clean_train[1], NRMSEr_clean_train, NRMSEm_clean_train
    df['RMSE_clean_test'], df['R2_clean_test'], df['NRMSEr_clean_test'], df['NRMSEm_clean_test'] = score_clean_test[0], score_clean_test[1], NRMSEr_clean_test, NRMSEm_clean_test
    df['RMSE_clean_test_x0OOD'], df['R2_clean_test_x0OOD'], df['NRMSEr_clean_test_x0OOD'], df['NRMSEm_clean_test_x0OOD'] = score_clean_test_x0OOD[0], score_clean_test_x0OOD[1], NRMSEr_clean_test_x0OOD, NRMSEm_clean_test_x0OOD
    df['RMSE_clean_test_x1OOD'], df['R2_clean_test_x1OOD'], df['NRMSEr_clean_test_x1OOD'], df['NRMSEm_clean_test_x1OOD'] = score_clean_test_x1OOD[0], score_clean_test_x1OOD[1], NRMSEr_clean_test_x1OOD, NRMSEm_clean_test_x1OOD
    df['RMSE_clean_test_x0x1OOD'], df['R2_clean_test_x0x1OOD'], df['NRMSEr_clean_test_x0x1OOD'], df['NRMSEm_clean_test_x0x1OOD'] = score_clean_test_x0x1OOD[0], score_clean_test_x0x1OOD[1], NRMSEr_clean_test_x0x1OOD, NRMSEm_clean_test_x0x1OOD

    df['RMSE_obs_train'], df['R2_obs_train'], df['NRMSEr_obs_train'], df['NRMSEm_obs_train'] = score_obs_train[0], score_obs_train[1], NRMSEr_obs_train, NRMSEm_obs_train
    df['RMSE_obs_test'], df['R2_obs_test'], df['NRMSEr_obs_test'], df['NRMSEm_obs_test'] = score_obs_test[0], score_obs_test[1], NRMSEr_obs_test, NRMSEm_obs_test
    df['RMSE_obs_test_x0OOD'], df['R2_obs_test_x0OOD'], df['NRMSEr_obs_test_x0OOD'], df['NRMSEm_obs_test_x0OOD'] = score_obs_test_x0OOD[0], score_obs_test_x0OOD[1], NRMSEr_obs_test_x0OOD, NRMSEm_obs_test_x0OOD
    df['RMSE_obs_test_x1OOD'], df['R2_obs_test_x1OOD'], df['NRMSEr_obs_test_x1OOD'], df['NRMSEm_obs_test_x1OOD'] = score_obs_test_x1OOD[0], score_obs_test_x1OOD[1], NRMSEr_obs_test_x1OOD, NRMSEm_obs_test_x1OOD
    df['RMSE_obs_test_x0x1OOD'], df['R2_obs_test_x0x1OOD'], df['NRMSEr_obs_test_x0x1OOD'], df['NRMSEm_obs_test_x0x1OOD'] = score_obs_test_x0x1OOD[0], score_obs_test_x0x1OOD[1], NRMSEr_obs_test_x0x1OOD, NRMSEm_obs_test_x0x1OOD

    df['noise_level'] = noise
    df['sample_size'] = sample_size
    df["DL"] = dls
    df["Model"] = models
    df['model_type'] = model_type
    df['i'] = np.arange(len(dls))
    
    # Store in a csv in results folder with name {equation_name}_{equation_number}_{equation_version}_results.csv
    results_path = base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_BMS_results_{index}.csv"
    df.to_csv(results_path, mode='a',  header=not results_path.exists(), index=False)
    
    # Mark a succesful run in results_path.parent / check_lists / {index}.txt
    with open(results_path.parent / 'check_lists' / f'{index}.txt', 'a') as f:
        f.write(f"{equation_name}, {equation_number}, {equation_version}, {noise}, {sample_size}, 'None', {model_type}, success\n")
    
    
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
    parser.add_argument("--model_type", type=str, default='hybrid_BMS', help="Special types of training: full_BMS, hybrid_BMS")
    parser.add_argument("--index", type=str, default=None, help="Index to mark experiment.")
    parser.add_argument("--data_file_name", type=str, default=None, help="Name of the data file")
    parser.add_argument("--seed", type=int, help="Seed for the experiment")


    args = parser.parse_args()
    main(args.noise, args.sample_size, args.file_name, args.equation_name, args.equation_number, args.equation_version, args.config, args.model_type, args.index, args.data_file_name, seed=args.seed)
    