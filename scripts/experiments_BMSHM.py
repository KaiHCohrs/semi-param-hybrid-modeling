import os
from argparse import ArgumentParser
import pandas as pd
import sys
import numpy as np 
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

import numpy as np
from hybrid_symbolic_regression.datasets.loaders import load_dataset
import pathlib
from hybrid_symbolic_regression.utility.experiments import create_experiment_folder

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.gridspec as gridspec
from ipywidgets import IntProgress
from IPython.display import display
from copy import deepcopy



def main(args):
    ################ Define the experiment  ################
    # Data
    dataset_config = {
        "site": "AT-Neu",
        "target": args.target,
        "random_samples": args.random_samples,
        "scenario": args.scenario,
        "T": args.T,
        "train_years": [2004],
        "test_years": [2005],
        "noise": args.noise,
        "seed": args.seed,
        "model": "BMS",
        "hybrid": args.hybrid,
        "add_water_effect": args.add_water_effect,
        "data_folder": args.data_folder,
    }
    
    rd.seed(args.seed)
    np.random.seed(args.seed)
    
    train, val, test_ext, test_int, test_visual = load_dataset(**dataset_config)
    
    model_config = {
        "hybrid": args.hybrid,
        "samples": args.samples,
        "burn_in": args.burn_in,
        "lag": args.lag,
    }

    ################ Save the experiment setup  ################    
    experiment_dict = {'model_config': model_config, 'data_config': dataset_config}

    #### Create the experiment folder ####
    print("Creating the experiment folder...")
    hybrid_str = "H" if args.hybrid else ""
    T_str = "_T" if args.T else ""
    
    model = "BMS"
    experiment_path = create_experiment_folder(f"output_{args.target}_{args.scenario}_{hybrid_str}{model}{T_str}", experiment_dict, path=args.results_folder)

    # Read the hyperparameters for the prior
    prior_path = os.path.join(current_dir, '../machine-scientist/Prior/final_prior_param_sq.named_equations.nv13.np13.2016-09-01 17:05:57.196882.dat')
    prior_par = read_prior_par(prior_path)

    X_var = ['SW_POT_sm', 'SW_POT_sm_diff']
    if args.add_water_effect:
        X_var = X_var + ['wdefCum']
    
    if not args.hybrid:
        X_var = X_var + ['TA']
    if args.T:
        X_var = X_var + ['TA']

    # Set the temperatures for the parallel tempering
    Ts = [1] + [1.04**k for k in range(1, 20)]

    # Initialize the parallel machine scientist with an extra factor _b0_*log(eff) that uses
    # a *new* parameter (_b0_) and a *new* feature (eff) which will *not* appear in the rest
    # of the expression
    if args.hybrid:
        pms = Parallel(
            Ts,
            variables=[xl for xl in X_var if xl != 'eff'], # exclude eff from the list of features
            parameters=['a%d' % i for i in range(8)],
            x=pd.concat([train[0], train[1]], axis=1), y=train[2],
            prior_par=prior_par,
            fixed_factor='(_b0_ ** (eff))',
            extra_variables=['eff'], # add eff as an extra feature, only used in the fixed factor
        )
    else:
        pms = Parallel(
            Ts,
            variables=X_var,
            parameters=['a%d' % i for i in range(9)],
            x=pd.concat([train[0], train[1]], axis=1), y=train[2],
            prior_par=prior_par,
        )
    # Number of MCMC steps
    nstep = int(args.burn_in + args.lag*args.samples)

    # Draw a progress bar to keep track of the MCMC progress
    f = IntProgress(min=0, max=nstep, description='Running:') # instantiate the bar
    display(f)

    # MCMC
    models = list()
    dls = list()
    Q10s = list()
    description_lengths, mdl, mdl_model = [], np.inf, None
    
    for i in range(nstep):
        # MCMC update
        pms.mcmc_step() # MCMC step within each T
        pms.tree_swap() # Attempt to swap two randomly selected consecutive temps
        # Add the description length to the trace
        description_lengths.append(pms.t1.E)
        
        # Add a trace of models and description lengths and Q10s
        if i >= args.burn_in: # Burn-in phase
            if i % args.lag == 0:
                print(i)
                models.append(deepcopy(pms.t1))
                dls.append(pms.t1.E)
                if args.hybrid:
                    Q10s.append(pms.t1.__dict__['par_values']['_b0_'])
    
        # Check if this is the MDL expression so far
        if pms.t1.E < mdl:
            mdl, mdl_model = pms.t1.E, deepcopy(pms.t1)
        # Update the progress bar
        f.value += 1

    # Save Q10s with respective description lengths and model string in a CSV file
    if args.hybrid:
        Q10s = np.array(Q10s)
        Q10_mdl = mdl_model.__dict__['par_values']['d0']['_b0_']
    else:
        Q10s = np.array([0]*len(dls))
        Q10_mdl = 0

    # Define posterior predictive model
    def pp_model(x, models=models):
        return np.array([model.predict(x) for model in models])

    
    # Compute performance metrics for the mdl_model    
    pred = mdl_model.predict(pd.concat([train[0], train[1]], axis=1))
    rmse_train_mdl = mean_squared_error(train[3], pred, squared=False)
    R2_train_mdl = r2_score(train[3], pred)
    bias_train_mdl = np.mean(train[3] - pred)

    pred = mdl_model.predict(pd.concat([test_ext[0], test_ext[1]], axis=1))
    rmse_test_ext_mdl = mean_squared_error(test_ext[3], pred)
    R2_test_ext_mdl = r2_score(test_ext[3], pred)
    bias_test_ext_mdl = np.mean(test_ext[3] - pred)

    pred = mdl_model.predict(pd.concat([test_int[0], test_int[1]], axis=1))
    rmse_test_int_mdl = mean_squared_error(test_int[3], pred, squared=False)
    R2_test_int_mdl = r2_score(test_int[3], pred)
    bias_test_int_mdl = np.mean(test_int[3] - pred)
    
    
    # Compute performance metrics for the posterior predictive mean  
    pred = np.nanmean(pp_model(pd.concat([train[0], train[1]], axis=1)), axis=0)
    rmse_train_pp = mean_squared_error(train[3], pred, squared=False)
    R2_train_pp = r2_score(train[3], pred)
    bias_train_pp = np.mean(train[3] - pred)

    pred = np.nanmean(pp_model(pd.concat([test_ext[0], test_ext[1]], axis=1)), axis=0)
    rmse_test_ext_pp = mean_squared_error(test_ext[3], pred)
    R2_test_ext_pp = r2_score(test_ext[3], pred)
    bias_test_ext_pp = np.mean(test_ext[3] - pred)

    pred = np.nanmean(pp_model(pd.concat([test_int[0], test_int[1]], axis=1)), axis=0)
    rmse_test_int_pp = mean_squared_error(test_int[3], pred, squared=False)
    R2_test_int_pp = r2_score(test_int[3], pred)
    bias_test_int_pp = np.mean(test_int[3] - pred)
    
    
    pred_mdl = mdl_model.predict(pd.concat([test_visual[0], test_visual[1]], axis=1))
    pred_pp = np.nanmean(pp_model(pd.concat([test_visual[0], test_visual[1]], axis=1)), axis=0)
    pred_pp_std = np.nanstd(pp_model(pd.concat([test_visual[0], test_visual[1]], axis=1)), axis=0)
    
    # save pred_mdl, pred_pp, prep_pp_std, test_visual[2], test_visual[3] to a csv file
    results = dict()
    results["pred_mdl"] = pred_mdl
    results["pred_pp"] = pred_pp
    results["pred_pp_std"] = pred_pp_std
    results["Observations"] = test_visual[2]
    results["Ground truth"] = test_visual[3]
    pd.DataFrame(results).to_csv(experiment_path.joinpath("visuals_test.csv"))
    
    fig = plt.figure(figsize=(12, 4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1])

    # Plot with curves
    ax0 = plt.subplot(gs[0])

    ax0.plot(test_visual[2], label='Observation', color='#91bfdb', alpha=0.4)
    ax0.plot(test_visual[3], label='Ground Truth', color='tab:green')
    ax0.plot(pred_mdl, label='MDL Prediction', color='tab:red')
    ax0.plot(pred_pp, label='Posterior Predictive Mean', color='#fc8d59')
    ax0.fill_between(range(len(pred_pp)), pred_pp - 1.96*pred_pp_std, pred_pp + 1.96*pred_pp_std, alpha=0.3, label='Uncertainty', color='#fc8d59')

    ax0.set_xlabel('Sample Index')
    ax0.set_ylabel('Your Y-axis Label')  # Replace with your actual label
    ax0.set_title(mdl_model)
    ax0.legend()

    # Density plot for Q10
    ax1 = plt.subplot(gs[1])
    ax1.hist(Q10s, bins=30, density=True, alpha=0.5, color='#fc8d59', edgecolor='black')
    ax1.axvline(x=np.mean(Q10s), color='#fc8d59', linestyle='--', label='Mean of Q10s')
    ax1.axvline(x=Q10_mdl, color='tab:red', linestyle='--', label='Q10 of mdl')
    ax1.axvline(x=1.5, color='tab:green', linestyle='--', label='True Q10')
    ax1.set_xlabel('Q10 Values')
    ax1.set_ylabel('Density')

    # Adjust layout
    plt.tight_layout()
    
    # Save the plot to the same folder
    plot_path = experiment_path.joinpath("performance_plot.png")
    plt.savefig(plot_path)

    models = [str(model) for model in models]
    models.append(str(mdl_model))
    
    dls.append(mdl)        
    if args.hybrid:
        Q10s = np.append(Q10s, Q10_mdl)
    else:
        Q10s = np.append(Q10s, 0)

    results = dict()
    results["Q10"] = Q10s
    results["DL"] = dls
    results["Model"] = models
    pd.DataFrame(results).to_csv(experiment_path.joinpath("Q10s.csv"))
    
    
    metrics_data = {
        'Set': ['Train_mdl', 'Test_Ext_mdl', 'Test_Int_mdl', 'Train_pp', 'Test_Ext_pp', 'Test_Int_pp'],
        'RMSE': [rmse_train_mdl, rmse_test_ext_mdl, rmse_test_int_mdl, rmse_train_pp, rmse_test_ext_pp, rmse_test_int_pp],
        'R2': [R2_train_mdl, R2_test_ext_mdl, R2_test_int_mdl, R2_train_pp, R2_test_ext_pp, R2_test_int_pp],
        'Bias': [bias_train_mdl, bias_test_ext_mdl, bias_test_int_mdl, bias_train_pp, bias_test_ext_pp, bias_test_int_pp]
    }

    metrics_df = pd.DataFrame(metrics_data)

    # Save the metrics DataFrame to a CSV file
    metrics_path = experiment_path.joinpath("metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--data_folder", type=str, default=None, help="Path to the data folder"
    )
    parser.add_argument(
        "--target", dest="target", default="syn", help="syn or measured data"
    )
    parser.add_argument(
        "--random_samples", type=int, default=1000, help="Number of samples to train with in case of synthetic data only."
    )
    parser.add_argument("--scenario", default="random", help="The two scenarios are random and night only.")
    parser.add_argument("--noise", type=float, default=0.3, help="Noise level")
    parser.add_argument("--use_T", dest="T", action="store_true", default=False, help="Include T parameter")
    parser.add_argument("--seed", dest="seed", type=int, default=33, help="Random seed")
    parser.add_argument("--hybrid", action="store_true", default=True, help="Use hybrid mode")
    parser.add_argument("--no_hybrid", dest="hybrid", action="store_false", help="Exclude hybrid mode")
    parser.add_argument("--results_folder", type=str, default=None, help="Folder to save results")
    parser.add_argument("--samples", type=int, default=100, help="Number of MCMC equation samples.")
    parser.add_argument("--burn_in", type=int, default=2000, help="Time to wait before collecting samples.")
    parser.add_argument("--lag", type=int, default=100, help="Steps between to collected samples to reduce autocorrelation.")    
    parser.add_argument("--add_water_effect", dest="add_water_effect", action="store_true", default=False, help="Include water effect")
    
    args = parser.parse_args()

    if args.data_folder is None:
        args.data_folder = pathlib.Path(__file__).parent.parent.joinpath('data')
    if args.results_folder is None:
        args.results_folder = pathlib.Path(__file__).parent.parent.joinpath('results')

    print(args.data_folder)
    print(args.results_folder)
    main(args)