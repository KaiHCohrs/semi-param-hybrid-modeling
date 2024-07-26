# Import necessary libraries
from pathlib import Path
import pandas as pd
import numpy as np
from hybridmodeling.models.models import EnsembleJNN, EnsembleHybridJNN
from scipy.stats import norm
import json
import yaml

# arguments and default values
noise=0.1
sample_size=128
equation_name = "jin"
equation_number = "1"
equation_version = "a"
config = "base_model.yaml"
data_path = Path('../../SR-Data-Fabric/data/{equation_name}_{equation_number}_{version}_noise{noise}_train{sample_size}_data.csv')

# Load the data
data = pd.read_csv(data_path)

equation_config = json.load(open(f"../data/{equation_name}_hybrid.json"))
configs = yaml.load(open(f"../configurations/{config}"), Loader=yaml.FullLoader)
model_config = configs['model']
trainer_config  = configs['trainer']

# Initialize the hybrid model
hybrid_nn = EnsembleHybridJNN(model_config, trainer_config, equation_config)

# Get the training data
X_train = data[data['scenario']=='train'][['x0', 'x1']].values
Y_train = data[data['scenario']=='train'][['Y_obs']].values

# Get the test data
X_test = data[data['scenario']=='test'][['x0', 'x1']].values
Y_test = data[data['scenario']=='test'][['Y']].values

# Get the test data
X_test_x0OOD = data[data['scenario']=='test_x0'][['x0', 'x1']].values
Y_test_x0OOD = data[data['scenario']=='test_x0'][['Y']].values

# Get the test data
X_test_x1OOD = data[data['scenario']=='test_x1'][['x0', 'x1']].values
Y_test_x1OOD = data[data['scenario']=='test_x1'][['Y']].values

# Get the test data
X_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['x0', 'x1']].values
Y_test_x0x1OOD = data[data['scenario']=='test_x0x1'][['Y']].values

# Fit the model on the training data
hybrid_nn.fit(X_train, Y_train)

# Get l2_loss
l2_loss = hybrid_nn.l2_loss()

score_train = hybrid_nn.v_score(X_train, Y_train)
print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")


X_train = data[data['scenario']=='train'][['x0', 'x1']].values
Y_train = data[data['scenario']=='train'][['Y']].values

# Score the model on the test data
score_train = hybrid_nn.v_score(X_train, Y_train)
score_test = hybrid_nn.v_score(X_test, Y_test)
score_test_x0OOD = hybrid_nn.v_score(X_test_x0OOD, Y_test_x0OOD)
score_test_x1OOD = hybrid_nn.v_score(X_test_x1OOD, Y_test_x1OOD)
score_test_x0x1OOD = hybrid_nn.v_score(X_test_x0x1OOD, Y_test_x0x1OOD)

# Print the score
# the scores are now a list of scores for each ensemble member
# print the mean and standard deviation as well as minimum and maximum scores
print(f"Train RMSE (clean): {score_train[0].mean()} +/- {score_train[0].std()} (min: {score_train[0].min()}, max: {score_train[0].max()})")
print(f"Train R2 (clean): {score_train[1].mean()} +/- {score_train[1].std()} (min: {score_train[1].min()}, max: {score_train[1].max()})")
print(f"Test RMSE (OOD): {score_test[0].mean()} +/- {score_test[0].std()} (min: {score_test[0].min()}, max: {score_test[0].max()})")
print(f"Test R2 (OOD): {score_test[1].mean()} +/- {score_test[1].std()} (min: {score_test[1].min()}, max: {score_test[1].max()})")
print(f"Test RMSE (OOD x_0): {score_test_x0OOD[0].mean()} +/- {score_test_x0OOD[0].std()} (min: {score_test_x0OOD[0].min()}, max: {score_test_x0OOD[0].max()})")
print(f"Test R2 (OOD x_0): {score_test_x0OOD[1].mean()} +/- {score_test_x0OOD[1].std()} (min: {score_test_x0OOD[1].min()}, max: {score_test_x0OOD[1].max()})")
print(f"Test RMSE (OOD x_1): {score_test_x1OOD[0].mean()} +/- {score_test_x1OOD[0].std()} (min: {score_test_x1OOD[0].min()}, max: {score_test_x1OOD[0].max()})")
print(f"Test R2 (OOD x_1): {score_test_x1OOD[1].mean()} +/- {score_test_x1OOD[1].std()} (min: {score_test_x1OOD[1].min()}, max: {score_test_x1OOD[1].max()})")
print(f"Test RMSE (OOD x_0x_1): {score_test_x0x1OOD[0].mean()} +/- {score_test_x0x1OOD[0].std()} (min: {score_test_x0x1OOD[0].min()}, max: {score_test_x0x1OOD[0].max()})")
print(f"Test R2 (OOD x_0x_1): {score_test_x0x1OOD[1].mean()} +/- {score_test_x0x1OOD[1].std()} (min: {score_test_x0x1OOD[1].min()}, max: {score_test_x0x1OOD[1].max()})")


inferred_parameter = hybrid_nn.params_best # hybrid_nn.sigma_y / hybrid_nn.sigma_X

# store all performances with the inferred parameter values per index in a dataframe
df = pd.DataFrame(inferred_parameter, columns=equation_config['parameters'])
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

df['i'] = np.arange(model_config['ensemble_size'])


# store in a csv in results folder with name {equation_name}_{equation_number}_{equation_version}_results.csv
# if the csv already exists, append the results to the existing csv
df.to_csv(base_path / "results" / f"{equation_name}_{equation_number}_{equation_version}_results.csv", , mode='a', header=False, index=False)
df.to_csv(f"../results/{equation_name}_{equation_number}_{equation_version}_results.csv")

# get parameter values from equation config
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