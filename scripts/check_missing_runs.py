from pathlib import Path
import pandas as pd
import numpy as np
from itertools import product
base_path = Path.cwd().parent
import itertools
import json

def check_row(df, noise_level, sample_size, weight_decay, model_type):
    # Transform the column types column noise level should be float, column sample size should be int, column weight_decay should be float
    df['noise_level'] = df['noise_level'].astype(float)
    df['sample_size'] = df['sample_size'].astype(int)
    
    if model_type == 'hybrid_nn':
        df['weight_decay'] = df['weight_decay'].astype(float)
        sub_df = df[(df.noise_level == noise_level) & (df.sample_size == sample_size) & (df.weight_decay == weight_decay)]
    elif model_type in ['full_BMS', 'hybrid_BMS']:
        sub_df = df[(df.noise_level == noise_level) & (df.sample_size == sample_size) & (df.model_type == model_type)]
    else:
        sub_df = df[(df.noise_level == noise_level) & (df.sample_size == sample_size) & (df['model_type'] == model_type)]

    # Load the data
    if sub_df.empty:
        print("No data found for {} noise_level, {} sample_size, {} weight_decay, {} model_type".format(noise_level, sample_size, weight_decay, model_type))
        return "fail"
    else:
        return None

noise_levels = [0.0001, 0.001, 0.01, 0.1]
sample_sizes = [32, 128, 512, 2048]
model_types = ['hybrid_nn', 'full_nn', 'partial_physics'] #'full_BMS', 'hybrid_BMS',  'full_physics_wp'

List_of_add_problems = [
'jin_1_1',
'jin_1_2',
'jin_1_3',
'jin_1_4',
'jin_3_1',
'jin_3_2',
'jin_3_3',
'jin_3_4',
'jin_4_1',
'jin_4_2',
'jin_4_3',
'jin_4_4',
'jin_4_5',
'jin_4_6',
#'korns_12_1',
#'korns_12_2',
#'korns_12_3',
#'nguyen_13_1',
#'nguyen_13_2',
#'nguyen_13_3',
'pagie_1_1',
'pagie_1_2',
'cohrs_1_1',
'cohrs_1_2',
'cohrs_1_3',
'cohrs_1_4',
'cohrs_1_5',
'cohrs_2_1',
'cohrs_2_2',
'cohrs_2_3',
'cohrs_2_4',
'cohrs_2_5',
'cohrs_3_1',
'cohrs_3_2',
'cohrs_3_3',
'cohrs_3_4',
'cohrs_3_5',
'cohrs_4_1',
'cohrs_4_2',
'cohrs_4_3',
'cohrs_4_4']

list_of_multipl_problems = [
'jin_5_1',
'jin_5_2',
'jin_5_3',
'jin_5_4',
'vladislavleva_1_1',
'vladislavleva_1_2',
'vladislavleva_1_3',
'vladislavleva_1_4',
'vladislavleva_8_1',
'vladislavleva_8_2',
'vladislavleva_8_3',
'vladislavleva_8_4',
#'vladislavleva_8_5',
#'vladislavleva_8_6',
'cohrs_5_1',
'cohrs_5_2',
'cohrs_5_3',
'cohrs_5_4',
'cohrs_6_1',
'cohrs_6_2',
'cohrs_6_3',
'cohrs_6_4'
]
operator=['add', 'multipl']

fails = list()
root = "nu"

for scenario in ['eq', 'noneq']:
    index = f'{scenario}_{root}'
    if scenario == 'noneq':
        weight_decays = [0.0]
    else:
        weight_decays = [0.0, 0.01, 0.1, 1.0, 10]
    
    for model_type in model_types:
        if model_type == 'hybrid_nn':
            file_ext = 'NN'
        elif model_type in ['full_BMS', 'hybrid_BMS']:
            file_ext = 'BMS'
        else:
            file_ext = 'ablation'
        
        for i, list in enumerate([List_of_add_problems, list_of_multipl_problems]):
            for problem in list:
                if not (base_path / 'results' / f'{problem}_{file_ext}_results_{index}.csv').exists():
                    if file_ext == 'BMS':
                        continue
                    else:
                        if (file_ext == 'ablation') & (scenario == 'eq'):
                            continue
                        else:
                            print(f'{problem}_{file_ext} results do not exist')
                            fail = f'{problem}, {operator[i]}, {scenario}, {file_ext}, all, all, all, all, {index}'
                            fails.append(fail)
                            continue
            
                df = pd.read_csv(base_path / 'results' / f'{problem}_{file_ext}_results_{index}.csv')
                print(f'{problem}_{file_ext}_results_{index}.csv')
                # check for multiple headers:
                header = df.columns.tolist()
                if sum(df.apply(lambda row: row.tolist() == header, axis=1)) > 0:
                    df_cleaned = df[~df.apply(lambda row: row.tolist() == header, axis=1)]
                    df_cleaned.to_csv(base_path / 'results' / f'{problem}_{file_ext}_results_{index}.csv', index=False)
                    print( f'{problem}_{file_ext}_results_{index}.csv cleaned')
                    df = pd.read_csv(base_path / 'results' / f'{problem}_{file_ext}_results_{index}.csv')
                
                #if (problem == 'jin_1_4') & (scenario == 'noneq') & (file_ext == 'ablation'):
                #    breakpoint()
                if model_type == 'hybrid_nn':
                #     if (problem == 'cohrs_3_2') & (scenario == 'eq'):
#               #         breakpoint()
                    for noise_level, sample_size, weight_decay in product(noise_levels, sample_sizes, weight_decays):
                        try:
                            fail = check_row(df, noise_level, sample_size, weight_decay, model_type=model_type)
                        except:
                            breakpoint()
                            print(f'problem with {problem}_{file_ext}_results_{index}.csv')
                        if fail is not None:
                            fail = f'{problem}, {operator[i]}, {scenario}, {file_ext}, {model_type}, {weight_decay}, {noise_level}, {sample_size}, {index}'
                            fails.append(fail)
                elif model_type in ['partial_physics', 'full_nn']: #'hybrid_BMS', 'full_BMS', 
                    for noise_level, sample_size in product(noise_levels, sample_sizes):
#                        if (problem == 'cohrs_2_4') & (scenario == 'noneq') & (noise_level == 0.01) & (sample_size == 32) & (model_type == 'full_physics_wp'):
#                            breakpoint()
                        try:
                            fail = check_row(df, noise_level, sample_size, weight_decay=None, model_type=model_type)
                        except:
                            breakpoint()
                            print(f'problem with {problem}_{file_ext}_results_{index}.csv')
                        if fail is not None:
                            fail = f'{problem}, {operator[i]}, {scenario}, {file_ext}, {model_type}, {weight_decay}, {noise_level}, {sample_size}, {index}'
                            fails.append(fail)
    #fails is a list of strings, save it as a text file with each string being a row in alphabetical order in (base_path / 'results' / 'check_lists' /{index}_fails.txt)
fails = sorted(fails)
with open(base_path / 'results' / 'check_lists' / f'{root}_fails.txt', 'w') as f:
    for fail in fails:
        f.write(f'{fail}\n')