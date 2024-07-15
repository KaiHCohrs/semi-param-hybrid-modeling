# Hybird-modeling-challenge

Package for running hybrid modeling algorithms based on neural networks or the Bayesian machine scientist.
Hybrid modeling formulations for the respective generated data from SR-data-fabric can be found in the data folder. There are additive equations and multiplicative equation (there are a few examples that do not fit into this qualification). A hybrid modeling problem is specified in the json format as:


    {
        "name": "jin_1_1",
        "equation_gt": "a0 * x0 ** 4 + a1 * x0 ** 3 + a2 * x1 ** 2 + a3 * x1",
        "input_variables": ["x0", "x1"],
        "fa_input": [0,1],
        "fp": "a0 * x0 ** 4 + a1 * x0 ** 3",
        "parameters": ["a0"],
        "type": "fp + fa",
        "parameter_values": {
            "a0": 2.5,
            "a1": -1.3,
            "a2": 0.5,
            "a3": -1.7,
            "b0": 0
        },
        "parameter_denorm": {
            "a0": "a0 * sigma_y/sigma_x0 ** 4",
            "a1": "a1 * sigma_y/sigma_x0 ** 3",
            "a2": "a2 * sigma_y/sigma_x1 ** 2",
            "a3": "a3 * sigma_y/sigma_x1"
        }
    }


It specifies the ground truth equation again as well as the "parameter_values" for being able to run the full physics equation and infer only the parameter values. The "input_variables" define all variables that are inputs in the equation. "fa_input" defines the index of the x{i} variables that are used by the non-parametric part (i.e., the neural network or what is being inferred by the BMS). "fp" is the known physics part that is a subpart of the ground truth equation. In "parameters", there are all parameters that we want to infer. In this example, we want to infer "a0", meaning within "fp" the value of "a1" will be assumed to be known. "b0" is simply the bias that substitutes "fa" when we want to fit the partial physics problem. In other words, the problem would then be: "fp+b0". The "type" defines how parametric and non-parametric part are combined. Parameter_denorm is not used yet, but is meant as denormalization of the parameters in case the input and output variables are being normalized.
