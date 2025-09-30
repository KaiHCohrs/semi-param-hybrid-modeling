# Semi-Parametric Hybrid Modeling (SPHM) in JAX

**TL;DR:** This repository provides a flexible framework for semi-parametric hybrid modeling that combines physical knowledge (parametric component) with learned components (non-parametric). It supports neural network-based approaches (currently) and Bayesian Machine Scientist integration (coming soon). The framework is designed for reproducibility, easy experimentation, and scientific discovery.

---

## Quick Links
- **Main pipeline:** `scripts/run_pipeline.py`
- **Model implementations:** `src/sphm/hnn/hybridnn.py` (Hybrid Neural Network)
- **Base classes:** `src/sphm/sphm/hybridmodel.py`
- **Configs:** `configs/neural_network_base.yaml`, `configs/hbms_base.yaml`
- **Equation definitions:** `data/hybrid_equations/*.json`
- **Test data:** `data/test_data.csv` (included in repo)
- **Results:** `results/`

---

## Purpose

This repository implements semi-parametric hybrid modeling where:
- **Physical knowledge (fp)** is encoded as parametric equations with unknown parameters
- **Learned components (fa)** capture residual patterns using neural networks or symbolic regression
- **Hybrid equations** combine both components (e.g., `y = fp(x, θ) + fa(x)`, `y = fp(x, θ) * fa(x)`)

The framework enables:
- **Parameter inference**: Learn unknown physical parameters from data
- **Model discovery**: Combine known physics with data-driven learning
- **Uncertainty quantification**: Ensemble-based approach for predictions and parameters
- **Flexible architectures**: Easy to swap models, equations, and training strategies

---

## Quickstart (Demo Included)

### 1. Clone the Repository
\`\`\`bash
git clone https://github.com/YOURUSER/semi-param-hybrid-modeling.git
cd semi-param-hybrid-modeling
\`\`\`

### 2. Create the Environment
**Recommended: Conda**
\`\`\`bash
conda env create -f environment.yml
conda activate semi-param-hybrid-modeling
\`\`\`

**Alternative: pip**
\`\`\`bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate

pip install -r requirements.txt
pip install -e .
\`\`\`

### 3. Run a Quick Test (Debug Mode)
The repository includes test data (\`data/test_data.csv\`) for immediate experimentation:

\`\`\`bash
python scripts/run_pipeline.py \\
    --equation_file hybrid_equations/example_eq.json \\
    --equation_name test_example \\
    --data_file test_data.csv \\
    --hybrid_model_config neural_network_base.yaml \\
    --seed 42 \\
    --run_id quick_test \\
    --debug
\`\`\`

The \`--debug\` flag runs with minimal settings (10 iterations, 2 ensemble members) for quick testing.

### 4. Run Full Training
Remove the \`--debug\` flag for full training:

\`\`\`bash
python scripts/run_pipeline.py \\
    --equation_file hybrid_equations/example_eq.json \\
    --equation_name test_example \\
    --data_file test_data.csv \\
    --hybrid_model_config neural_network_base.yaml \\
    --seed 42 \\
    --run_id full_run \\
    --save_model \\
    --save_predictions
\`\`\`

### 5. Inspect Results
All outputs are saved in the run directory: \`results/run_<run_id>/\`
- **Logs:** \`run.log\` - Full training log
- **Configs:** \`equation_config.json\`, \`hybrid_model_config.yaml\` - Saved for reproducibility
- **Metrics:** \`metrics/evaluation_metrics.csv\` - Performance metrics (RMSE, R², etc.)
- **Parameters:** \`metrics/parameter_summary.csv\` - Inferred parameter statistics with bias, CI
- **Predictions:** \`predictions/*_predictions.csv\` - Predictions with uncertainty
- **Model:** \`models/model_params.npz\` - Trained model parameters

---

## Hybrid Equation Configuration

Hybrid modeling problems are specified in JSON format. Here's an example from `data/hybrid_equations/hybrid_eq_add.json`:

\`\`\`json
{
    "name": "test_example",
    "equation_gt": "a0 * x0 ** 4 + a1 * x0 ** 3 + a2 * cos( a3 * x1 + a4)",
    "input_variables": ["x0", "x1"],
    "fp": "a0 * x0 ** 4 + a1 * x0 ** 3",
    "fa_input": [1],
    "type": "fp + fa",
    "partial_physics": "fp + 10 * b0",
    "parameters": ["a0"],
    "parameter_values": {
        "a0": 2.5,
        "a1": -1.3,
        "a2": 5,
        "a3": 1,
        "a4": 0,
        "b0": 0
    },
    "prior_distribution": {"a0": "normal"},
    "prior_parameters": {
        "a0": {"mean": 2, "std": 5}
    },
}
\`\`\`

### Field Descriptions

| Field | Description | Example |
|-------|-------------|---------|
| \`name\` | Unique identifier for the equation | \`"test_example"\` |
| \`equation_gt\` | Ground truth equation (for evaluation) | \`"a0 * x0**4 + a1 * x0**3 + ..."\` |
| \`input_variables\` | List of input variable names | \`["x0", "x1"]\` |
| \`fa_input\` | Indices of variables used by learned component | \`[0, 1]\` (uses both x0, x1) |
| \`fp\` | Physical component expression | \`"a0 * x0**4 + a1 * x0**3"\` |
| \`parameters\` | Parameters to infer (unknown) | \`["a0"]\` |
| \`type\` | How fp and fa combine | \`"fp + fa"\`, \`"fp * fa"\`, etc. |
| \`parameter_values\` | All parameter values (for evaluation) | \`{"a0": 2.5, "a1": -1.3, ...}\` |

### Key Concepts

- **Parameters to infer** (\`parameters\`): Unknown parameters the model will learn (e.g., \`a0\`)
- **Known parameters**: Parameters in \`parameter_values\` but NOT in \`parameters\` list (e.g., \`a1 = -1.3\` is substituted)
- **Physical component (fp)**: Known physics with some unknown parameters
- **Learned component (fa)**: Neural network or symbolic regression model
- **Hybrid equation**: Combination of fp and fa

**Example Walkthrough (test_example):**
1. Full ground truth: \`a0 * x0**4 + a1 * x0**3 + a2 * cos(a3 * x1 + a4)\`
2. Known part (fp): \`a0 * x0**4 + a1 * x0**3\` with \`a0\` unknown, \`a1 = -1.3\` known
3. Unknown part (fa): Neural network learning \`a2 * cos(a3 * x1 + a4)\`
4. Hybrid model: \`y = fp(x0; a0) + fa(x0, x1)\`

### Supported Equation Types

- \`"fp + fa"\` or \`"fa + fp"\` - Additive combination
- \`"fp * fa"\` or \`"fa * fp"\` - Multiplicative combination
- \`"fp / fa"\` or \`"fa / fp"\` - Division
- \`"a0 / (fp + fa)"\` - Rational form (spaces are ignored in type checking)


### Optional: Prior Distributions for Parameters

Specify prior distributions for parameter initialization:

**Global prior (all parameters):**
\`\`\`json
{
    "parameters": ["a0", "a1"],
    "prior_distribution": "normal",
    "prior_parameters": {"mean": 0, "std": 1}
}
\`\`\`

**Parameter-specific priors:**
\`\`\`json
{
    "parameters": ["a0", "a1"],
    "prior_distribution": {"a0": "normal", "a1": "uniform"},
    "prior_parameters": {
        "a0": {"mean": 0, "std": 1},
        "a1": {"low": -5, "high": 5}
    }
}
\`\`\`

**Supported distributions:** \`normal\`, \`uniform\`, \`lognormal\`, \`truncated_normal\`, \`gamma\`, \`beta\`

---

## Neural Network Configuration

Example: \`configs/neural_network_base.yaml\`

\`\`\`yaml
module_name: sphm.hnn.hybridnn      # Python module containing the model class
hybrid_model: HybridNN              # Model class name
hybrid_model_config:
  model_config:
    layers: [None, 64, 64, 1]       # [input_dim, hidden1, hidden2, output]
    final_nonlin: false             # softplus activation (auto for division eqs)
    dropout_p: 0                    # Dropout probability
    ensemble_size: 100              # Number of ensemble members
    seed: 42

  trainer_config:
    init_lr_net: 0.1                # Learning rate for network weights
    init_lr_params: 0.01            # Learning rate for physical parameters
    maximize: false                 # Minimize loss
    decay_steps: 7                  # Max LR decay steps before stopping
    patience: 5                     # Iterations to wait before LR decay
    decay_factor: 0.3               # LR multiplier on decay
    tolerance: 1e-10                # Minimum improvement threshold
    batch_size: 256                 # Batch size
    split: 0.8                      # Train/validation split
    iterations: 20000               # Maximum iterations
    optimizer: 'adam'               # 'adam', 'LBFGS', or 'sgd'
\`\`\`

### Key Configuration Options

**Model Architecture:**
- \`layers: [None, 64, 64, 1]\`: First value (\`None\`) auto-fills based on \`fa_input\` size
- \`final_nonlin: true\`: Apply softplus to ensure positive outputs (auto-enabled for division equations)

**Training Strategy:**
- \`ensemble_size\`: Number of models trained on bootstrapped data for uncertainty
- \`split\`: Fraction of data for training (rest for validation/early stopping)
- \`patience\`: How many evaluations without improvement before decaying learning rate

**Optimizers:**
- \`adam\`: Adaptive moment estimation with line search (default, robust)
- \`LBFGS\`: Limited-memory BFGS (efficient for small problems)
- \`sgd\`: Stochastic gradient descent with momentum

---

## Data Format

CSV data with required columns:

\`\`\`csv
x0,x1,y,scenario,y_obs
-0.054,1.492,0.392,train,0.395
-1.249,-2.123,6.015,train,6.025
0.301,-1.756,-0.939,test,-0.935
...
\`\`\`

- **Input variables** (\`x0\`, \`x1\`, ...): Match \`input_variables\` in equation config
- **\`scenario\`**: Data split - \`train\`, \`test\`, \`test_x0\`, \`test_x1\`, \`test_x0x1\` (for OOD evaluation)
- **\`y_obs\`**: Observed target values

---

## Command-Line Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| \`--equation_file\` | **Yes** | - | JSON file with equations |
| \`--equation_name\` | **Yes** | - | Equation identifier |
| \`--data_file\` | **Yes** | - | CSV data file |
| \`--hybrid_model_config\` | No | \`neural_network_base.yaml\` | Model config YAML |
| \`--seed\` | No | 42 | Random seed |
| \`--run_id\` | No | timestamp | Run identifier |
| \`--save_model\` | No | false | Save trained model |
| \`--save_predictions\` | No | false | Save predictions |
| \`--debug\` | No | false | Debug mode (fast) |

---

## Running the Pipeline

### Full Training Run
\`\`\`bash
python scripts/run_pipeline.py \\
    --equation_file hybrid_equations/hybrid_eq_add.json \\
    --equation_name jin_1_1 \\
    --data_file test_data.csv \\
    --hybrid_model_config neural_network_base.yaml \\
    --seed 42 \\
    --save_model \\
    --save_predictions
\`\`\`

### Debug Mode (Quick Testing)
\`\`\`bash
python scripts/run_pipeline.py \\
    --equation_file hybrid_equations/hybrid_eq_add.json \\
    --equation_name jin_1_1 \\
    --data_file test_data.csv \\
    --debug
\`\`\`

Debug mode sets:
- \`iterations: 10\` (vs 20,000)
- \`ensemble_size: 2\` (vs 100)
- \`batch_size: 16\` (vs 256)

Completes in seconds instead of minutes!

---

## Model Types

### 1. Hybrid Neural Network (HybridNN) — ✅ Available

**Implementation:** \`src/sphm/hnn/hybridnn.py\`
**Config:** \`configs/neural_network_base.yaml\`

**Architecture:**
- Physical component: JAX-based automatic differentiation
- Learned component: Multi-layer perceptron with batch normalization
- Joint optimization: Simultaneous learning of network weights and physical parameters

**Features:**
- ✅ Ensemble training with bootstrap sampling
- ✅ Uncertainty quantification (predictions + parameters)
- ✅ Adaptive learning rate with early stopping
- ✅ Multiple optimizers (Adam, L-BFGS, SGD)
- ✅ Regularization (L1/L2 on weights and outputs)
- ✅ Flexible prior distributions

**Performance:** Trains 100-member ensemble in minutes on CPU

---

### 2. Hybrid Bayesian Machine Scientist (HBMS) — ❎ Coming Soon

**Status:** Integration in progress
**Config:** \`configs/hbms_base.yaml\` (template available)

**Planned Features:**
- ❎ Symbolic regression for learned component
- ❎ Bayesian parameter inference via MCMC
- ❎ Full posterior over equations and parameters
- ❎ Model selection and complexity control

**Use Case:** Discover interpretable equations while inferring physical parameters

---

## Results and Outputs

All results saved in \`results/run_<run_id>/\`:

### Metrics (\`metrics/\`)
- **\`evaluation_metrics.csv\`**: Performance across scenarios
  - Train/test/OOD RMSE and R²
  - Ensemble statistics (mean, std, min, max)
  - Normalized RMSE (by range and mean)

- **\`parameter_summary.csv\`**: Parameter inference
  - Ensemble mean and std
  - True values, bias, MAE, MSE
  - 95% confidence intervals

- **\`parameter_samples.csv\`**: Full ensemble samples

### Predictions (\`predictions/\`)
- Predictions with uncertainty for each scenario
- Full posterior samples (\`.npy\` format)

### Configuration & Logs
- \`equation_config.json\` - Equation used
- \`hybrid_model_config.yaml\` - Model config
- \`args.yaml\` - Command-line arguments
- \`run.log\` - Training log with detailed progress

---

## Citation

If you use this framework in your research, please cite:

\`\`\`
[Citation will be added upon publication]
\`\`\`

This work builds on research in hybrid modeling and semi-parametric methods for scientific machine learning.

---

## License & Contact

**License:** MIT (see LICENSE file)

**Contact:** Kai-Hendrik Cohrs — kai.cohrs@uv.es

**GitHub:** KaiHCohrs

**Issues:** Report bugs or request features via GitHub Issues

---
