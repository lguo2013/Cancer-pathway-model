# Cancer Pathway Model v2.2 - PRMT5 Resistance Predictor

A comprehensive ODE-based model for cancer signaling pathways with specialized focus on PRMT5 inhibitor resistance mechanisms.

## Overview

This package implements a detailed computational model of cancer signaling pathways, including:
- **MAPK cascade** (RTK → RAS → RAF → MEK → ERK)
- **PI3K/AKT pathway** (PI3K → PIP3 → AKT → mTORC1/mTORC2 → S6K)
- **Cell cycle regulation** (Cyclin D1/CDK4/6, Cyclin E/CDK2, RB/E2F)
- **p53 pathway** (p53, MDM2, ATM/ATR)
- **Apoptosis signaling** (BCL2 family, Caspases)
- **PRMT5 pathway** (PRMT5, MEP50, MTAP, MAT2A, SmB, metabolites)
- **Resistance evolution** (on-target mutations, p53 mutations, drug-tolerant persisters, transporters)

## Features

### v2.1 Core Features
- Fixed double saturation error (enzyme not its own substrate)
- Fixed missing weights and inconsistent kinetics
- Fixed biological logic errors (E2F/RB, S6K feedback)
- All hardcoded values moved to parameters
- Complete pathway modeling

### v2.2 PRMT5 Additions
- PRMT5 as a key epigenetic regulator
- MTA as a dynamic state variable for MTA-cooperative inhibition
- MTAP status modeling (deletion common in cancers)
- MAT2A for SAM synthesis pathway
- Splicing stress response through Sm proteins
- Multiple resistance populations (on-target, p53 axis, DTPs, transporters)

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Cancer Pathway Modeling (v2.1 functionality)

```python
from cancer_model_v22 import CancerPathwayModel

# Initialize model without PRMT5 features
model = CancerPathwayModel()

# Run simulation
t, solution = model.simulate(duration=72)  # 72 hours

# Plot dynamics
model.plot_pathway_dynamics(t, solution, 
                           proteins_to_plot=['ERK', 'AKT', 'p53', 'MYC'])
```

### PRMT5 Inhibitor Resistance Prediction

```python
from cancer_model_v22 import CancerPathwayModel
from predict_v22 import PRMT5ResistancePredictor

# Initialize PRMT5-enabled model
model = CancerPathwayModel(mtap_status='deleted')  # MTAP-deleted cancer

# Use the specialized predictor
predictor = PRMT5ResistancePredictor()

# Predict monotherapy outcome
results = predictor.predict_prmt5_monotherapy(
    dose=0.8, 
    duration_days=90, 
    mtap_deleted=True
)

# Analyze pocket mutation impact (primary resistance mechanism)
pocket_results = predictor.predict_pocket_mutation_impact()

# Compare inhibitor classes
comparison = predictor.compare_inhibitor_classes()

# Test MTA dynamics
mta_results = predictor.predict_mta_dynamics()

# Find optimal dosing schedule
schedule_results = predictor.predict_optimal_schedule()
```

### Combination Therapy Prediction

```python
# Predict combination therapy
combo_results = predictor.predict_combination_therapy(
    primary_drug='PRMT5i',
    combination_partner='WEE1i',  # or 'MAT2Ai', 'BCL2i', 'ABCB1i'
    doses={'PRMT5i': 0.7, 'partner': 0.5},
    duration_days=90
)
```

## Model Components

### State Variables
- **Proteins**: Each protein has active/inactive states (e.g., `ERK_active`, `ERK_inactive`)
- **Metabolites**: MTA, SAM, SAH (if PRMT5 enabled)
- **Resistance Populations**: N_WT, N_PRMT5_mut, N_TP53_mut, N_DTP, N_ABCB1_high, N_MAT2A_amp

### Key Parameters
All parameters are accessible through `model.params` dictionary:
- `weights`: Interaction weights between components
- `k_act`, `k_inact`: Activation/inactivation rates
- `K_act`, `K_inact`: Half-saturation constants
- `n_hill_act`, `n_hill_inact`: Hill coefficients
- `prmt5i_concentration`: Drug concentration (0-1)
- `mutation_rate_*`: Mutation rates for resistance
- `selection_*`: Selection coefficients under treatment

## Resistance Mechanisms

The model tracks multiple resistance mechanisms based on clinical observations:

1. **On-target PRMT5 mutations** (PRIMARY - 30-60% of cases)
   - Pocket mutations that break MTA cooperativity
   - Strong selection advantage under treatment

2. **TP53 mutations** (SECONDARY - 10-30% of cases)
   - Bypass apoptosis pathway
   - Moderate selection advantage

3. **Drug-tolerant persisters (DTPs)** (Epigenetic, reversible)
   - Transient resistance state
   - Can revert or progress to genetic resistance

4. **ABCB1 upregulation** (Drug efflux)
   - Reduces intracellular drug concentration
   - Moderate advantage

5. **MAT2A amplification** (Metabolic escape)
   - Maintains SAM levels despite PRMT5 inhibition
   - Moderate advantage

## Model Validation

The model incorporates insights from expert critique of PRMT5 inhibitor resistance:
- On-target mutations dominate (not p53 as initially assumed)
- MTA dynamics are critical for drug efficacy
- Multiple resistance mechanisms compete
- Drug-tolerant persisters bridge to genetic resistance

## Examples

See the `__main__` sections in both `cancer_model_v22.py` and `predict_v22.py` for example usage and test cases.

## Citation

If you use this model in your research, please cite appropriately.

## License

MIT License - see LICENSE file for details.

## Version Tracking and IP Documentation

This project includes comprehensive usage tracking and validation systems:

- **Usage Tracking**: Automatic logging of function calls, parameters, and results (`version_tracker.py`)
- **Validation Data**: Comprehensive test suite to document model functionality (`collect_validation_data.py`)
- **IP Documentation**: Complete ownership and version documentation (`IP_OWNERSHIP.md`, `USAGE_TRACKING.md`)

### Quick Start - Tracking Usage

```python
from version_tracker import get_tracker

tracker = get_tracker()
# All usage is automatically logged
```

### Quick Start - Collect Validation Data

```bash
python collect_validation_data.py
```

This runs all validation tests and saves results to `validation_data/` directory.

See `USAGE_TRACKING.md` for detailed documentation.

## Contributing

Contributions welcome! Please open issues or pull requests for improvements.

## Authors

Lijing Guo

## Intellectual Property

All code is original work owned by Lijing Guo. See `IP_OWNERSHIP.md` for complete IP documentation.

## Acknowledgments

Model based on expert critique of PRMT5 inhibitor resistance mechanisms and clinical observations.
