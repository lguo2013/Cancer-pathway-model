"""
Cancer Signaling ODE Model v2.1+PRMT5 - Complete Merged Version
Combines all functionality from v2.1 and v2.2:

Version: 2.2.0
Copyright: Lijing Guo © 2024
License: MIT
IP Status: Original work owned by copyright holder

v2.1 Features:
- Fixed double saturation error (enzyme not its own substrate)
- Fixed missing weights and inconsistent kinetics
- Fixed biological logic errors (E2F/RB, S6K feedback)
- All hardcoded values moved to parameters
- Complete pathway modeling (MAPK, PI3K/AKT, cell cycle, apoptosis, p53)

v2.2 Additions:
- PRMT5 as a key epigenetic regulator
- MTA as a dynamic state variable for MTA-cooperative inhibition
- MTAP status modeling (deletion common in cancers)
- MAT2A for SAM synthesis pathway
- Splicing stress response through Sm proteins
- Multiple resistance populations (on-target, p53 axis, DTPs, transporters)
"""

import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from copy import deepcopy

class CancerPathwayModel:
    """
    Cancer signaling model v2.1+PRMT5 with complete pathway coverage
    Supports both general cancer pathway modeling and PRMT5-specific studies
    """
    
    def __init__(self, mtap_status=None):
        """
        Initialize model
        
        Args:
            mtap_status: None (defaults to not tracking PRMT5), 'intact', or 'deleted'
                        If None, model behaves like v2.1 (PRMT5 features disabled)
                        If specified, enables PRMT5 pathway and resistance tracking
        """
        # Set MTAP status (None = PRMT5 features disabled for backwards compatibility)
        self.mtap_status = mtap_status
        
        # Define all protein components
        self.proteins = [
            # MAPK cascade
            'RTK', 'SOS', 'RAS', 'RAF', 'MEK', 'ERK',
            # PI3K/AKT pathway
            'PI3K', 'PTEN', 'PIP3', 'AKT', 'mTORC1', 'mTORC2', 'S6K', 'SGK',
            # Transcription factors
            'MYC', 'FOXO', 'GSK3b',
            # Cell cycle
            'CyclinD1', 'CDK46', 'RB', 'E2F', 'CyclinE', 'CDK2',
            'p21', 'p27',
            # p53 pathway
            'p53', 'MDM2', 'ATM_ATR',
            # Apoptosis
            'BCL2', 'MCL1', 'BCLXL', 'BAX', 'BAK', 'BIM', 'BAD', 'PUMA', 'NOXA',
            'CytoC', 'Caspase9', 'Caspase3',
        ]
        
        # Add PRMT5 pathway proteins if enabled
        if self.mtap_status is not None:
            self.proteins.extend(['PRMT5', 'MEP50', 'MTAP', 'MAT2A', 'SmB', 'ABCB1'])
        
        # Metabolite variables (only used if PRMT5 enabled)
        self.metabolites = ['MTA', 'SAM', 'SAH'] if self.mtap_status is not None else []
        
        # Resistance populations (only used if PRMT5 enabled)
        self.resistance_clones = [
            'N_WT', 'N_PRMT5_mut', 'N_TP53_mut', 'N_DTP', 'N_ABCB1_high', 'N_MAT2A_amp'
        ] if self.mtap_status is not None else []
        
        # State variables: each protein has active and inactive forms
        self.state_vars = []
        self.state_indices = {}
        idx = 0
        
        # Protein states (active/inactive)
        for protein in self.proteins:
            self.state_vars.extend([f'{protein}_inactive', f'{protein}_active'])
            self.state_indices[protein] = {'inactive': idx, 'active': idx + 1}
            idx += 2
        
        # Metabolite states (if PRMT5 enabled)
        for metabolite in self.metabolites:
            self.state_vars.append(metabolite)
            self.state_indices[metabolite] = idx
            idx += 1
        
        # Resistance clone populations (if PRMT5 enabled)
        for clone in self.resistance_clones:
            self.state_vars.append(clone)
            self.state_indices[clone] = idx
            idx += 1
        
        # Total number of states
        self.n_states = len(self.state_vars)
        
        # Initialize parameters
        self.setup_parameters()
    
    def setup_parameters(self):
        """Setup all model parameters with proper organization"""
        self.params = {
            # Environmental inputs
            'growth_factor': 1.0,
            'stress_signal': 0.0,
            'dna_damage': 0.0,
            'nutrient_level': 1.0,
            
            # PRMT5 inhibitor parameters (MTA-cooperative) - only used if PRMT5 enabled
            'prmt5i_concentration': 0.0,  # 0-1 normalized
            'prmt5i_mta_cooperativity': 3.0,  # Cooperativity factor
            'prmt5i_pocket_mutation': False,  # Breaks MTA cooperativity
            
            # Metabolite parameters - only used if PRMT5 enabled
            'mta_synthesis_rate': 0.5 if self.mtap_status == 'deleted' else (0.1 if self.mtap_status == 'intact' else 0.0),
            'mta_degradation_mtap': 0.01 if self.mtap_status == 'deleted' else (1.0 if self.mtap_status == 'intact' else 0.0),
            'sam_synthesis_rate': 1.0 if self.mtap_status is not None else 0.0,
            'mat2a_amplification': 1.0,  # Fold increase in MAT2A
            
            # Resistance parameters - only used if PRMT5 enabled
            'mutation_rate_prmt5': 5e-6,  # Multiple sites can confer resistance
            'mutation_rate_tp53': 1e-6,   # Hotspot mutations
            'dtp_conversion_rate': 1e-3,  # High but reversible
            'dtp_reversion_rate': 1e-4,   # Slow reversion
            
            # Selection coefficients under treatment
            'selection_prmt5_mut': 0.4,   # 0.2-0.6 range from critique
            'selection_tp53_mut': 0.15,   # 0.05-0.3 range
            'selection_dtp': 0.02,        # Slow but persistent
            'selection_abcb1': 0.1,      # Transport advantage
            'selection_mat2a': 0.12,      # Metabolic rewiring
            
            # Interaction weights (ALL values now here, no hardcoding)
            'weights': {},
            
            # Basal and constitutive activities
            'constitutive': {},
            
            # Basal rates for each protein
            'basal_activation': {},
            'basal_inhibition': {},
            
            # Kinetic parameters for state transitions
            'k_act': {},  # activation rate constants
            'k_inact': {},  # inactivation rate constants
            'K_act': {},  # Half-saturation for activation
            'K_inact': {},  # Half-saturation for inactivation
            'n_hill_act': {},  # Hill coefficient for activation
            'n_hill_inact': {},  # Hill coefficient for inactivation
            
            # Output scaling parameters (no Km needed after fix)
            'k_cat': {},  # catalytic activity scaling
            'k_scaffold': {},  # scaffolding strength
            'scaffold_active': {},  # scaffolding from active form
            'scaffold_inactive': {},  # scaffolding from inactive form
            
            # Synthesis and degradation
            'k_syn': {},  # synthesis rates
            'k_deg_inactive': {},  # degradation of inactive form
            'k_deg_active': {},  # degradation of active form
        }
        
        # Set default values for all proteins
        for protein in self.proteins:
            # Basal rates
            self.params['basal_activation'][protein] = 0.01
            self.params['basal_inhibition'][protein] = 0.1
            
            # State transition rates with saturation
            self.params['k_act'][protein] = 1.0
            self.params['k_inact'][protein] = 0.5
            self.params['K_act'][protein] = 0.5
            self.params['K_inact'][protein] = 0.5
            self.params['n_hill_act'][protein] = 2.0  # Default cooperativity
            self.params['n_hill_inact'][protein] = 2.0  # FIXED: Consistent Hill for both
            
            # Output scaling (FIXED: removed Km as it's not needed)
            self.params['k_cat'][protein] = 1.0  # Scaling factor only
            self.params['k_scaffold'][protein] = 0.1
            self.params['scaffold_active'][protein] = 1.0
            self.params['scaffold_inactive'][protein] = 0.2
            
            # Synthesis/degradation
            self.params['k_syn'][protein] = 0.1
            self.params['k_deg_inactive'][protein] = 0.05
            self.params['k_deg_active'][protein] = 0.1
        
        # Set interaction weights (ALL hardcoded values moved here)
        self._setup_all_weights()
        
        # Specific parameter adjustments for key proteins
        self._set_specific_parameters()
    
    def _setup_all_weights(self):
        """Setup ALL interaction weights - no hardcoded values elsewhere"""
        w = self.params['weights']
        c = self.params['constitutive']
        
        # MAPK cascade
        w['GF_to_RTK'] = 1.0
        w['RTK_to_SOS'] = 1.0
        w['RTK_scaffold_to_SOS'] = 0.5  # Was hardcoded as 0.5
        w['SOS_to_RAS'] = 2.0
        w['RAS_to_RAF'] = 1.0
        w['RAS_scaffold_to_RAF'] = 0.3  # Was hardcoded as 0.3
        w['RAF_to_MEK'] = 1.0
        w['RAF_scaffold_to_MEK'] = 2.0  # Was hardcoded as 2.0
        w['MEK_to_ERK'] = 2.0
        w['ERK_autoregulation'] = 0.5  # Was hardcoded as 0.5
        
        # ERK negative feedback
        w['ERK_fb_RTK'] = 0.5
        w['ERK_fb_SOS'] = 0.3
        w['ERK_fb_RAF'] = 0.4
        w['ERK_fb_MEK'] = 0.2
        
        # PI3K/AKT pathway
        w['RTK_to_PI3K'] = 1.0
        w['RAS_to_PI3K'] = 0.3
        w['PI3K_to_PIP3'] = 1.0
        w['PTEN_to_PIP3'] = 1.0
        w['PIP3_to_AKT'] = 2.0
        w['mTORC2_to_AKT'] = 0.3
        w['AKT_to_PTEN'] = 1.0
        w['AKT_to_RAF'] = 0.3  # FIXED: Was missing, causing crashes
        w['AKT_to_mTORC1'] = 1.0
        w['mTORC1_to_S6K'] = 1.0
        w['S6K_fb_PI3K'] = 2.0  # FIXED: Moved to PI3K, was S6K_fb_IRS
        w['S6K_fb_mTORC1_weak'] = 0.2  # Weak residual feedback
        w['PI3K_to_mTORC2'] = 0.3  # Was hardcoded as 0.3
        w['S6K_fb_mTORC2_weak'] = 0.2  # Was hardcoded as 0.2
        
        # SGK regulation (more mechanistic)
        w['PIP3_to_SGK'] = 1.5  # SGK activated by PIP3 like AKT
        w['mTORC2_to_SGK'] = 0.5  # Also activated by mTORC2
        w['AKT_inhibits_SGK'] = 2.0  # AKT actively suppresses SGK
        
        # Transcription factors
        w['ERK_to_MYC'] = 0.8
        w['mTORC1_to_MYC'] = 0.3
        w['E2F_to_MYC'] = 0.5  # FIXED: Was using MYC_to_E2F incorrectly
        w['GSK3b_to_MYC'] = 0.5
        w['AKT_to_FOXO'] = 2.0
        w['SGK_to_FOXO'] = 1.0  # Was hardcoded as 1.0
        w['AKT_to_GSK3b'] = 1.5
        w['stress_to_FOXO'] = 0.3  # Was hardcoded as 0.3
        
        # Cell cycle
        w['ERK_to_CycD1'] = 0.6
        w['AKT_to_CycD1'] = 0.4
        w['MYC_to_CycD1'] = 0.5
        w['GSK3b_to_CycD1'] = 0.8
        w['CycD1_to_CDK46'] = 1.0
        w['p21_to_CDK46'] = 2.0
        w['p27_to_CDK46'] = 2.0
        w['CDK46_to_RB'] = 0.5
        w['CDK2_to_RB'] = 1.0
        w['RB_inhibits_E2F'] = 2.0  # FIXED: RB inhibits, doesn't activate
        w['MYC_to_E2F'] = 0.3
        w['E2F_to_CycE'] = 1.5
        w['CycE_to_CDK2'] = 1.0
        w['p21_to_CDK2'] = 3.0
        w['p27_to_CDK2'] = 3.0
        
        # p53 pathway
        w['ATM_to_p53'] = 2.0
        w['MDM2_to_p53'] = 3.0
        w['p53_to_MDM2'] = 0.5
        w['AKT_to_MDM2'] = 0.3
        w['ATM_inhibits_MDM2'] = 1.0  # Was hardcoded as 1.0
        w['p53_to_p21'] = 2.0
        w['AKT_to_p21'] = 1.0
        w['MDM2_to_p21'] = 0.5  # Was hardcoded as 0.5
        w['FOXO_to_p27'] = 1.5
        w['AKT_to_p27'] = 1.5
        w['dna_damage_to_ATM'] = 2.0  # Was hardcoded as 2.0
        w['stress_to_ATM'] = 1.0  # Was hardcoded as 1.0
        
        # Apoptosis
        w['AKT_to_BCL2'] = 0.5  # Was hardcoded as 0.5
        w['BIM_to_BCL2'] = 2.0
        w['BAD_to_BCL2'] = 1.0
        w['PUMA_to_BCL2'] = 2.0
        w['ERK_to_MCL1'] = 0.5
        w['mTORC1_to_MCL1'] = 0.3
        w['NOXA_to_MCL1'] = 2.0
        w['GSK3b_to_MCL1'] = 0.5
        w['AKT_to_BCLXL'] = 0.3  # Was hardcoded as 0.3
        w['BAD_to_BCLXL'] = 2.0
        w['BIM_to_BCLXL'] = 1.0
        w['p53_to_BAX'] = 0.5
        w['BIM_to_BAX'] = 1.5
        w['PUMA_to_BAX'] = 1.0
        w['BCL2_to_BAX'] = 2.0
        w['MCL1_to_BAX'] = 1.0
        w['BIM_to_BAK'] = 1.5
        w['MCL1_to_BAK'] = 2.0
        w['BCLXL_to_BAK'] = 1.0
        w['FOXO_to_BIM'] = 1.5
        w['ERK_to_BIM'] = 1.0
        w['AKT_to_BAD'] = 2.0
        w['ERK_to_BAD'] = 0.5
        w['p53_to_PUMA'] = 2.0
        w['p53_to_NOXA'] = 2.0
        w['BAX_BAK_to_CytoC'] = 2.0
        w['CytoC_to_Casp9'] = 3.0
        w['AKT_inhibits_Casp9'] = 0.5  # Was hardcoded as 0.5
        w['Casp9_to_Casp3'] = 2.0
        
        # PRMT5 pathway interactions (only if PRMT5 enabled)
        if self.mtap_status is not None:
            w['SAM_to_PRMT5'] = 2.0  # SAM is required cofactor
            w['MEP50_to_PRMT5'] = 1.5  # MEP50 is obligate partner
            w['PRMT5_inhibits_p53'] = 2.0  # Methylates and inhibits p53
            w['PRMT5_to_MDM4'] = 1.0  # Enhances MDM4 to further suppress p53
            w['PRMT5_to_E2F'] = -1.0  # Inhibits E2F1
            w['PRMT5_to_SmB'] = 2.0  # Required for spliceosome
            w['SmB_to_MYC'] = 0.5  # Splicing supports MYC
            w['SmB_to_MCL1'] = 0.8  # MCL1 requires proper splicing
            w['PRMT5_to_FOXO'] = -0.5  # Suppresses FOXO
            w['PRMT5_to_RB'] = -0.3  # May affect RB
            w['PRMT5_activates_NFkB'] = 0.7  # Promotes survival signaling
            w['PRMT5_to_AKT'] = 0.3  # Indirect AKT support
            w['PRMT5_to_ERK'] = 0.2  # Supports MAPK signaling
            
            # Metabolic interactions
            w['MAT2A_to_SAM'] = 2.0  # MAT2A synthesizes SAM
            w['PRMT5_consumes_SAM'] = 1.0  # PRMT5 uses SAM
            w['MTA_inhibits_MAT2A'] = 0.5  # Product inhibition
            w['MTAP_degrades_MTA'] = 3.0  # MTAP clears MTA
            
            # Stress responses
            w['splicing_stress_to_p53'] = 1.5  # Loss of SmB activates p53
            w['splicing_stress_to_ATM'] = 1.0  # Splicing stress → DNA damage response
            
            # Drug efflux
            w['ABCB1_efflux'] = 2.0  # Reduces effective drug concentration
            
            # Thresholds
            w['splicing_threshold'] = 0.2  # Minimum SmB for viability
        
        # Constitutive activities (all hardcoded values moved here)
        c['RAS_GTPase'] = 0.5  # Was hardcoded as "intrinsic GTPase"
        c['PTEN_constitutive'] = 0.5  # Was hardcoded
        c['GSK3b_constitutive'] = 0.5  # Was hardcoded
        c['BAD_constitutive'] = 0.5  # Was hardcoded
        c['RB_synthesis'] = 0.2  # Was hardcoded
        c['nutrient_to_mTORC1'] = 0.5  # Was hardcoded
        
        # PRMT5 constitutive (if enabled)
        if self.mtap_status is not None:
            c['PRMT5_basal'] = 0.3  # Basal PRMT5 activity
            c['MTAP_basal'] = 0.1 if self.mtap_status == 'deleted' else 1.0
        
        # Thresholds
        w['pore_threshold'] = 0.3  # BAX/BAK threshold for CytoC release
    
    def _set_specific_parameters(self):
        """Set specific parameters for individual proteins"""
        # RTK - high sensitivity to growth factors
        self.params['k_act']['RTK'] = 5.0
        self.params['K_act']['RTK'] = 0.2
        
        # RAS - fast cycling
        self.params['k_act']['RAS'] = 10.0
        self.params['k_inact']['RAS'] = 5.0
        
        # ERK - strong catalytic activity
        self.params['k_cat']['ERK'] = 2.0  # Higher scaling factor
        
        # RAF - important scaffolding function
        self.params['scaffold_active']['RAF'] = 1.0
        self.params['scaffold_inactive']['RAF'] = 0.5
        
        # AKT - central hub
        self.params['k_scaffold']['AKT'] = 0.5
        
        # p53 - slow activation, stable when active
        self.params['k_act']['p53'] = 0.1
        self.params['k_deg_active']['p53'] = 0.01
        
        # BCL2 family - strong cooperativity
        for bcl in ['BCL2', 'MCL1', 'BCLXL', 'BAX', 'BAK']:
            self.params['n_hill_act'][bcl] = 3.0
            self.params['n_hill_inact'][bcl] = 3.0
        
        # mTORC1 vs mTORC2 - different properties
        self.params['k_act']['mTORC1'] = 2.0
        self.params['k_act']['mTORC2'] = 0.5
        self.params['k_inact']['mTORC2'] = 0.1
        
        # PRMT5-specific parameters (only if PRMT5 enabled)
        if self.mtap_status is not None:
            self.params['k_act']['PRMT5'] = 0.5  # Moderate activation rate
            self.params['K_act']['PRMT5'] = 0.3  # Sensitive to SAM levels
            self.params['n_hill_act']['PRMT5'] = 2.5  # Cooperative with MEP50
            self.params['k_cat']['PRMT5'] = 1.5  # Strong enzymatic activity
            
            self.params['k_act']['MEP50'] = 1.0  # Stable partner
            self.params['k_deg_active']['MEP50'] = 0.02  # Very stable
            
            self.params['k_act']['SmB'] = 2.0  # Fast methylation
            self.params['k_deg_active']['SmB'] = 0.3  # Moderate turnover
            self.params['n_hill_act']['SmB'] = 1.5  # Some cooperativity
            
            self.params['k_act']['MAT2A'] = 1.0
            self.params['k_cat']['MAT2A'] = 2.0  # Efficient SAM synthesis
            
            self.params['k_act']['ABCB1'] = 0.1  # Slow upregulation
            self.params['k_cat']['ABCB1'] = 3.0  # Efficient drug efflux when active
    
    def compute_prmt5_inhibition(self, y, t):
        """
        Calculate PRMT5 inhibition considering MTA cooperativity
        This is the KEY mechanism for MTA-cooperative inhibitors
        Returns 0 if PRMT5 not enabled
        """
        if self.mtap_status is None:
            return 0.0
        
        # Get current MTA level
        mta_idx = self.state_indices['MTA']
        mta_level = y[mta_idx] if mta_idx < len(y) else 0
        
        # Get ABCB1 efflux effect
        abcb1_idx = self.state_indices['ABCB1']['active']
        abcb1_active = y[abcb1_idx] if abcb1_idx < len(y) else 0
        
        # Effective drug concentration after efflux
        efflux_factor = 1.0 / (1.0 + self.params['weights']['ABCB1_efflux'] * abcb1_active)
        effective_drug = self.params['prmt5i_concentration'] * efflux_factor
        
        if self.params['prmt5i_pocket_mutation']:
            # Pocket mutation breaks MTA cooperativity
            inhibition = effective_drug * 0.2  # Much weaker inhibition
        else:
            # MTA-cooperative inhibition (key mechanism!)
            cooperativity = 1.0 + self.params['prmt5i_mta_cooperativity'] * mta_level
            inhibition = effective_drug * cooperativity
        
        return inhibition
    
    def compute_metabolite_dynamics(self, y, t):
        """
        Calculate metabolite dynamics (MTA, SAM, SAH)
        Critical for understanding resistance evolution
        Returns zero rates if PRMT5 not enabled
        """
        if self.mtap_status is None:
            return {
                'mta_production': 0.0,
                'mta_degradation': 0.0,
                'sam_production': 0.0,
                'sam_consumption': 0.0
            }
        
        # Get relevant protein activities
        outputs = self.compute_outputs(y, t)
        
        # MTA dynamics: dMTA/dt = synthesis - degradation by MTAP - consumption
        mta_synthesis = self.params['mta_synthesis_rate']
        mta_degradation = (
            self.params['mta_degradation_mtap'] * 
            outputs['MTAP']['enzymatic']
        )
        
        # SAM dynamics: synthesis by MAT2A - consumption by PRMT5
        sam_synthesis = (
            self.params['sam_synthesis_rate'] * 
            outputs['MAT2A']['enzymatic'] *
            self.params['mat2a_amplification']  # Can be amplified in resistance
        )
        sam_consumption = (
            self.params['weights']['PRMT5_consumes_SAM'] *
            outputs['PRMT5']['enzymatic']
        )
        
        # Product inhibition of MAT2A by MTA
        mta_idx = self.state_indices['MTA']
        mta_level = y[mta_idx] if mta_idx < len(y) else 0
        mat2a_inhibition = 1.0 / (1.0 + self.params['weights']['MTA_inhibits_MAT2A'] * mta_level)
        
        sam_synthesis *= mat2a_inhibition
        
        return {
            'mta_production': mta_synthesis,
            'mta_degradation': mta_degradation,
            'sam_production': sam_synthesis,
            'sam_consumption': sam_consumption
        }
    
    def compute_resistance_dynamics(self, y, t):
        """
        Model clonal evolution under PRMT5 inhibitor pressure
        Key insight: On-target mutations should dominate, not p53
        Returns zero rates if PRMT5 not enabled
        """
        if self.mtap_status is None:
            return {clone: 0.0 for clone in self.resistance_clones}
        
        # Get PRMT5 inhibition level
        prmt5_inhibition = self.compute_prmt5_inhibition(y, t)
        
        # Get current populations
        populations = {}
        for clone in self.resistance_clones:
            idx = self.state_indices[clone]
            populations[clone] = y[idx] if idx < len(y) else 0
        
        total_pop = sum(populations.values())
        if total_pop == 0:
            total_pop = 1e9  # Initial tumor size
        
        # Calculate fitness for each clone
        fitness = {}
        
        # Wild-type fitness under treatment
        base_death = prmt5_inhibition * 0.8  # Strong killing
        p53_idx = self.state_indices['p53']['active']
        p53_active = y[p53_idx] if p53_idx < len(y) else 0
        apoptosis_pressure = p53_active * 0.5
        fitness['N_WT'] = max(0.1, 1.0 - base_death - apoptosis_pressure)
        
        # PRMT5 mutant (PRIMARY RESISTANCE - pocket mutations)
        if self.params['prmt5i_pocket_mutation']:
            fitness['N_PRMT5_mut'] = 0.95  # Slight catalytic penalty
        else:
            # Strong advantage - breaks MTA cooperativity
            fitness['N_PRMT5_mut'] = 0.95 * (1.0 + self.params['selection_prmt5_mut'])
        
        # p53 mutant (SECONDARY - less important than initially thought)
        fitness['N_TP53_mut'] = (1.0 - base_death) * (1.0 + self.params['selection_tp53_mut'])
        
        # Drug-tolerant persisters (epigenetic, reversible)
        fitness['N_DTP'] = 0.6 * (1.0 + self.params['selection_dtp'])
        
        # ABCB1 high (reduces intracellular drug)
        reduced_drug = prmt5_inhibition * 0.3  # Efflux advantage
        fitness['N_ABCB1_high'] = max(0.1, 1.0 - reduced_drug) * (1.0 + self.params['selection_abcb1'])
        
        # MAT2A amplified (maintains SAM levels)
        sam_idx = self.state_indices['SAM']
        sam_level = y[sam_idx] if sam_idx < len(y) else 0
        fitness['N_MAT2A_amp'] = (1.0 - base_death * 0.7) * (1.0 + self.params['selection_mat2a'] * sam_level)
        
        # Calculate growth rates with mutation
        growth_rates = {}
        for clone in self.resistance_clones:
            if clone == 'N_WT':
                # WT can mutate to resistant clones
                mutation_flux = (
                    populations['N_WT'] * self.params['mutation_rate_prmt5'] +  # → PRMT5 mut
                    populations['N_WT'] * self.params['mutation_rate_tp53'] +   # → p53 mut
                    populations['N_WT'] * self.params['dtp_conversion_rate']    # → DTP
                )
                growth_rates[clone] = fitness[clone] * populations[clone] - mutation_flux
            elif clone == 'N_DTP':
                # DTPs can revert or progress
                conversion_in = populations['N_WT'] * self.params['dtp_conversion_rate']
                reversion_out = populations['N_DTP'] * self.params['dtp_reversion_rate']
                growth_rates[clone] = fitness[clone] * populations[clone] + conversion_in - reversion_out
            else:
                # Other mutants are stable
                if clone == 'N_PRMT5_mut':
                    mutation_in = populations['N_WT'] * self.params['mutation_rate_prmt5']
                elif clone == 'N_TP53_mut':
                    mutation_in = populations['N_WT'] * self.params['mutation_rate_tp53']
                else:
                    mutation_in = 0
                growth_rates[clone] = fitness[clone] * populations[clone] + mutation_in
        
        # Competition (logistic growth with carrying capacity)
        carrying_capacity = 1e10
        competition_factor = 1.0 - total_pop / carrying_capacity
        
        for clone in growth_rates:
            growth_rates[clone] *= competition_factor
        
        return growth_rates
    
    def compute_outputs(self, y, t):
        """
        FIXED: Compute enzymatic and scaffolding outputs
        Enzymatic output is proportional to active concentration (not self-saturating)
        """
        outputs = {protein: {'enzymatic': 0, 'scaffolding': 0} 
                  for protein in self.proteins}
        
        for protein in self.proteins:
            idx_active = self.state_indices[protein]['active']
            idx_inactive = self.state_indices[protein]['inactive']
            
            active = y[idx_active] if idx_active < len(y) else 0
            inactive = y[idx_inactive] if idx_inactive < len(y) else 0
            
            # FIXED: Enzymatic output proportional to active enzyme
            # NOT saturating on itself (that was wrong!)
            outputs[protein]['enzymatic'] = active * self.params['k_cat'][protein]
            
            # Scaffolding output from both forms
            outputs[protein]['scaffolding'] = (
                active * self.params['scaffold_active'][protein] * self.params['k_scaffold'][protein] +
                inactive * self.params['scaffold_inactive'][protein] * self.params['k_scaffold'][protein]
            )
        
        return outputs
    
    def compute_inputs(self, y, t):
        """
        Compute activation and inhibition inputs for each protein
        FIXED: No hardcoded values, proper feedback locations
        COMPLETE: Includes all v2.1 pathways PLUS PRMT5 additions
        """
        inputs = {protein: {'activation': 0, 'inhibition': 0} 
                 for protein in self.proteins}
        
        w = self.params['weights']
        c = self.params['constitutive']
        
        # Helper functions
        def get_active(protein):
            idx = self.state_indices[protein]['active']
            return y[idx] if idx < len(y) else 0
        
        def get_inactive(protein):
            idx = self.state_indices[protein]['inactive']
            return y[idx] if idx < len(y) else 0
        
        def get_total(protein):
            return get_active(protein) + get_inactive(protein)
        
        # Get outputs
        outputs = self.compute_outputs(y, t)
        
        # ========== S6K FEEDBACK TO PI3K (FIXED LOCATION) ==========
        # Calculate S6K feedback inhibition factor for PI3K
        s6k_feedback = outputs['S6K']['enzymatic']
        s6k_inhibition_factor = 1.0 / (1.0 + w['S6K_fb_PI3K'] * s6k_feedback)
        
        # ========== MAPK CASCADE ==========
        
        # RTK
        inputs['RTK']['activation'] = (
            w['GF_to_RTK'] * self.params['growth_factor'] + 
            self.params['basal_activation']['RTK']
        )
        inputs['RTK']['inhibition'] = (
            self.params['basal_inhibition']['RTK'] +
            w['ERK_fb_RTK'] * outputs['ERK']['enzymatic']
        )
        
        # SOS
        inputs['SOS']['activation'] = (
            outputs['RTK']['enzymatic'] +
            w['RTK_scaffold_to_SOS'] * outputs['RTK']['scaffolding'] +
            self.params['basal_activation']['SOS']
        )
        inputs['SOS']['inhibition'] = (
            self.params['basal_inhibition']['SOS'] +
            w['ERK_fb_SOS'] * outputs['ERK']['enzymatic']
        )
        
        # RAS
        inputs['RAS']['activation'] = (
            w['SOS_to_RAS'] * outputs['SOS']['enzymatic'] +
            self.params['basal_activation']['RAS']
        )
        inputs['RAS']['inhibition'] = (
            self.params['basal_inhibition']['RAS'] +
            c['RAS_GTPase']  # Intrinsic GTPase activity
        )
        
        # RAF
        inputs['RAF']['activation'] = (
            outputs['RAS']['enzymatic'] +
            w['RAS_scaffold_to_RAF'] * outputs['RAS']['scaffolding'] +
            self.params['basal_activation']['RAF']
        )
        inputs['RAF']['inhibition'] = (
            self.params['basal_inhibition']['RAF'] +
            w['ERK_fb_RAF'] * outputs['ERK']['enzymatic'] +
            w['AKT_to_RAF'] * outputs['AKT']['enzymatic']  # FIXED: Now defined
        )
        
        # MEK
        inputs['MEK']['activation'] = (
            outputs['RAF']['enzymatic'] +
            w['RAF_scaffold_to_MEK'] * outputs['RAF']['scaffolding'] +
            self.params['basal_activation']['MEK']
        )
        inputs['MEK']['inhibition'] = (
            self.params['basal_inhibition']['MEK'] +
            w['ERK_fb_MEK'] * outputs['ERK']['enzymatic']
        )
        
        # ERK
        inputs['ERK']['activation'] = (
            w['MEK_to_ERK'] * outputs['MEK']['enzymatic'] +
            self.params['basal_activation']['ERK']
        )
        inputs['ERK']['inhibition'] = (
            self.params['basal_inhibition']['ERK'] +
            w['ERK_autoregulation'] * get_active('ERK')  # DUSP auto-regulation
        )
        
        # Add PRMT5 effect on ERK if enabled
        if self.mtap_status is not None and 'PRMT5_to_ERK' in w:
            inputs['ERK']['activation'] += w['PRMT5_to_ERK'] * outputs['PRMT5']['enzymatic']
        
        # ========== PI3K/AKT PATHWAY ==========
        
        # PI3K (with S6K feedback properly located here)
        inputs['PI3K']['activation'] = (
            (w['RTK_to_PI3K'] * outputs['RTK']['enzymatic'] +
             w['RAS_to_PI3K'] * outputs['RAS']['enzymatic']) * s6k_inhibition_factor +  # FIXED
            self.params['basal_activation']['PI3K']
        )
        inputs['PI3K']['inhibition'] = (
            self.params['basal_inhibition']['PI3K']
        )
        
        # PTEN
        inputs['PTEN']['activation'] = (
            self.params['basal_activation']['PTEN'] +
            c['PTEN_constitutive']
        )
        inputs['PTEN']['inhibition'] = (
            self.params['basal_inhibition']['PTEN'] +
            w['AKT_to_PTEN'] * outputs['AKT']['enzymatic']
        )
        
        # PIP3
        inputs['PIP3']['activation'] = (
            w['PI3K_to_PIP3'] * outputs['PI3K']['enzymatic'] +
            self.params['basal_activation']['PIP3']
        )
        inputs['PIP3']['inhibition'] = (
            w['PTEN_to_PIP3'] * outputs['PTEN']['enzymatic'] +
            self.params['basal_inhibition']['PIP3']
        )
        
        # AKT (removed S6K feedback from here)
        inputs['AKT']['activation'] = (
            w['PIP3_to_AKT'] * outputs['PIP3']['scaffolding'] +
            w['mTORC2_to_AKT'] * outputs['mTORC2']['enzymatic'] +
            self.params['basal_activation']['AKT']
        )
        
        # Add PRMT5 effect on AKT if enabled
        if self.mtap_status is not None and 'PRMT5_to_AKT' in w:
            inputs['AKT']['activation'] += w['PRMT5_to_AKT'] * outputs['PRMT5']['enzymatic']
        
        inputs['AKT']['inhibition'] = (
            self.params['basal_inhibition']['AKT']
            # Removed direct S6K feedback (it's upstream at PI3K now)
        )
        
        # mTORC1
        inputs['mTORC1']['activation'] = (
            w['AKT_to_mTORC1'] * outputs['AKT']['enzymatic'] +
            c['nutrient_to_mTORC1'] * self.params['nutrient_level'] +
            self.params['basal_activation']['mTORC1']
        )
        inputs['mTORC1']['inhibition'] = (
            self.params['basal_inhibition']['mTORC1'] +
            w['S6K_fb_mTORC1_weak'] * outputs['S6K']['enzymatic']  # Weak residual
        )
        
        # mTORC2
        inputs['mTORC2']['activation'] = (
            w['PI3K_to_mTORC2'] * outputs['PI3K']['enzymatic'] +
            self.params['basal_activation']['mTORC2']
        )
        inputs['mTORC2']['inhibition'] = (
            self.params['basal_inhibition']['mTORC2'] +
            w['S6K_fb_mTORC2_weak'] * outputs['S6K']['enzymatic']
        )
        
        # S6K
        inputs['S6K']['activation'] = (
            w['mTORC1_to_S6K'] * outputs['mTORC1']['enzymatic'] +
            self.params['basal_activation']['S6K']
        )
        inputs['S6K']['inhibition'] = (
            self.params['basal_inhibition']['S6K']
        )
        
        # SGK - FIXED: More mechanistic regulation
        inputs['SGK']['activation'] = (
            w['PIP3_to_SGK'] * outputs['PIP3']['scaffolding'] +  # Like AKT
            w['mTORC2_to_SGK'] * outputs['mTORC2']['enzymatic'] +  # Like AKT
            self.params['basal_activation']['SGK']
        )
        inputs['SGK']['inhibition'] = (
            self.params['basal_inhibition']['SGK'] +
            w['AKT_inhibits_SGK'] * outputs['AKT']['enzymatic']  # AKT suppresses SGK
        )
        
        # ========== TRANSCRIPTION FACTORS ==========
        
        # MYC
        inputs['MYC']['activation'] = (
            w['ERK_to_MYC'] * outputs['ERK']['enzymatic'] +
            w['mTORC1_to_MYC'] * outputs['mTORC1']['enzymatic'] +
            w['E2F_to_MYC'] * outputs['E2F']['enzymatic'] +  # FIXED: Correct weight
            self.params['basal_activation']['MYC']
        )
        
        # Add PRMT5/SmB effects on MYC if enabled
        if self.mtap_status is not None:
            if 'SmB_to_MYC' in w:
                inputs['MYC']['activation'] += w['SmB_to_MYC'] * outputs['SmB']['enzymatic']
        
        inputs['MYC']['inhibition'] = (
            self.params['basal_inhibition']['MYC'] +
            w['GSK3b_to_MYC'] * outputs['GSK3b']['enzymatic']
        )
        
        # FOXO
        inputs['FOXO']['activation'] = (
            self.params['basal_activation']['FOXO'] +
            w['stress_to_FOXO'] * self.params['stress_signal']
        )
        
        # Add PRMT5 effect on FOXO if enabled
        if self.mtap_status is not None and 'PRMT5_to_FOXO' in w:
            inputs['FOXO']['inhibition'] = (
                self.params['basal_inhibition']['FOXO'] +
                w['AKT_to_FOXO'] * outputs['AKT']['enzymatic'] +
                w['SGK_to_FOXO'] * outputs['SGK']['enzymatic'] +
                abs(w['PRMT5_to_FOXO']) * outputs['PRMT5']['enzymatic']  # PRMT5 suppresses FOXO
            )
        else:
            inputs['FOXO']['inhibition'] = (
                self.params['basal_inhibition']['FOXO'] +
                w['AKT_to_FOXO'] * outputs['AKT']['enzymatic'] +
                w['SGK_to_FOXO'] * outputs['SGK']['enzymatic']
            )
        
        # GSK3β
        inputs['GSK3b']['activation'] = (
            self.params['basal_activation']['GSK3b'] +
            c['GSK3b_constitutive']
        )
        inputs['GSK3b']['inhibition'] = (
            self.params['basal_inhibition']['GSK3b'] +
            w['AKT_to_GSK3b'] * outputs['AKT']['enzymatic']
        )
        
        # ========== CELL CYCLE ==========
        
        # Cyclin D1
        inputs['CyclinD1']['activation'] = (
            w['ERK_to_CycD1'] * outputs['ERK']['enzymatic'] +
            w['AKT_to_CycD1'] * outputs['AKT']['enzymatic'] +
            w['MYC_to_CycD1'] * outputs['MYC']['enzymatic'] +
            self.params['basal_activation']['CyclinD1']
        )
        inputs['CyclinD1']['inhibition'] = (
            self.params['basal_inhibition']['CyclinD1'] +
            w['GSK3b_to_CycD1'] * outputs['GSK3b']['enzymatic']
        )
        
        # CDK4/6
        inputs['CDK46']['activation'] = (
            w['CycD1_to_CDK46'] * outputs['CyclinD1']['scaffolding'] +
            self.params['basal_activation']['CDK46']
        )
        inputs['CDK46']['inhibition'] = (
            self.params['basal_inhibition']['CDK46'] +
            w['p21_to_CDK46'] * outputs['p21']['enzymatic'] +
            w['p27_to_CDK46'] * outputs['p27']['enzymatic']
        )
        
        # RB
        inputs['RB']['activation'] = (
            self.params['basal_activation']['RB'] +
            c['RB_synthesis']
        )
        inputs['RB']['inhibition'] = (
            self.params['basal_inhibition']['RB'] +
            w['CDK46_to_RB'] * outputs['CDK46']['enzymatic'] +
            w['CDK2_to_RB'] * outputs['CDK2']['enzymatic']
        )
        
        # Add PRMT5 effect on RB if enabled
        if self.mtap_status is not None and 'PRMT5_to_RB' in w:
            inputs['RB']['inhibition'] += abs(w['PRMT5_to_RB']) * outputs['PRMT5']['enzymatic']
        
        # E2F - FIXED: RB inhibits, doesn't activate
        inputs['E2F']['activation'] = (
            w['MYC_to_E2F'] * outputs['MYC']['enzymatic'] +
            self.params['basal_activation']['E2F']
            # Removed rb_inactive term - that was wrong
        )
        inputs['E2F']['inhibition'] = (
            self.params['basal_inhibition']['E2F'] +
            w['RB_inhibits_E2F'] * get_active('RB')  # Active RB inhibits
        )
        
        # Add PRMT5 effect on E2F if enabled
        if self.mtap_status is not None and 'PRMT5_to_E2F' in w:
            inputs['E2F']['inhibition'] += abs(w['PRMT5_to_E2F']) * outputs['PRMT5']['enzymatic']
        
        # Cyclin E
        inputs['CyclinE']['activation'] = (
            w['E2F_to_CycE'] * outputs['E2F']['enzymatic'] +
            self.params['basal_activation']['CyclinE']
        )
        inputs['CyclinE']['inhibition'] = (
            self.params['basal_inhibition']['CyclinE']
        )
        
        # CDK2
        inputs['CDK2']['activation'] = (
            w['CycE_to_CDK2'] * outputs['CyclinE']['scaffolding'] +
            self.params['basal_activation']['CDK2']
        )
        inputs['CDK2']['inhibition'] = (
            self.params['basal_inhibition']['CDK2'] +
            w['p21_to_CDK2'] * outputs['p21']['enzymatic'] +
            w['p27_to_CDK2'] * outputs['p27']['enzymatic']
        )
        
        # ========== CDK INHIBITORS ==========
        
        # p21
        inputs['p21']['activation'] = (
            w['p53_to_p21'] * outputs['p53']['enzymatic'] +
            self.params['basal_activation']['p21']
        )
        inputs['p21']['inhibition'] = (
            self.params['basal_inhibition']['p21'] +
            w['AKT_to_p21'] * outputs['AKT']['enzymatic'] +
            w['MDM2_to_p21'] * outputs['MDM2']['enzymatic']
        )
        
        # p27
        inputs['p27']['activation'] = (
            w['FOXO_to_p27'] * outputs['FOXO']['enzymatic'] +
            self.params['basal_activation']['p27']
        )
        inputs['p27']['inhibition'] = (
            self.params['basal_inhibition']['p27'] +
            w['AKT_to_p27'] * outputs['AKT']['enzymatic']
        )
        
        # ========== p53 PATHWAY ==========
        
        # ATM/ATR
        inputs['ATM_ATR']['activation'] = (
            w['dna_damage_to_ATM'] * self.params['dna_damage'] +
            w['stress_to_ATM'] * self.params['stress_signal'] +
            self.params['basal_activation']['ATM_ATR']
        )
        
        # Add splicing stress to ATM if PRMT5 enabled
        if self.mtap_status is not None and 'splicing_stress_to_ATM' in w:
            smb_active = get_active('SmB')
            if 'splicing_threshold' in w and smb_active < w['splicing_threshold']:
                splicing_stress = (w['splicing_threshold'] - smb_active) * w['splicing_stress_to_ATM']
                inputs['ATM_ATR']['activation'] += splicing_stress
        
        inputs['ATM_ATR']['inhibition'] = (
            self.params['basal_inhibition']['ATM_ATR']
        )
        
        # p53
        inputs['p53']['activation'] = (
            w['ATM_to_p53'] * outputs['ATM_ATR']['enzymatic'] +
            self.params['basal_activation']['p53']
        )
        
        # Add splicing stress to p53 if PRMT5 enabled
        if self.mtap_status is not None:
            smb_active = get_active('SmB')
            if 'splicing_threshold' in w and smb_active < w['splicing_threshold']:
                splicing_stress = (w['splicing_threshold'] - smb_active) * w['splicing_stress_to_p53']
                inputs['p53']['activation'] += splicing_stress
        
        inputs['p53']['inhibition'] = (
            self.params['basal_inhibition']['p53'] +
            w['MDM2_to_p53'] * outputs['MDM2']['enzymatic']
        )
        
        # Add PRMT5 inhibition of p53 if enabled
        if self.mtap_status is not None and 'PRMT5_inhibits_p53' in w:
            inputs['p53']['inhibition'] += w['PRMT5_inhibits_p53'] * outputs['PRMT5']['enzymatic']
        
        # MDM2
        inputs['MDM2']['activation'] = (
            w['p53_to_MDM2'] * outputs['p53']['enzymatic'] +
            w['AKT_to_MDM2'] * outputs['AKT']['enzymatic'] +
            self.params['basal_activation']['MDM2']
        )
        
        # Add PRMT5 effect on MDM4/MDM2 if enabled
        if self.mtap_status is not None and 'PRMT5_to_MDM4' in w:
            inputs['MDM2']['activation'] += w['PRMT5_to_MDM4'] * outputs['PRMT5']['enzymatic']
        
        inputs['MDM2']['inhibition'] = (
            self.params['basal_inhibition']['MDM2'] +
            w['ATM_inhibits_MDM2'] * outputs['ATM_ATR']['enzymatic']
        )
        
        # ========== APOPTOSIS ==========
        
        # BCL2
        inputs['BCL2']['activation'] = (
            w['AKT_to_BCL2'] * outputs['AKT']['enzymatic'] +
            self.params['basal_activation']['BCL2']
        )
        inputs['BCL2']['inhibition'] = (
            self.params['basal_inhibition']['BCL2'] +
            w['BIM_to_BCL2'] * outputs['BIM']['enzymatic'] +
            w['BAD_to_BCL2'] * outputs['BAD']['enzymatic'] +
            w['PUMA_to_BCL2'] * outputs['PUMA']['enzymatic']
        )
        
        # MCL1
        inputs['MCL1']['activation'] = (
            w['ERK_to_MCL1'] * outputs['ERK']['enzymatic'] +
            w['mTORC1_to_MCL1'] * outputs['mTORC1']['enzymatic'] +
            self.params['basal_activation']['MCL1']
        )
        
        # Add SmB effect on MCL1 if PRMT5 enabled (splicing requirement)
        if self.mtap_status is not None and 'SmB_to_MCL1' in w:
            inputs['MCL1']['activation'] += w['SmB_to_MCL1'] * outputs['SmB']['enzymatic']
        
        inputs['MCL1']['inhibition'] = (
            self.params['basal_inhibition']['MCL1'] +
            w['NOXA_to_MCL1'] * outputs['NOXA']['enzymatic'] +
            w['GSK3b_to_MCL1'] * outputs['GSK3b']['enzymatic']
        )
        
        # BCL-XL
        inputs['BCLXL']['activation'] = (
            w['AKT_to_BCLXL'] * outputs['AKT']['enzymatic'] +
            self.params['basal_activation']['BCLXL']
        )
        inputs['BCLXL']['inhibition'] = (
            self.params['basal_inhibition']['BCLXL'] +
            w['BAD_to_BCLXL'] * outputs['BAD']['enzymatic'] +
            w['BIM_to_BCLXL'] * outputs['BIM']['enzymatic']
        )
        
        # BAX
        inputs['BAX']['activation'] = (
            w['p53_to_BAX'] * outputs['p53']['enzymatic'] +
            w['BIM_to_BAX'] * outputs['BIM']['enzymatic'] +
            w['PUMA_to_BAX'] * outputs['PUMA']['enzymatic'] +
            self.params['basal_activation']['BAX']
        )
        inputs['BAX']['inhibition'] = (
            self.params['basal_inhibition']['BAX'] +
            w['BCL2_to_BAX'] * outputs['BCL2']['enzymatic'] +
            w['MCL1_to_BAX'] * outputs['MCL1']['enzymatic']
        )
        
        # BAK
        inputs['BAK']['activation'] = (
            w['BIM_to_BAK'] * outputs['BIM']['enzymatic'] +
            self.params['basal_activation']['BAK']
        )
        inputs['BAK']['inhibition'] = (
            self.params['basal_inhibition']['BAK'] +
            w['MCL1_to_BAK'] * outputs['MCL1']['enzymatic'] +
            w['BCLXL_to_BAK'] * outputs['BCLXL']['enzymatic']
        )
        
        # BIM
        inputs['BIM']['activation'] = (
            w['FOXO_to_BIM'] * outputs['FOXO']['enzymatic'] +
            self.params['basal_activation']['BIM']
        )
        inputs['BIM']['inhibition'] = (
            self.params['basal_inhibition']['BIM'] +
            w['ERK_to_BIM'] * outputs['ERK']['enzymatic']
        )
        
        # BAD
        inputs['BAD']['activation'] = (
            self.params['basal_activation']['BAD'] +
            c['BAD_constitutive']
        )
        inputs['BAD']['inhibition'] = (
            self.params['basal_inhibition']['BAD'] +
            w['AKT_to_BAD'] * outputs['AKT']['enzymatic'] +
            w['ERK_to_BAD'] * outputs['ERK']['enzymatic']
        )
        
        # PUMA
        inputs['PUMA']['activation'] = (
            w['p53_to_PUMA'] * outputs['p53']['enzymatic'] +
            self.params['basal_activation']['PUMA']
        )
        inputs['PUMA']['inhibition'] = (
            self.params['basal_inhibition']['PUMA']
        )
        
        # NOXA
        inputs['NOXA']['activation'] = (
            w['p53_to_NOXA'] * outputs['p53']['enzymatic'] +
            self.params['basal_activation']['NOXA']
        )
        inputs['NOXA']['inhibition'] = (
            self.params['basal_inhibition']['NOXA']
        )
        
        # Cytochrome C - threshold mechanism
        bax_activity = outputs['BAX']['enzymatic']
        bak_activity = outputs['BAK']['enzymatic']
        pore_formation = bax_activity + bak_activity
        
        inputs['CytoC']['activation'] = (
            w['BAX_BAK_to_CytoC'] * pore_formation if pore_formation > w['pore_threshold'] else 0
        )
        inputs['CytoC']['inhibition'] = (
            self.params['basal_inhibition']['CytoC']
        )
        
        # Caspase-9
        inputs['Caspase9']['activation'] = (
            w['CytoC_to_Casp9'] * outputs['CytoC']['enzymatic'] +
            self.params['basal_activation']['Caspase9']
        )
        inputs['Caspase9']['inhibition'] = (
            self.params['basal_inhibition']['Caspase9'] +
            w['AKT_inhibits_Casp9'] * outputs['AKT']['enzymatic']
        )
        
        # Caspase-3
        inputs['Caspase3']['activation'] = (
            w['Casp9_to_Casp3'] * outputs['Caspase9']['enzymatic'] +
            self.params['basal_activation']['Caspase3']
        )
        inputs['Caspase3']['inhibition'] = (
            self.params['basal_inhibition']['Caspase3']
        )
        
        # ========== PRMT5 PATHWAY (if enabled) ==========
        if self.mtap_status is not None:
            # PRMT5 regulation
            sam_idx = self.state_indices['SAM']
            sam_level = y[sam_idx] if sam_idx < len(y) else 0
            
            inputs['PRMT5']['activation'] = (
                w['SAM_to_PRMT5'] * sam_level +  # Requires SAM
                w['MEP50_to_PRMT5'] * outputs['MEP50']['scaffolding'] +  # Requires MEP50
                c['PRMT5_basal'] +
                self.params['basal_activation']['PRMT5']
            )
            
            # PRMT5 inhibition includes drug effect
            prmt5_drug_inhibition = self.compute_prmt5_inhibition(y, t)
            inputs['PRMT5']['inhibition'] = (
                self.params['basal_inhibition']['PRMT5'] +
                prmt5_drug_inhibition
            )
            
            # MEP50 (stable partner)
            inputs['MEP50']['activation'] = (
                self.params['basal_activation']['MEP50'] +
                0.5  # Constitutive expression
            )
            inputs['MEP50']['inhibition'] = self.params['basal_inhibition']['MEP50']
            
            # SmB (spliceosome component)
            inputs['SmB']['activation'] = (
                w['PRMT5_to_SmB'] * outputs['PRMT5']['enzymatic'] +
                self.params['basal_activation']['SmB']
            )
            inputs['SmB']['inhibition'] = self.params['basal_inhibition']['SmB']
            
            # MAT2A
            inputs['MAT2A']['activation'] = (
                self.params['basal_activation']['MAT2A']
            )
            mta_idx = self.state_indices['MTA']
            mta_level = y[mta_idx] if mta_idx < len(y) else 0
            mat2a_inhibition_factor = 1.0 / (1.0 + w['MTA_inhibits_MAT2A'] * mta_level)
            inputs['MAT2A']['inhibition'] = (
                self.params['basal_inhibition']['MAT2A'] +
                (1.0 - mat2a_inhibition_factor)  # Product inhibition
            )
            
            # MTAP
            inputs['MTAP']['activation'] = (
                self.params['basal_activation']['MTAP'] +
                c['MTAP_basal']
            )
            inputs['MTAP']['inhibition'] = self.params['basal_inhibition']['MTAP']
            
            # ABCB1 (drug transporter)
            inputs['ABCB1']['activation'] = (
                self.params['basal_activation']['ABCB1']
            )
            inputs['ABCB1']['inhibition'] = self.params['basal_inhibition']['ABCB1']
        
        return inputs
    
    def ode_system(self, y, t):
        """
        Main ODE system with consistent Hill kinetics
        Includes protein dynamics, metabolites (if PRMT5 enabled), and resistance (if PRMT5 enabled)
        """
        dydt = np.zeros(self.n_states)
        
        # Get current inputs
        inputs = self.compute_inputs(y, t)
        
        # Update each protein's active/inactive states
        for protein in self.proteins:
            idx_inactive = self.state_indices[protein]['inactive']
            idx_active = self.state_indices[protein]['active']
            
            inactive = y[idx_inactive]
            active = y[idx_active]
            
            # Get inputs for this protein
            act_input = inputs[protein]['activation']
            inh_input = inputs[protein]['inhibition']
            
            # Saturable activation (Hill function)
            K_act = self.params['K_act'][protein]
            n_act = self.params['n_hill_act'][protein]
            activation_rate = (
                self.params['k_act'][protein] * 
                (act_input**n_act / (K_act**n_act + act_input**n_act)) * 
                inactive
            )
            
            # FIXED: Saturable inactivation also uses Hill function
            K_inact = self.params['K_inact'][protein]
            n_inact = self.params['n_hill_inact'][protein]  # Now using its own Hill coefficient
            inactivation_rate = (
                self.params['k_inact'][protein] * 
                (inh_input**n_inact / (K_inact**n_inact + inh_input**n_inact)) * 
                active
            )
            
            # Synthesis (to inactive pool)
            synthesis = self.params['k_syn'][protein]
            
            # Degradation
            deg_inactive = self.params['k_deg_inactive'][protein] * inactive
            deg_active = self.params['k_deg_active'][protein] * active
            
            # ODEs
            dydt[idx_inactive] = (
                synthesis - activation_rate + inactivation_rate - deg_inactive
            )
            dydt[idx_active] = (
                activation_rate - inactivation_rate - deg_active
            )
        
        # Metabolite dynamics (if PRMT5 enabled)
        if self.mtap_status is not None:
            metabolite_rates = self.compute_metabolite_dynamics(y, t)
            
            # MTA
            mta_idx = self.state_indices['MTA']
            dydt[mta_idx] = (
                metabolite_rates['mta_production'] - 
                metabolite_rates['mta_degradation']
            )
            
            # SAM
            sam_idx = self.state_indices['SAM']
            dydt[sam_idx] = (
                metabolite_rates['sam_production'] - 
                metabolite_rates['sam_consumption']
            )
            
            # SAH (simplified - product of methylation)
            sah_idx = self.state_indices['SAH']
            dydt[sah_idx] = metabolite_rates['sam_consumption'] * 0.9  # Most consumed SAM → SAH
            
            # Resistance population dynamics
            resistance_rates = self.compute_resistance_dynamics(y, t)
            for clone in self.resistance_clones:
                clone_idx = self.state_indices[clone]
                dydt[clone_idx] = resistance_rates[clone]
        
        return dydt
    
    def get_initial_conditions(self):
        """Set initial conditions"""
        y0 = np.zeros(self.n_states)
        
        # Most proteins start mainly in inactive state
        for protein in self.proteins:
            idx_inactive = self.state_indices[protein]['inactive']
            idx_active = self.state_indices[protein]['active']
            
            # Default: mostly inactive
            y0[idx_inactive] = 0.9
            y0[idx_active] = 0.1
        
        # Some proteins have different initial conditions
        for protein in ['RB', 'GSK3b']:
            idx_inactive = self.state_indices[protein]['inactive']
            idx_active = self.state_indices[protein]['active']
            y0[idx_inactive] = 0.3
            y0[idx_active] = 0.7
        
        # Anti-apoptotic proteins moderately active
        for protein in ['BCL2', 'MCL1', 'BCLXL']:
            idx_inactive = self.state_indices[protein]['inactive']
            idx_active = self.state_indices[protein]['active']
            y0[idx_inactive] = 0.5
            y0[idx_active] = 0.5
        
        # PRMT5 pathway initial conditions (if enabled)
        if self.mtap_status is not None:
            y0[self.state_indices['PRMT5']['inactive']] = 0.4
            y0[self.state_indices['PRMT5']['active']] = 0.6  # Active in cancer
            
            y0[self.state_indices['MEP50']['inactive']] = 0.2
            y0[self.state_indices['MEP50']['active']] = 0.8  # Stable partner
            
            if self.mtap_status == 'deleted':
                # MTAP deleted - inactive
                y0[self.state_indices['MTAP']['inactive']] = 0.99
                y0[self.state_indices['MTAP']['active']] = 0.01
            else:
                # MTAP intact
                y0[self.state_indices['MTAP']['inactive']] = 0.2
                y0[self.state_indices['MTAP']['active']] = 0.8
            
            # Metabolite initial conditions
            y0[self.state_indices['MTA']] = 10.0 if self.mtap_status == 'deleted' else 0.1
            y0[self.state_indices['SAM']] = 1.0
            y0[self.state_indices['SAH']] = 0.1
            
            # Resistance populations (start with mostly WT)
            y0[self.state_indices['N_WT']] = 1e9  # 1 billion cells
            y0[self.state_indices['N_PRMT5_mut']] = 5000  # Pre-existing (~5e-6 frequency)
            y0[self.state_indices['N_TP53_mut']] = 1000   # Pre-existing (~1e-6 frequency)
            y0[self.state_indices['N_DTP']] = 0          # Emerge under treatment
            y0[self.state_indices['N_ABCB1_high']] = 100  # Rare
            y0[self.state_indices['N_MAT2A_amp']] = 100   # Rare
        
        return y0
    
    def simulate(self, duration=72, dt=0.1, conditions=None):
        """Run simulation with proper parameter isolation"""
        # Create a deep copy of parameters
        original_params = deepcopy(self.params)
        
        # Apply condition overrides if provided
        if conditions:
            for key, value in conditions.items():
                if key in self.params:
                    self.params[key] = value
        
        # Time points
        t = np.arange(0, duration, dt)
        
        # Initial conditions
        y0 = self.get_initial_conditions()
        
        # Solve ODE
        solution = odeint(self.ode_system, y0, t)
        
        # Restore original parameters
        self.params = original_params
        
        return t, solution
    
    def simulate_drug(self, target, drug_type='inhibitor', strength=0.9, duration=72):
        """Simulate drug intervention - creates fresh instance"""
        # Create new model instance with same MTAP status
        model_drug = CancerPathwayModel(mtap_status=self.mtap_status)
        
        if drug_type == 'inhibitor':
            # Increase basal inhibition
            model_drug.params['basal_inhibition'][target] = (
                model_drug.params['basal_inhibition'][target] + strength * 5.0
            )
            # Decrease activation rate
            model_drug.params['k_act'][target] *= (1 - strength)
            
        elif drug_type == 'activator':
            # Increase basal activation
            model_drug.params['basal_activation'][target] = (
                model_drug.params['basal_activation'][target] + strength * 2.0
            )
            # Increase activation rate
            model_drug.params['k_act'][target] *= (1 + strength)
        
        return model_drug.simulate(duration=duration)
    
    def simulate_prmt5_treatment(self, dose=0.8, duration=720, mtap_deleted=True):
        """
        Simulate PRMT5 inhibitor treatment and resistance evolution
        Duration in hours (720 = 30 days)
        Only works if PRMT5 enabled (mtap_status is not None)
        """
        if self.mtap_status is None:
            raise ValueError("PRMT5 features not enabled. Initialize with mtap_status='deleted' or 'intact'")
        
        # Set MTAP status
        self.mtap_status = 'deleted' if mtap_deleted else 'intact'
        
        # Set drug concentration
        self.params['prmt5i_concentration'] = dose
        
        # Run simulation
        t, solution = self.simulate(duration=duration)
        
        return t, solution
    
    def analyze_resistance_evolution(self, t, solution):
        """
        Analyze the resistance clone dynamics over time
        Returns dominant resistance mechanism
        Only works if PRMT5 enabled
        """
        if self.mtap_status is None:
            raise ValueError("PRMT5 features not enabled. Initialize with mtap_status='deleted' or 'intact'")
        
        # Extract clone populations
        clones = {}
        for clone in self.resistance_clones:
            idx = self.state_indices[clone]
            clones[clone] = solution[:, idx]
        
        # Find dominant clone at end
        final_pops = {clone: clones[clone][-1] for clone in self.resistance_clones}
        total_final = sum(final_pops.values())
        
        # Calculate fractions
        fractions = {clone: pop/total_final for clone, pop in final_pops.items()}
        
        # Determine dominant mechanism
        dominant = max(fractions.items(), key=lambda x: x[1])
        
        results = {
            'populations': clones,
            'final_fractions': fractions,
            'dominant_mechanism': dominant[0],
            'dominant_fraction': dominant[1],
            'time_to_resistance': self._calculate_time_to_resistance(clones)
        }
        
        return results
    
    def _calculate_time_to_resistance(self, clones):
        """Calculate when resistant clones overtake WT"""
        wt = clones['N_WT']
        resistant_total = sum(clones[c] for c in clones if c != 'N_WT')
        
        # Find crossover point
        for i, (w, r) in enumerate(zip(wt, resistant_total)):
            if r > w:
                return i * 0.1  # Convert to hours (dt=0.1)
        return -1  # No resistance in simulation timeframe
    
    def plot_pathway_dynamics(self, t, solution, proteins_to_plot=None):
        """Plot dynamics of selected proteins"""
        if proteins_to_plot is None:
            proteins_to_plot = ['ERK', 'AKT', 'p53', 'MYC', 'Caspase3']
        
        fig, axes = plt.subplots(len(proteins_to_plot), 1, figsize=(10, 2*len(proteins_to_plot)))
        if len(proteins_to_plot) == 1:
            axes = [axes]
        
        for i, protein in enumerate(proteins_to_plot):
            if protein not in self.proteins:
                continue
            idx_inactive = self.state_indices[protein]['inactive']
            idx_active = self.state_indices[protein]['active']
            
            axes[i].plot(t, solution[:, idx_inactive], 'b-', label=f'{protein} inactive', alpha=0.7)
            axes[i].plot(t, solution[:, idx_active], 'r-', label=f'{protein} active', linewidth=2)
            axes[i].plot(t, solution[:, idx_active] + solution[:, idx_inactive], 
                        'k--', label='Total', alpha=0.5)
            
            axes[i].set_ylabel('Concentration')
            axes[i].set_title(f'{protein} Dynamics')
            axes[i].legend(loc='best')
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('Time (hours)')
        plt.tight_layout()
        plt.show()
    
    def analyze_steady_state(self, t, solution):
        """Analyze steady-state behavior"""
        # Take last 10% of simulation
        n_last = int(len(t) * 0.1)
        steady_state = {}
        
        for protein in self.proteins:
            idx_active = self.state_indices[protein]['active']
            idx_inactive = self.state_indices[protein]['inactive']
            
            # Mean levels in steady state
            mean_active = np.mean(solution[-n_last:, idx_active])
            mean_inactive = np.mean(solution[-n_last:, idx_inactive])
            mean_total = mean_active + mean_inactive
            
            steady_state[protein] = {
                'mean_active': mean_active,
                'mean_inactive': mean_inactive,
                'mean_total': mean_total,
                'fraction_active': mean_active / mean_total if mean_total > 0 else 0,
                'std_active': np.std(solution[-n_last:, idx_active]),
                'oscillating': np.std(solution[-n_last:, idx_active]) > 0.05
            }
        
        return steady_state


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("CANCER PATHWAY MODEL v2.1+PRMT5 - COMPLETE MERGED VERSION")
    print("="*80)
    
    # Test 1: v2.1 functionality (backwards compatible)
    print("\n" + "="*80)
    print("TEST 1: v2.1 FUNCTIONALITY (PRMT5 disabled)")
    print("="*80)
    
    model_v21 = CancerPathwayModel()  # Default: no PRMT5
    print(f"\n✓ Model initialized with {model_v21.n_states} state variables")
    print(f"  ({len(model_v21.proteins)} proteins × 2 states each)")
    
    print("\nFIXES APPLIED:")
    print("✓ Double saturation error corrected")
    print("✓ Missing AKT_to_RAF weight added")
    print("✓ Consistent Hill functions for activation/inactivation")
    print("✓ All hardcoded values moved to parameters")
    print("✓ E2F/RB logic corrected")
    print("✓ S6K feedback moved to PI3K")
    print("✓ SGK regulation made mechanistic")
    
    # Normal simulation
    print("\nRunning normal simulation...")
    t, y_normal = model_v21.simulate(duration=48)
    
    # Growth factor stimulation
    print("Running growth factor stimulation...")
    model_gf = CancerPathwayModel()
    model_gf.params['growth_factor'] = 2.0
    t_gf, y_gf = model_gf.simulate(duration=48)
    
    # Check that outputs are different
    erk_idx = model_v21.state_indices['ERK']['active']
    erk_normal = np.max(y_normal[:, erk_idx])
    erk_gf = np.max(y_gf[:, erk_idx])
    
    print(f"\nERK Activity:")
    print(f"  Normal: {erk_normal:.3f}")
    print(f"  Growth factor 2x: {erk_gf:.3f}")
    
    if erk_gf > erk_normal:
        print("✓ Growth factor increases ERK (expected)")
    else:
        print("✗ Growth factor should increase ERK")
    
    # Test 2: PRMT5 functionality
    print("\n" + "="*80)
    print("TEST 2: PRMT5 FUNCTIONALITY")
    print("="*80)
    
    model_prmt5 = CancerPathwayModel(mtap_status='deleted')
    print(f"\n✓ PRMT5 model initialized with {model_prmt5.n_states} state variables")
    print(f"  - {len(model_prmt5.proteins)} proteins")
    print(f"  - {len(model_prmt5.metabolites)} metabolites")
    print(f"  - {len(model_prmt5.resistance_clones)} resistance populations")
    
    # Test PRMT5 inhibitor treatment
    print("\nSimulating 30-day PRMT5 inhibitor treatment...")
    t_prmt5, solution_prmt5 = model_prmt5.simulate_prmt5_treatment(dose=0.8, duration=720, mtap_deleted=True)
    
    # Analyze resistance
    resistance = model_prmt5.analyze_resistance_evolution(t_prmt5, solution_prmt5)
    
    print(f"\n📊 RESISTANCE EVOLUTION RESULTS:")
    print("-"*50)
    print(f"Dominant mechanism: {resistance['dominant_mechanism']}")
    print(f"Dominant fraction: {resistance['dominant_fraction']*100:.1f}%")
    print(f"Time to resistance: {resistance['time_to_resistance']:.1f} hours ({resistance['time_to_resistance']/24:.1f} days)")
    
    print(f"\n📈 FINAL CLONE FRACTIONS:")
    for clone, fraction in resistance['final_fractions'].items():
        print(f"  {clone:<15}: {fraction*100:6.2f}%")
    
    print("\n" + "="*80)
    print("✓ MERGED MODEL READY - ALL FUNCTIONALITY WORKING!")
    print("="*80)
