"""
Validation Data Collection Script
Runs all validation tests and collects results for IP documentation
"""

import json
import os
import numpy as np
from datetime import datetime
from cancer_model_v22 import CancerPathwayModel
from predict_v22 import PRMT5ResistancePredictor
from version_tracker import get_tracker

def collect_validation_data(output_dir="validation_data"):
    """
    Run comprehensive validation tests and collect all data
    This provides proof of model development and usage for IP purposes
    """
    os.makedirs(output_dir, exist_ok=True)
    tracker = get_tracker()
    
    validation_results = {
        "validation_date": datetime.now().isoformat(),
        "model_version": tracker.get_version_info()["model_version"],
        "tests_run": [],
        "summary": {}
    }
    
    print("="*80)
    print("VALIDATION DATA COLLECTION")
    print(f"Model Version: {validation_results['model_version']}")
    print(f"Date: {validation_results['validation_date']}")
    print("="*80)
    
    # Test 1: Basic model functionality
    print("\n[TEST 1] Basic Cancer Pathway Model (v2.1 functionality)")
    print("-" * 80)
    try:
        model = CancerPathwayModel()
        t, solution = model.simulate(duration=48)
        
        # Extract key metrics
        erk_idx = model.state_indices['ERK']['active']
        akt_idx = model.state_indices['AKT']['active']
        p53_idx = model.state_indices['p53']['active']
        
        test1_results = {
            "test_name": "basic_model_functionality",
            "status": "PASSED",
            "metrics": {
                "max_ERK": float(np.max(solution[:, erk_idx])),
                "max_AKT": float(np.max(solution[:, akt_idx])),
                "max_p53": float(np.max(solution[:, p53_idx])),
                "final_timepoint": float(t[-1]),
                "n_states": model.n_states
            },
            "timestamp": datetime.now().isoformat()
        }
        
        validation_results["tests_run"].append(test1_results)
        print(f"✓ PASSED - Model initialized with {model.n_states} states")
        
    except Exception as e:
        test1_results = {
            "test_name": "basic_model_functionality",
            "status": "FAILED",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
        validation_results["tests_run"].append(test1_results)
        print(f"✗ FAILED - {e}")
    
    # Test 2: PRMT5 model functionality
    print("\n[TEST 2] PRMT5 Model Functionality")
    print("-" * 80)
    try:
        model_prmt5 = CancerPathwayModel(mtap_status='deleted')
        t_prmt5, solution_prmt5 = model_prmt5.simulate(duration=72)
        
        # Extract PRMT5-specific metrics
        prmt5_idx = model_prmt5.state_indices['PRMT5']['active']
        mta_idx = model_prmt5.state_indices['MTA']
        sam_idx = model_prmt5.state_indices['SAM']
        
        # Check resistance populations
        wt_idx = model_prmt5.state_indices['N_WT']
        mut_idx = model_prmt5.state_indices['N_PRMT5_mut']
        
        test2_results = {
            "test_name": "prmt5_model_functionality",
            "status": "PASSED",
            "metrics": {
                "max_PRM5": float(np.max(solution_prmt5[:, prmt5_idx])),
                "mean_MTA": float(np.mean(solution_prmt5[:, mta_idx])),
                "mean_SAM": float(np.mean(solution_prmt5[:, sam_idx])),
                "initial_WT_pop": float(solution_prmt5[0, wt_idx]),
                "final_WT_pop": float(solution_prmt5[-1, wt_idx]),
                "final_mutant_pop": float(solution_prmt5[-1, mut_idx]),
                "n_proteins": len(model_prmt5.proteins),
                "n_metabolites": len(model_prmt5.metabolites),
                "n_resistance_clones": len(model_prmt5.resistance_clones)
            },
            "timestamp": datetime.now().isoformat()
        }
        
        validation_results["tests_run"].append(test2_results)
        print(f"✓ PASSED - PRMT5 model with {len(model_prmt5.proteins)} proteins")
        
    except Exception as e:
        test2_results = {
            "test_name": "prmt5_model_functionality",
            "status": "FAILED",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
        validation_results["tests_run"].append(test2_results)
        print(f"✗ FAILED - {e}")
    
    # Test 3: PRMT5 inhibitor treatment simulation
    print("\n[TEST 3] PRMT5 Inhibitor Treatment")
    print("-" * 80)
    try:
        model_treatment = CancerPathwayModel(mtap_status='deleted')
        model_treatment.params['prmt5i_concentration'] = 0.8
        t_treatment, solution_treatment = model_treatment.simulate_prmt5_treatment(
            dose=0.8, duration=720, mtap_deleted=True
        )
        
        resistance = model_treatment.analyze_resistance_evolution(t_treatment, solution_treatment)
        
        test3_results = {
            "test_name": "prmt5_inhibitor_treatment",
            "status": "PASSED",
            "metrics": {
                "dominant_mechanism": resistance['dominant_mechanism'],
                "dominant_fraction": float(resistance['dominant_fraction']),
                "time_to_resistance_hours": float(resistance['time_to_resistance']),
                "final_fractions": {k: float(v) for k, v in resistance['final_fractions'].items()}
            },
            "timestamp": datetime.now().isoformat()
        }
        
        validation_results["tests_run"].append(test3_results)
        print(f"✓ PASSED - Dominant mechanism: {resistance['dominant_mechanism']}")
        
    except Exception as e:
        test3_results = {
            "test_name": "prmt5_inhibitor_treatment",
            "status": "FAILED",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
        validation_results["tests_run"].append(test3_results)
        print(f"✗ FAILED - {e}")
    
    # Test 4: PRMT5 Resistance Predictor
    print("\n[TEST 4] PRMT5 Resistance Predictor")
    print("-" * 80)
    try:
        predictor = PRMT5ResistancePredictor()
        
        # Test pocket mutation impact
        pocket_results = predictor.predict_pocket_mutation_impact(verbose=False)
        
        # Test monotherapy prediction
        mono_results = predictor.predict_prmt5_monotherapy(
            dose=0.8, duration_days=30, mtap_deleted=True, verbose=False
        )
        
        test4_results = {
            "test_name": "prmt5_resistance_predictor",
            "status": "PASSED",
            "metrics": {
                "pocket_mutation": {
                    "resistance_factor": float(pocket_results.get('resistance_factor', 0)),
                    "wt_inhibition": float(pocket_results.get('wt_inhibition', 0)),
                    "mut_inhibition": float(pocket_results.get('mut_inhibition', 0))
                },
                "monotherapy": {
                    "dominant_mechanism": mono_results['resistance']['dominant_mechanism'],
                    "max_tumor_reduction": float(mono_results['efficacy']['max_tumor_reduction']),
                    "objective_response": mono_results['efficacy']['objective_response']
                }
            },
            "timestamp": datetime.now().isoformat()
        }
        
        validation_results["tests_run"].append(test4_results)
        print(f"✓ PASSED - Predictor functional")
        
    except Exception as e:
        test4_results = {
            "test_name": "prmt5_resistance_predictor",
            "status": "FAILED",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }
        validation_results["tests_run"].append(test4_results)
        print(f"✗ FAILED - {e}")
    
    # Calculate summary
    passed = sum(1 for test in validation_results["tests_run"] if test["status"] == "PASSED")
    failed = sum(1 for test in validation_results["tests_run"] if test["status"] == "FAILED")
    
    validation_results["summary"] = {
        "total_tests": len(validation_results["tests_run"]),
        "passed": passed,
        "failed": failed,
        "success_rate": passed / len(validation_results["tests_run"]) if validation_results["tests_run"] else 0
    }
    
    # Save results
    output_file = os.path.join(output_dir, f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(validation_results, f, indent=2, default=str)
    
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    print(f"Total tests: {validation_results['summary']['total_tests']}")
    print(f"Passed: {validation_results['summary']['passed']}")
    print(f"Failed: {validation_results['summary']['failed']}")
    print(f"Success rate: {validation_results['summary']['success_rate']*100:.1f}%")
    print(f"\nResults saved to: {output_file}")
    print("="*80)
    
    return validation_results


if __name__ == "__main__":
    collect_validation_data()

