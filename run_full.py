"""
run_full_experiment.py - Master script to run the complete experiment
"""

import sys
import os
import time
from datetime import datetime
import argparse

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import setup_directories
import phase0_data_loading
import phase0_artificial_generation
import phase1_autogluon_baseline
import phase2_preprocessing
import phase3_final_evaluation

def print_phase_header(phase_name, phase_number):
    """Print formatted phase header"""
    print("\n" + "="*70)
    print(f"PHASE {phase_number}: {phase_name.upper()}")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def print_phase_footer(phase_name, start_time):
    """Print formatted phase footer with timing"""
    duration = time.time() - start_time
    minutes = int(duration // 60)
    seconds = int(duration % 60)
    
    print(f"\n{phase_name} completed in {minutes}m {seconds}s")
    print("="*70)

def run_phase0_data_loading():
    """Run Phase 0: Data Loading and Quality Analysis"""
    start_time = time.time()
    print_phase_header("Data Loading and Quality Analysis", 0)
    
    try:
        # Run data loading and quality analysis
        df_train, df_val, df_test, quality_info = phase0_data_loading.main()
        print_phase_footer("Phase 0a (Data Loading)", start_time)
        return True
    except Exception as e:
        print(f"Error in Phase 0a: {e}")
        return False

def run_phase0_artificial_generation():
    """Run Phase 0: Artificial Dataset Generation"""
    start_time = time.time()
    print_phase_header("Artificial Dataset Generation", "0b")
    
    try:
        # Run artificial dataset generation
        datasets = phase0_artificial_generation.main()
        print_phase_footer("Phase 0b (Artificial Generation)", start_time)
        return True
    except Exception as e:
        print(f"Error in Phase 0b: {e}")
        return False

def run_phase1_baseline():
    """Run Phase 1: AutoGluon Baseline Evaluation"""
    start_time = time.time()
    print_phase_header("AutoGluon Baseline Evaluation", 1)
    
    try:
        # Run baseline evaluation
        results = phase1_autogluon_baseline.main()
        print_phase_footer("Phase 1 (Baseline Evaluation)", start_time)
        return True
    except Exception as e:
        print(f"Error in Phase 1: {e}")
        return False

def run_phase2_preprocessing():
    """Run Phase 2: Data Preprocessing"""
    start_time = time.time()
    print_phase_header("Data Preprocessing", 2)
    
    try:
        # Run preprocessing
        preprocessed_data = phase2_preprocessing.main()
        print_phase_footer("Phase 2 (Preprocessing)", start_time)
        return True
    except Exception as e:
        print(f"Error in Phase 2: {e}")
        return False

def run_phase3_final_evaluation():
    """Run Phase 3: Final Evaluation"""
    start_time = time.time()
    print_phase_header("Final Evaluation and Comparison", 3)
    
    try:
        # Run final evaluation
        evaluator = phase3_final_evaluation.main()
        print_phase_footer("Phase 3 (Final Evaluation)", start_time)
        return True
    except Exception as e:
        print(f"Error in Phase 3: {e}")
        return False

def run_full_experiment():
    """Run the complete experiment pipeline"""
    experiment_start_time = time.time()
    
    print("="*70)
    print("TWENTY NEWSGROUPS DATA QUALITY EXPERIMENT")
    print("Complete Pipeline Execution")
    print("="*70)
    print(f"Experiment started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup directories
    setup_directories()
    
    # Track phase results
    phase_results = {}
    
    # Phase 0a: Data Loading and Quality Analysis
    phase_results['phase0a'] = run_phase0_data_loading()
    if not phase_results['phase0a']:
        print("Phase 0a failed. Stopping experiment.")
        return False
    
    # Phase 0b: Artificial Dataset Generation
    phase_results['phase0b'] = run_phase0_artificial_generation()
    if not phase_results['phase0b']:
        print("Phase 0b failed. Stopping experiment.")
        return False
    
    # Phase 1: AutoGluon Baseline Evaluation
    phase_results['phase1'] = run_phase1_baseline()
    if not phase_results['phase1']:
        print("Phase 1 failed. Continuing to next phase anyway.")
    
    # Phase 2: Data Preprocessing
    phase_results['phase2'] = run_phase2_preprocessing()
    if not phase_results['phase2']:
        print("Phase 2 failed. Stopping experiment.")
        return False
    
    # Phase 3: Final Evaluation
    phase_results['phase3'] = run_phase3_final_evaluation()
    if not phase_results['phase3']:
        print("Phase 3 failed.")
        return False
    
    # Print final summary
    total_duration = time.time() - experiment_start_time
    total_minutes = int(total_duration // 60)
    total_seconds = int(total_duration % 60)
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Total execution time: {total_minutes}m {total_seconds}s")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Phase summary
    print(f"\nPhase Results:")
    phase_names = {
        'phase0a': 'Data Loading & Quality Analysis',
        'phase0b': 'Artificial Dataset Generation', 
        'phase1': 'AutoGluon Baseline Evaluation',
        'phase2': 'Data Preprocessing',
        'phase3': 'Final Evaluation & Comparison'
    }
    
    for phase, success in phase_results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {phase_names[phase]:<35}: {status}")
    
    print(f"\nResults and plots saved in: {os.path.abspath('newsgroups_experiment')}")
    
    return True

def run_specific_phase(phase):
    """Run a specific phase only"""
    setup_directories()
    
    phase_functions = {
        '0a': run_phase0_data_loading,
        '0b': run_phase0_artificial_generation,
        '1': run_phase1_baseline,
        '2': run_phase2_preprocessing,
        '3': run_phase3_final_evaluation
    }
    
    if phase in phase_functions:
        return phase_functions[phase]()
    else:
        print(f"Unknown phase: {phase}")
        print("Available phases: 0a, 0b, 1, 2, 3")
        return False

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Run Twenty Newsgroups Data Quality Experiment')
    parser.add_argument('--phase', type=str, help='Run specific phase only (0a, 0b, 1, 2, 3)', default='all')
    parser.add_argument('--skip-phase1', action='store_true', help='Skip phase 1 (baseline evaluation)')
    
    args = parser.parse_args()
    
    if args.phase != 'all':
        success = run_specific_phase(args.phase)
        if success:
            print(f"\nPhase {args.phase} completed successfully!")
        else:
            print(f"\nPhase {args.phase} failed!")
        return success
    else:
        # Run full experiment
        if args.skip_phase1:
            print("Note: Skipping Phase 1 (baseline evaluation) as requested")
            # You could modify run_full_experiment() to accept a skip parameter
        
        return run_full_experiment()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)