
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import warnings
import shutil
warnings.filterwarnings('ignore')

from autogluon.tabular import TabularDataset, TabularPredictor
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import *

class AutoGluonEvaluator:
    def __init__(self, config=None):
        self.config = config or AUTOGLUON_CONFIG
        self.results = {}
    
    def prepare_data(self, df_train, df_val, df_test):
        train_data = TabularDataset(df_train)
        val_data = TabularDataset(df_val) if df_val is not None else None
        test_data = TabularDataset(df_test)
        
        return train_data, val_data, test_data
    
    def train_predictor(self, train_data, val_data, dataset_name, label_column='label'):
        print(f"\nTraining AutoGluon on {dataset_name}...")
        print(f"Training data shape: {train_data.shape}")
        
        predictor_path = os.path.join(RESULTS_DIR, f"ag_models_{dataset_name}")

        if os.path.exists(predictor_path):
            print(f"Warning: Deleting existing predictor path to ensure a fresh start: {predictor_path}")
            shutil.rmtree(predictor_path)
        
        try:
            predictor = TabularPredictor(
                label=label_column,
                path=predictor_path,
                problem_type=self.config['autogluon']['problem_type'],
                eval_metric=self.config['autogluon']['eval_metric'],
                verbosity=self.config['autogluon']['verbosity']
            )
            
            fit_args = {
                'train_data': train_data,
                'time_limit': self.config['autogluon']['time_limit'],
                'presets': self.config['autogluon']['presets'],
                'included_model_types': self.config['autogluon']['included_model_types'],
                'hyperparameter_tune_kwargs': self.config['autogluon']['hyperparameter_tune_kwargs'],
                'ag_args_fit': self.config['autogluon']['ag_args_fit']
            }
            # Turn off class weights
            # fit_args['ag_args_fit'] = {'auto_class_weights': False}
            
            if val_data is not None:
                fit_args['tuning_data'] = val_data
                fit_args['use_bag_holdout'] = True
            
            predictor.fit(**fit_args)
            
            print(f"Training completed for {dataset_name}")
            return predictor
            
        except Exception as e:
            print(f"Error training predictor for {dataset_name}: {e}")
            return None
    
    def evaluate_predictor(self, predictor, test_data, dataset_name):
        if predictor is None:
            return None
        
        try:
            predictions = predictor.predict(test_data)
            
            y_true = test_data['label']
            y_pred = predictions
            
            accuracy = accuracy_score(y_true, y_pred)
            f1_macro = f1_score(y_true, y_pred, average='macro')
            f1_weighted = f1_score(y_true, y_pred, average='weighted')
            
            leaderboard = predictor.leaderboard(test_data, silent=True)
            best_model = leaderboard.iloc[0]['model'] if len(leaderboard) > 0 else "Unknown"
            
            results = {
                'dataset': dataset_name,
                'accuracy': float(accuracy),
                'f1_macro': float(f1_macro),
                'f1_weighted': float(f1_weighted),
                'best_model': best_model,
                'num_models': len(leaderboard),
                'training_time': getattr(predictor, 'fit_time', 'Unknown'),
                'leaderboard': leaderboard.to_dict('records') if len(leaderboard) > 0 else []
            }
            
            print(f"\nResults for {dataset_name}:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1 Macro: {f1_macro:.4f}")
            print(f"F1 Weighted: {f1_weighted:.4f}")
            print(f"Best Model: {best_model}")
            
            return results
            
        except Exception as e:
            print(f"Error evaluating predictor for {dataset_name}: {e}")
            return None
    
    def run_evaluation(self, df_train, df_val, df_test, dataset_name):
        """Run complete evaluation pipeline"""
        # Prepare data
        train_data, val_data, test_data = self.prepare_data(df_train, df_val, df_test)
        
        predictor = self.train_predictor(train_data, val_data, dataset_name)
        
        results = self.evaluate_predictor(predictor, test_data, dataset_name)
        
        if results:
            self.results[dataset_name] = results
        
        return results

def load_dataset(dataset_name, data_dir=PROCESSED_DATA_DIR):
    if dataset_name == "processed":
        # Load original processed data
        df_train = pd.read_csv(os.path.join(data_dir, "train_clean.csv"))
        df_val = pd.read_csv(os.path.join(data_dir, "val_clean.csv"))
        df_test = pd.read_csv(os.path.join(data_dir, "test_clean.csv"))
    else:
        # Load artificial dataset (use same test/val as original)
        df_train = pd.read_csv(os.path.join(ARTIFICIAL_DATA_DIR, f"{dataset_name}.csv"))
        df_val = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"))
        df_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"))
    
    return df_train, df_val, df_test

def save_results(results, filename="phase1_results.json"):
    results_path = os.path.join(RESULTS_DIR, filename)
    
    results['timestamp'] = datetime.now().isoformat()
    results['config'] = AUTOGLUON_CONFIG
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {results_path}")

def main():
    print("="*50)
    print("PHASE 1: AUTOGLUON BASELINE EVALUATION")
    print("="*50)
    
    setup_directories()
    
    evaluator = AutoGluonEvaluator()
    
    datasets_to_evaluate = [
        # "imbalance_minority",
        # "imbalance_gradual", 
        # "duplicate_semantic",
        # "duplicate_near",
        # "outlier_class0",
        "outlier_major",
        # "processed" 
    ]
    
    all_results = {}
    
    for dataset_name in datasets_to_evaluate:
        print(f"\n{'='*30}")
        print(f"Evaluating: {dataset_name}")
        print(f"{'='*30}")
        
        try:
            df_train, df_val, df_test = load_dataset(dataset_name)
            
            print(f"Train shape: {df_train.shape}")
            print(f"Val shape: {df_val.shape}")
            print(f"Test shape: {df_test.shape}")
            
            results = evaluator.run_evaluation(df_train, df_val, df_test, dataset_name)
            
            if results:
                all_results[dataset_name] = results
            
        except FileNotFoundError as e:
            print(f"Dataset {dataset_name} not found: {e}")
            continue
        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            continue
    
    save_results(all_results)
    
    print("\n" + "="*50)
    print("PHASE 1 SUMMARY")
    print("="*50)
    
    if all_results:
        print("\nDataset Performance Summary:")
        print("-" * 80)
        print(f"{'Dataset':<20} {'Accuracy':<10} {'F1 Macro':<10} {'F1 Weighted':<12} {'Best Model':<15}")
        print("-" * 80)
        
        for dataset_name, results in all_results.items():
            print(f"{dataset_name:<20} {results['accuracy']:<10.4f} {results['f1_macro']:<10.4f} "
                  f"{results['f1_weighted']:<12.4f} {results['best_model']:<15}")
        
        sorted_results = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
        
        print(f"\nBest performing dataset: {sorted_results[0][0]} (Accuracy: {sorted_results[0][1]['accuracy']:.4f})")
        print(f"Worst performing dataset: {sorted_results[-1][0]} (Accuracy: {sorted_results[-1][1]['accuracy']:.4f})")
        
    else:
        print("No results to display. Check for errors above.")
    
    print("\nPhase 1 evaluation completed!")
    
    return all_results

if __name__ == "__main__":
    main()