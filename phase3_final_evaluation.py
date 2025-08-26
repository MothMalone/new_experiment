import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')



from autogluon.tabular import TabularDataset, TabularPredictor
from sklearn.metrics import accuracy_score, f1_score

from config import *

MODELS_DIR = os.path.join(BASE_DIR, "after_preprocess_results")

class FinalEvaluator:

    def __init__(self, config=None):
        self.config = config or AUTOGLUON_CONFIG
        self.results = {}
        self.comparison_results = {}

    def load_preprocessed_dataset(self, dataset_name):
        df_train = pd.read_csv(os.path.join(PREPROCESSED_ARTIFICIAL_DIR, f"{dataset_name}.csv"))
        
        df_val = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "val_clean.csv"))
        df_test = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "test_clean.csv"))
        
        for df in [df_train, df_val, df_test]:
            if 'text' in df.columns:
                df['text'] = df['text'].fillna('')

        return df_train, df_val, df_test

    def train_and_evaluate(self, df_train, df_val, df_test, dataset_name):
        print(f"\nEvaluating: {dataset_name}")
        print(f"Train shape: {df_train.shape}")
        
        try:
            train_data = TabularDataset(df_train)
            val_data = TabularDataset(df_val) if df_val is not None else None
            test_data = TabularDataset(df_test)
            
            predictor_path = os.path.join(MODELS_DIR , f"ag_final_{dataset_name}")
            
            predictor = TabularPredictor(
                label='label',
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

            #Turn off class weights
            # fit_args['ag_args_fit'] = {'auto_class_weights': False}

            
            if val_data is not None:
                fit_args['tuning_data'] = val_data
            
            fit_args['dynamic_stacking'] = False
            fit_args['num_stack_levels'] = 1
            fit_args['use_bag_holdout'] = True 
            predictor.fit(**fit_args)

            
            
            predictions = predictor.predict(test_data)
            y_true = test_data['label']
            y_pred = predictions
            
            accuracy = accuracy_score(y_true, y_pred)
            f1_macro = f1_score(y_true, y_pred, average='macro')
            f1_weighted = f1_score(y_true, y_pred, average='weighted')
            
            leaderboard = predictor.leaderboard(test_data, silent=True)
            best_model = leaderboard.iloc[0]['model'] if not leaderboard.empty else "Unknown"
            
            results = {
                'dataset': dataset_name,
                'accuracy': float(accuracy),
                'f1_macro': float(f1_macro),
                'f1_weighted': float(f1_weighted),
                'best_model': best_model,
                'num_models': len(leaderboard),
                'train_samples': len(df_train)
            }
            
            print(f"Results - Accuracy: {accuracy:.4f}, F1 Macro: {f1_macro:.4f}")
            
            return results
            
        except Exception as e:
            print(f"Error evaluating {dataset_name}: {e}")
            return None

    def run_all_evaluations(self):
        preprocessed_files = sorted([f for f in os.listdir(PREPROCESSED_ARTIFICIAL_DIR) if f.endswith('.csv')])
        
        print(f"Found {len(preprocessed_files)} preprocessed datasets to evaluate.")
        
        for filename in preprocessed_files:
            dataset_name = filename.replace('.csv', '')
            
            try:
                df_train, df_val, df_test = self.load_preprocessed_dataset(dataset_name)
                result = self.train_and_evaluate(df_train, df_val, df_test, dataset_name)
                
                if result:
                    self.results[dataset_name] = result
                    
            except Exception as e:
                print(f"Fatal error processing {dataset_name}: {e}")
                continue
        
        return self.results

    def compare_with_baseline(self, baseline_results_file="phase1_results.json"):
        baseline_path = os.path.join(MODELS_DIR , baseline_results_file)
        
        try:
            with open(baseline_path, 'r') as f:
                baseline_data = json.load(f)['original_results']
        except (FileNotFoundError, KeyError) as e:
            print(f"Could not load baseline results from {baseline_path}: {e}")
            return {}

        for dataset_name, current_result in self.results.items():
            base_dataset = '_'.join(dataset_name.split('_')[:2])
            
            if base_dataset in baseline_data:
                baseline = baseline_data[base_dataset]
                
                improvement = {
                    'dataset': dataset_name,
                    'base_dataset': base_dataset,
                    'preprocessing_method': dataset_name.replace(f"{base_dataset}_", ""),
                    'baseline_accuracy': baseline.get('accuracy', 0),
                    'current_accuracy': current_result['accuracy'],
                    'accuracy_improvement': current_result['accuracy'] - baseline.get('accuracy', 0),
                    'baseline_f1_macro': baseline.get('f1_macro', 0),
                    'current_f1_macro': current_result['f1_macro'],
                    'f1_macro_improvement': current_result['f1_macro'] - baseline.get('f1_macro', 0),
                }
                self.comparison_results[dataset_name] = improvement
        
        return self.comparison_results

    def save_results(self, filename="phase3_final_results.json"):
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'final_results': self.results,
            'comparison_with_baseline': self.comparison_results
        }
        
        results_path = os.path.join(MODELS_DIR, filename)
        with open(results_path, 'w') as f:
            json.dump(results_data, f, indent=4)
        
        print(f"\nFinal results saved to {results_path}")

    def create_comparison_visualizations(self):
        if not self.comparison_results:
            print("No comparison results available for visualization.")
            return

        comparison_df = pd.DataFrame(list(self.comparison_results.values()))
        if comparison_df.empty:
            print("Comparison DataFrame is empty, skipping visualization.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle('Impact of Preprocessing on Model Performance', fontsize=18, weight='bold')

        sns.scatterplot(data=comparison_df, x='baseline_accuracy', y='current_accuracy', hue='base_dataset', style='base_dataset', s=100, ax=axes[0, 0])
        min_val = min(comparison_df['baseline_accuracy'].min(), comparison_df['current_accuracy'].min()) - 0.01
        max_val = max(comparison_df['baseline_accuracy'].max(), comparison_df['current_accuracy'].max()) + 0.01
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='No Change')
        axes[0, 0].set_xlabel('Baseline Accuracy', fontsize=12)
        axes[0, 0].set_ylabel('Preprocessed Accuracy', fontsize=12)
        axes[0, 0].set_title('Accuracy Comparison', fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend(title='Dataset Type')

        sns.barplot(data=comparison_df, x='preprocessing_method', y='accuracy_improvement', ax=axes[0, 1], palette='viridis')
        axes[0, 1].set_xlabel('Preprocessing Method', fontsize=12)
        axes[0, 1].set_ylabel('Mean Accuracy Improvement', fontsize=12)
        axes[0, 1].set_title('Average Accuracy Improvement by Method', fontsize=14)
        axes[0, 1].axhline(0, color='r', linestyle='--')
        axes[0, 1].tick_params(axis='x', rotation=45, ha='right')
        axes[0, 1].grid(axis='y', alpha=0.3)

        sns.barplot(data=comparison_df, x='preprocessing_method', y='f1_macro_improvement', ax=axes[1, 0], palette='plasma')
        axes[1, 0].set_xlabel('Preprocessing Method', fontsize=12)
        axes[1, 0].set_ylabel('Mean F1 Macro Improvement', fontsize=12)
        axes[1, 0].set_title('Average F1 Macro Improvement by Method', fontsize=14)
        axes[1, 0].axhline(0, color='r', linestyle='--')
        axes[1, 0].tick_params(axis='x', rotation=45, ha='right')
        axes[1, 0].grid(axis='y', alpha=0.3)

        results_df = pd.DataFrame(list(self.results.values()))
        results_df['base_dataset'] = results_df['dataset'].apply(lambda x: '_'.join(x.split('_')[:2]))
        sns.countplot(data=results_df, x='base_dataset', hue='best_model', ax=axes[1, 1], palette='magma')
        axes[1, 1].set_xlabel('Base Dataset Type', fontsize=12)
        axes[1, 1].set_ylabel('Count of Best Models', fontsize=12)
        axes[1, 1].set_title('Distribution of Best Models Chosen by AutoGluon', fontsize=14)
        axes[1, 1].tick_params(axis='x', rotation=45, ha='right')
        axes[1, 1].legend(title='Model Type', bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        plot_path = os.path.join(PLOTS_DIR, "phase3_comparison_summary.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Visualizations saved to {plot_path}")
        plt.show()

def main():
    print("=" * 60)
    print("PHASE 3: FINAL MODEL EVALUATION")
    print("=" * 60)
    
    start_time = datetime.now()
    
    setup_directories()
    
    evaluator = FinalEvaluator()
    evaluator.run_all_evaluations()
    evaluator.compare_with_baseline()
    evaluator.save_results()
    evaluator.create_comparison_visualizations()
    
    end_time = datetime.now()
    print(f"\nPhase 3 completed in {end_time - start_time}")
    print("=" * 60)

if __name__ == "__main__":
    main()