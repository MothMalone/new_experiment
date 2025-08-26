import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from config import *

class DataPreprocessor:
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.scaler = StandardScaler()
        self.embedding_model = None

    # =============================================================================
    # OUTLIER DETECTION AND REMOVAL
    # =============================================================================

    def detect_outliers_lof(self, df, contamination=0.05):
        """Detect outliers using Local Outlier Factor"""
        try:
            tfidf_features = self.vectorizer.fit_transform(df['text'])
            
            lof = LocalOutlierFactor(contamination=contamination, n_jobs=-1)
            outlier_labels = lof.fit_predict(tfidf_features.toarray())
            
            outlier_indices = np.where(outlier_labels == -1)[0]
            
            print(f"LOF detected {len(outlier_indices)} outliers ({contamination*100}% contamination)")
            return outlier_indices
            
        except Exception as e:
            print(f"LOF outlier detection failed: {e}")
            return np.array([])
    
    def detect_outliers_isolation_forest(self, df, contamination=0.05):
        try:
            tfidf_features = self.vectorizer.fit_transform(df['text'])
            
            iso_forest = IsolationForest(contamination=contamination, random_state=RANDOM_SEED, n_jobs=-1)
            outlier_labels = iso_forest.fit_predict(tfidf_features.toarray())
            
            outlier_indices = np.where(outlier_labels == -1)[0]
            
            print(f"Isolation Forest detected {len(outlier_indices)} outliers ({contamination*100}% contamination)")
            return outlier_indices
            
        except Exception as e:
            print(f"Isolation Forest outlier detection failed: {e}")
            return np.array([])
    
    def detect_outliers_zscore(self, df, threshold=3):
        try:
            text_lengths = df['text'].str.len()
            z_scores = np.abs(stats.zscore(text_lengths))
            outlier_indices = np.where(z_scores > threshold)[0]
            
            print(f"Z-score detected {len(outlier_indices)} outliers (threshold={threshold})")
            return outlier_indices
            
        except Exception as e:
            print(f"Z-score outlier detection failed: {e}")
            return np.array([])
    
    def detect_outliers_iqr(self, df, multiplier=1.5):
        try:
            text_lengths = df['text'].str.len()
            Q1 = text_lengths.quantile(0.25)
            Q3 = text_lengths.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            outlier_mask = (text_lengths < lower_bound) | (text_lengths > upper_bound)
            outlier_indices = np.where(outlier_mask)[0]
            
            print(f"IQR detected {len(outlier_indices)} outliers (multiplier={multiplier})")
            return outlier_indices
            
        except Exception as e:
            print(f"IQR outlier detection failed: {e}")
            return np.array([])
    
    def remove_outliers(self, df, method='all'):
        outlier_methods = {
            'lof': lambda: self.detect_outliers_lof(df, PREPROCESSING_PARAMS['outlier_detection']['lof_contamination']),
            'isolation_forest': lambda: self.detect_outliers_isolation_forest(df, PREPROCESSING_PARAMS['outlier_detection']['isolation_forest_contamination']),
            'z_score': lambda: self.detect_outliers_zscore(df, PREPROCESSING_PARAMS['outlier_detection']['z_score_threshold']),
            'iqr': lambda: self.detect_outliers_iqr(df, PREPROCESSING_PARAMS['outlier_detection']['iqr_multiplier'])
        }
        
        all_outlier_indices = set()
        
        if method == 'all':
            methods_to_use = outlier_methods.keys()
        else:
            methods_to_use = [method] if method in outlier_methods else []
        
        for method_name in methods_to_use:
            outlier_indices = outlier_methods[method_name]()
            all_outlier_indices.update(outlier_indices)
        
        df_clean = df.drop(index=list(all_outlier_indices)).reset_index(drop=True)
        
        print(f"Removed {len(all_outlier_indices)} total outliers")
        print(f"Dataset shape: {df.shape} -> {df_clean.shape}")
        
        return df_clean
    
    # =============================================================================
    # DUPLICATE DETECTION AND REMOVAL
    # =============================================================================
    
    def detect_duplicates_tfidf(self, df, threshold=0.8):
        try:
            tfidf_matrix = self.vectorizer.fit_transform(df['text'])
            
            cos_sim_matrix = cosine_similarity(tfidf_matrix)
            
            duplicate_indices = set()
            n_samples = cos_sim_matrix.shape[0]
            
            for i in range(n_samples):
                for j in range(i+1, n_samples):
                    if cos_sim_matrix[i, j] > threshold:
                        # Keep the first occurrence, mark the second as duplicate
                        duplicate_indices.add(j)
            
            print(f"TF-IDF detected {len(duplicate_indices)} duplicates (threshold={threshold})")
            return list(duplicate_indices)
            
        except Exception as e:
            print(f"TF-IDF duplicate detection failed: {e}")
            return []
        
    def detect_duplicates_embeddings(self, df, threshold=0.99, model_name="all-MiniLM-L6-v2"):
        try:
            if self.embedding_model is None:
                print(f"Loading embedding model: {model_name}...")
                self.embedding_model = SentenceTransformer(model_name)
            
            embeddings = self.embedding_model.encode(df['text'].tolist(), convert_to_tensor=False, show_progress_bar=True)
            sim_matrix = cosine_similarity(embeddings)
            to_remove = set()
            n = sim_matrix.shape[0]
            for i in tqdm(range(n), desc="Checking for embedding duplicates"):
                for j in range(i + 1, n):
                    if sim_matrix[i, j] > threshold:
                        to_remove.add(j)
            return list(to_remove)
        except Exception as e:
            print(f"Embedding duplicate detection failed: {e}")
            return []
    
    def detect_duplicates_exact(self, df):
        duplicate_indices = []
        seen_texts = set()
        
        for idx, text in enumerate(df['text']):
            if text in seen_texts:
                duplicate_indices.append(idx)
            else:
                seen_texts.add(text)
        
        print(f"Exact duplicate detection found {len(duplicate_indices)} duplicates")
        return duplicate_indices
    
    def remove_duplicates(self, df, method='all'):
        duplicate_methods = {
            'exact': lambda: self.detect_duplicates_exact(df),
            'tfidf': lambda: self.detect_duplicates_tfidf(df, PREPROCESSING_PARAMS['duplicate_detection']['tfidf_threshold']),
            'embeddings': lambda: self.detect_duplicates_embeddings(df)
        }
        
        all_duplicate_indices = set()
        
        if method == 'all':
            methods_to_use = duplicate_methods.keys()
        else:
            methods_to_use = [method] if method in duplicate_methods else []
        
        for method_name in methods_to_use:
            duplicate_indices = duplicate_methods[method_name]()
            all_duplicate_indices.update(duplicate_indices)
        
        # Remove duplicates
        df_clean = df.drop(index=list(all_duplicate_indices)).reset_index(drop=True)
        
        print(f"Removed {len(all_duplicate_indices)} total duplicates")
        print(f"Dataset shape: {df.shape} -> {df_clean.shape}")
        
        return df_clean
    
    # =============================================================================
    # IMBALANCE HANDLING
    # =============================================================================
    
    def handle_imbalance_smote_not_majority(self, df):
        try:
            X = self.vectorizer.fit_transform(df['text'])
            y = df['label']
            
            label_counts = Counter(y)
            majority_class = label_counts.most_common(1)[0][0]
            majority_count = label_counts.most_common(1)[0][1]
            
            sampling_strategy = {}
            for label, count in label_counts.items():
                if label != majority_class:
                    sampling_strategy[label] = majority_count
            
            if not sampling_strategy:
                print("No minority classes found for SMOTE")
                return df
            
            smote = SMOTE(sampling_strategy=sampling_strategy, random_state=RANDOM_SEED)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            
            print(f"SMOTE (not majority): {X.shape} -> {X_resampled.shape}")
            
            return df
            
        except Exception as e:
            print(f"SMOTE (not majority) failed: {e}")
            return df
    
    def handle_imbalance_random_oversample(self, df):
        try:
            label_counts = Counter(df['label'])
            majority_count = max(label_counts.values())
            
            oversampled_dfs = []
            
            for label in label_counts.keys():
                label_df = df[df['label'] == label]
                current_count = len(label_df)
                
                if current_count < majority_count:
                    additional_samples = label_df.sample(
                        n=majority_count - current_count, 
                        replace=True, 
                        random_state=RANDOM_SEED
                    )
                    label_df = pd.concat([label_df, additional_samples], ignore_index=True)
                
                oversampled_dfs.append(label_df)
            
            df_resampled = pd.concat(oversampled_dfs, ignore_index=True)
            df_resampled = df_resampled.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
            
            print(f"Random Oversample: {df.shape} -> {df_resampled.shape}")
            return df_resampled
            
        except Exception as e:
            print(f"Random oversample failed: {e}")
            return df
    
    def handle_imbalance_undersample(self, df):
        try:
            label_counts = Counter(df['label'])
            minority_count = min(label_counts.values())
            
            undersampled_dfs = []
            
            for label in label_counts.keys():
                label_df = df[df['label'] == label]
                
                if len(label_df) > minority_count:
                    label_df = label_df.sample(n=minority_count, random_state=RANDOM_SEED)
                
                undersampled_dfs.append(label_df)
            
            df_resampled = pd.concat(undersampled_dfs, ignore_index=True)
            df_resampled = df_resampled.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
            
            print(f"Random Undersample: {df.shape} -> {df_resampled.shape}")
            return df_resampled
            
        except Exception as e:
            print(f"Random undersample failed: {e}")
            return df
    
    def easy_data_augmentation(self, df, aug_ratio=0.1):
        try:
            label_counts = Counter(df['label'])
            majority_count = max(label_counts.values())
            
            augmented_rows = []
            
            for label, count in label_counts.items():
                if count < majority_count:
                    label_df = df[df['label'] == label]
                    n_augment = int(len(label_df) * aug_ratio)
                    
                    if n_augment > 0:
                        sampled = label_df.sample(n=n_augment, replace=True, random_state=RANDOM_SEED)
                        # Simple augmentation: add "augmented: " prefix
                        augmented = sampled.copy()
                        augmented['text'] = "augmented: " + augmented['text']
                        augmented_rows.append(augmented)
            
            if augmented_rows:
                df_augmented = pd.concat([df] + augmented_rows, ignore_index=True)
                df_augmented = df_augmented.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
                print(f"Easy Data Augmentation: {df.shape} -> {df_augmented.shape}")
                return df_augmented
            else:
                print("No augmentation needed")
                return df
                
        except Exception as e:
            print(f"Easy data augmentation failed: {e}")
            return df

def preprocess_dataset(dataset_name, preprocessor):
    """Preprocess a specific dataset based on its characteristics"""
    print(f"\n{'='*50}")
    print(f"PREPROCESSING: {dataset_name}")
    print(f"{'='*50}")
    
    df = pd.read_csv(os.path.join(ARTIFICIAL_DATA_DIR, f"{dataset_name}.csv"))
    print(f"Original shape: {df.shape}")

    df['text'] = df['text'].fillna('')
    
    preprocessed_datasets = {}
    
    if 'imbalance' in dataset_name:
        methods = {
            'smote_not_majority': preprocessor.handle_imbalance_smote_not_majority,
            'random_oversample': preprocessor.handle_imbalance_random_oversample,
            'undersample': preprocessor.handle_imbalance_undersample,
            'easy_data_aug': preprocessor.easy_data_augmentation
        }
        
        for method_name, method_func in methods.items():
            print(f"\nApplying {method_name}...")
            df_processed = method_func(df.copy())
            preprocessed_datasets[f"{dataset_name}_{method_name}"] = df_processed
    
    elif 'outlier' in dataset_name:
        methods = ['lof', 'isolation_forest', 'z_score', 'iqr']
        
        for method in methods:
            print(f"\nApplying {method}...")
            df_processed = preprocessor.remove_outliers(df.copy(), method=method)
            preprocessed_datasets[f"{dataset_name}_{method}"] = df_processed
    
    elif 'duplicate' in dataset_name:
        methods = ['exact', 'tfidf', 'embeddings']
        
        for method in methods:
            print(f"\nApplying {method}...")
            df_processed = preprocessor.remove_duplicates(df.copy(), method=method)
            preprocessed_datasets[f"{dataset_name}_{method}"] = df_processed
    
    return preprocessed_datasets

def save_preprocessed_datasets(preprocessed_datasets):
    for dataset_name, df in preprocessed_datasets.items():
        filepath = os.path.join(PREPROCESSED_ARTIFICIAL_DIR, f"{dataset_name}.csv")
        df.to_csv(filepath, index=False)
        print(f"Saved {dataset_name}.csv")

def create_preprocessing_summary(all_preprocessed):
    summary = {}
    
    for dataset_name, datasets in all_preprocessed.items():
        summary[dataset_name] = {}
        
        original_df = pd.read_csv(os.path.join(ARTIFICIAL_DATA_DIR, f"{dataset_name}.csv"))
        original_shape = original_df.shape
        
        summary[dataset_name]['original'] = {
            'shape': original_shape,
            'label_distribution': original_df['label'].value_counts().to_dict()
        }
        
        for method_name, processed_df in datasets.items():
            summary[dataset_name][method_name.replace(f"{dataset_name}_", "")] = {
                'shape': processed_df.shape,
                'label_distribution': processed_df['label'].value_counts().to_dict(),
                'shape_change': (processed_df.shape[0] - original_shape[0], 
                               processed_df.shape[1] - original_shape[1])
            }
    
    import json
    summary_path = os.path.join(RESULTS_DIR, "preprocessing_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Preprocessing summary saved to {summary_path}")
    return summary

def print_preprocessing_summary(summary):
    print("\n" + "="*50)
    print("PREPROCESSING SUMMARY")
    print("="*50)
    
    for dataset_name, methods in summary.items():
        print(f"\n{dataset_name.upper()}:")
        print("-" * len(dataset_name))
        
        original = methods['original']
        print(f"Original shape: {original['shape']}")
        
        for method_name, results in methods.items():
            if method_name == 'original':
                continue
                
            shape_change = results['shape_change']
            change_str = f"({shape_change[0]:+d}, {shape_change[1]:+d})"
            print(f"  {method_name:<20}: {results['shape']} {change_str}")

def main():
    print("="*50)
    print("PHASE 2: DATA PREPROCESSING")
    print("="*50)
    
    setup_directories()
    
    preprocessor = DataPreprocessor()
    
    artificial_datasets = [
        "imbalance_minority",
        "imbalance_gradual",
        "outlier_major", 
        "outlier_class0",
        "duplicate_semantic",
        "duplicate_near"
    ]
    
    all_preprocessed = {}
    
    for dataset_name in artificial_datasets:
        try:
            preprocessed_datasets = preprocess_dataset(dataset_name, preprocessor)
            all_preprocessed[dataset_name] = preprocessed_datasets
            
            save_preprocessed_datasets(preprocessed_datasets)
            
        except FileNotFoundError:
            print(f"Dataset {dataset_name}.csv not found in {ARTIFICIAL_DATA_DIR}")
            continue
        except Exception as e:
            print(f"Error preprocessing {dataset_name}: {e}")
            continue
    
    if all_preprocessed:
        summary = create_preprocessing_summary(all_preprocessed)
        print_preprocessing_summary(summary)
        
        total_datasets = sum(len(datasets) for datasets in all_preprocessed.values())
        print(f"\nTotal preprocessed datasets created: {total_datasets}")
        
    else:
        print("No datasets were preprocessed successfully.")
    
    print("\nPhase 2 preprocessing completed!")
    return all_preprocessed

if __name__ == "__main__":
    main()