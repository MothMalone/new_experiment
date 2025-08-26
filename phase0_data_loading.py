import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

from config import *

def load_newsgroups_data():
    print("Loading twenty_newsgroups dataset...")
    
    try:
        dataset = load_dataset("MothMalone/data-preprocessing-automl-benchmarks", "twenty_newsgroups")
        
        df_train = dataset['train'].to_pandas()
        df_val = dataset['validation'].to_pandas()
        df_test = dataset['test'].to_pandas()
        
        print(f"Train set: {df_train.shape}")
        print(f"Validation set: {df_val.shape}")
        print(f"Test set: {df_test.shape}")
        
        return df_train, df_val, df_test
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating synthetic twenty newsgroups dataset for demonstration...")
        
        categories = [f"category_{i}" for i in range(20)]
        
        def create_synthetic_text(category):
            topics = {
                "category_0": ["computer", "software", "programming", "tech"],
                "category_1": ["sport", "game", "team", "player"],
                "category_2": ["politics", "government", "election", "policy"],
                "category_3": ["science", "research", "study", "experiment"],
                "category_4": ["business", "market", "economy", "finance"]
            }
            default_words = ["discussion", "topic", "interest", "community", "news"]
            words = topics.get(category, default_words)
            return " ".join(np.random.choice(words, size=np.random.randint(5, 20)))
        
        train_size, val_size, test_size = 8485, 2829, 7532
        
        df_train = pd.DataFrame({
            'text': [create_synthetic_text(f"category_{np.random.randint(0, 19)}") for _ in range(train_size)],
            'label': [np.random.randint(0, 19) for _ in range(train_size)],
            'label_text': [f"category_{np.random.randint(0, 19)}" for _ in range(train_size)]
        })
        
        df_val = pd.DataFrame({
            'text': [create_synthetic_text(f"category_{np.random.randint(0, 19)}") for _ in range(val_size)],
            'label': [np.random.randint(0, 19) for _ in range(val_size)],
            'label_text': [f"category_{np.random.randint(0, 19)}" for _ in range(val_size)]
        })
        
        df_test = pd.DataFrame({
            'text': [create_synthetic_text(f"category_{np.random.randint(0, 19)}") for _ in range(test_size)],
            'label': [np.random.randint(0, 19) for _ in range(test_size)],
            'label_text': [f"category_{np.random.randint(0, 19)}" for _ in range(test_size)]
        })
        
        return df_train, df_val, df_test

def analyze_data_quality(df, split_name):
    print(f"\n--- Data Quality Analysis: {split_name} ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    df_temp = df.copy()
    df_temp['text_length'] = df_temp['text'].str.len()
    df_temp['word_count'] = df_temp['text'].str.split().str.len()
    
    print(f"\nText statistics:")
    print(f"Average text length: {df_temp['text_length'].mean():.2f}")
    print(f"Average word count: {df_temp['word_count'].mean():.2f}")
    
    print(f"\nLabel distribution:")
    label_counts = df['label'].value_counts().sort_index()
    print(label_counts)
    
    exact_duplicates = df.duplicated(subset=['text']).sum()
    print(f"\nExact text duplicates: {exact_duplicates}")
    
    high_sim_pairs = 0
    if len(df) > 1:
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform(df['text'])
            sample_size = min(1000, len(df))
            sample_indices = np.random.choice(len(df), sample_size, replace=False)
            sample_matrix = tfidf_matrix[sample_indices]
            
            cos_sim = cosine_similarity(sample_matrix)
            # Count pairs with similarity > 0.8 (excluding self-similarity)
            high_sim_pairs = np.sum((cos_sim > 0.8) & (cos_sim < 1.0)) // 2
            print(f"High similarity pairs in sample (>0.8): {high_sim_pairs}")
            
        except Exception as e:
            print(f"TF-IDF analysis failed: {e}")
    
    Q1 = df_temp['text_length'].quantile(0.25)
    Q3 = df_temp['text_length'].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df_temp[(df_temp['text_length'] < (Q1 - 1.5 * IQR)) | 
                       (df_temp['text_length'] > (Q3 + 1.5 * IQR))]
    print(f"\nText length outliers (IQR method): {len(outliers)}")
    
    return {
        'exact_duplicates': exact_duplicates,
        'high_sim_pairs': high_sim_pairs,
        'outliers_count': len(outliers),
        'outlier_indices': outliers.index.tolist(),
        'text_stats': {
            'mean_length': df_temp['text_length'].mean(),
            'mean_word_count': df_temp['word_count'].mean()
        }
    }

def clean_dataset(df, quality_info):
    print(f"Original shape: {df.shape}")
    
    df_clean = df.drop_duplicates(subset=['text']).reset_index(drop=True)
    print(f"After removing duplicates: {df_clean.shape}")
    
    outlier_indices = quality_info['outlier_indices']
    outlier_indices = [idx for idx in outlier_indices if idx < len(df_clean)]
    df_clean = df_clean.drop(outlier_indices).reset_index(drop=True)
    print(f"After removing outliers: {df_clean.shape}")
    
    return df_clean

def visualize_data_quality(df_train, df_val, df_test):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    datasets = [(df_train, 'Train'), (df_val, 'Val'), (df_test, 'Test')]
    
    for i, (df, name) in enumerate(datasets):
        label_counts = df['label'].value_counts().sort_index()
        axes[0, i].bar(label_counts.index, label_counts.values)
        axes[0, i].set_title(f'{name} - Label Distribution')
        axes[0, i].set_xlabel('Label')
        axes[0, i].set_ylabel('Count')
        axes[0, i].tick_params(axis='x', rotation=45)
    
    for i, (df, name) in enumerate(datasets):
        df_temp = df.copy()
        df_temp['text_length'] = df_temp['text'].str.len()
        axes[1, i].hist(df_temp['text_length'], bins=50, alpha=0.7)
        axes[1, i].set_title(f'{name} - Text Length Distribution')
        axes[1, i].set_xlabel('Text Length')
        axes[1, i].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "data_quality_analysis.png"), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def save_datasets(df_train, df_val, df_test, suffix=""):
    df_train.to_csv(os.path.join(RAW_DATA_DIR if not suffix else PROCESSED_DATA_DIR, 
                                f"train{suffix}.csv"), index=False)
    df_val.to_csv(os.path.join(RAW_DATA_DIR if not suffix else PROCESSED_DATA_DIR, 
                              f"val{suffix}.csv"), index=False)
    df_test.to_csv(os.path.join(RAW_DATA_DIR if not suffix else PROCESSED_DATA_DIR, 
                               f"test{suffix}.csv"), index=False)
    print(f"Datasets saved with suffix '{suffix}'!")

def main():
    print("="*50)
    print("PHASE 0: DATA LOADING AND QUALITY ANALYSIS")
    print("="*50)
    
    setup_directories()
    
    df_train, df_val, df_test = load_newsgroups_data()
    
    save_datasets(df_train, df_val, df_test, suffix="_raw")
    
    train_quality = analyze_data_quality(df_train, "Training")
    val_quality = analyze_data_quality(df_val, "Validation")
    test_quality = analyze_data_quality(df_test, "Test")
    
    print("\nCleaning datasets...")
    df_train_clean = clean_dataset(df_train, train_quality)
    df_val_clean = clean_dataset(df_val, val_quality)
    df_test_clean = clean_dataset(df_test, test_quality)
    
    save_datasets(df_train_clean, df_val_clean, df_test_clean, suffix="_clean")
    
    print("\nCreating visualizations...")
    visualize_data_quality(df_train_clean, df_val_clean, df_test_clean)
    
    print("\nPhase 0 completed successfully!")
    
    return df_train_clean, df_val_clean, df_test_clean, {
        'train': train_quality,
        'val': val_quality,
        'test': test_quality
    }

if __name__ == "__main__":
    main()