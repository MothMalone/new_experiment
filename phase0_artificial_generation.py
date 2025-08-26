import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import re
import os
from collections import Counter
import nltk
from nltk.corpus import wordnet
from transformers import MarianMTModel, MarianTokenizer
import torch
import warnings
from tqdm import tqdm
warnings.filterwarnings('ignore')

from config import *

try:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    print("Warning: NLTK data download failed")

class ArtificialDatasetGenerator:    
    def __init__(self):
        self.setup_translation_models()
    
    def setup_translation_models(self):
        print("Initializing translation models...")
        try:
            self.tokenizer_en_fr = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-en-fr')
            self.model_en_fr = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-en-fr')
            self.tokenizer_fr_en = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-fr-en')
            self.model_fr_en = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-fr-en')
            print("Translation models loaded successfully!")
            self.translation_available = True
        except Exception as e:
            print(f"Failed to load translation models: {e}")
            print("Using fallback method for semantic duplicates...")
            self.translation_available = False
    
    def backtranslate_batch(self, texts, batch_size=8):
        if not self.translation_available:
            return ["paraphrased: " + text for text in texts]
        
        results = []
        pbar = tqdm(range(0, len(texts), batch_size), 
                   desc="Backtranslating texts", 
                   unit="batch")
        
        for i in pbar:
            batch = texts[i:i+batch_size]
            try:
                inputs = self.tokenizer_en_fr(batch, return_tensors="pt", padding=True, 
                                            truncation=True, max_length=512)
                translated = self.model_en_fr.generate(**inputs, max_length=512)
                french_texts = [self.tokenizer_en_fr.decode(t, skip_special_tokens=True) 
                              for t in translated]
                
                inputs = self.tokenizer_fr_en(french_texts, return_tensors="pt", padding=True, 
                                            truncation=True, max_length=512)
                back_translated = self.model_fr_en.generate(**inputs, max_length=512)
                english_texts = [self.tokenizer_fr_en.decode(t, skip_special_tokens=True) 
                               for t in back_translated]
                
                results.extend(english_texts)
                
                pbar.set_postfix({
                    'processed': len(results), 
                    'total': len(texts)
                })
                
            except Exception as e:
                print(f"Backtranslation error: {e}")
                results.extend(batch)  
        
        return results
    
    def get_synonyms(self, word):
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
        return list(synonyms)
    
    def synonym_replace(self, text, n=1):
        words = text.split()
        new_words = words.copy()
        random_word_list = list(set([word for word in words if word.isalpha()]))
        random.shuffle(random_word_list)
        
        num_replaced = 0
        for random_word in random_word_list:
            synonyms = self.get_synonyms(random_word)
            if len(synonyms) >= 1:
                synonym = random.choice(synonyms)
                new_words = [synonym if word == random_word else word for word in new_words]
                num_replaced += 1
            if num_replaced >= n:
                break
        
        return ' '.join(new_words)
    
    # =============================================================================
    # IMBALANCE GENERATION
    # =============================================================================
    
    def create_imbalance_minority(self, df, minority_classes=5, target_ratio=0.1):
        """Create dataset with minority classes having only target_ratio of samples"""
        df_copy = df.copy()
        unique_labels = df_copy['label'].unique()
        minority_labels = np.random.choice(unique_labels, size=minority_classes, replace=False)
        
        result_dfs = []
        
        pbar = tqdm(unique_labels, desc="Processing labels for minority imbalance")
        
        for label in pbar:
            label_data = df_copy[df_copy['label'] == label]
            
            if label in minority_labels:
                n_keep = int(len(label_data) * target_ratio)
                n_keep = max(1, n_keep)  # Keep at least 1 sample
                label_data = label_data.sample(n=n_keep, random_state=RANDOM_SEED)
                pbar.set_postfix({'current_label': label, 'samples_kept': n_keep})
            else:
                pbar.set_postfix({'current_label': label, 'samples_kept': len(label_data)})
            
            result_dfs.append(label_data)
        
        result_df = pd.concat(result_dfs, ignore_index=True)
        result_df = result_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        
        print(f"Original shape: {df.shape} -> Minority imbalance shape: {result_df.shape}")
        print(f"Minority classes: {minority_labels}")
        
        return result_df
    
    def create_imbalance_gradual(self, df, decrease_rate=0.03):
        """Create dataset with gradually decreasing samples at decrease_rate"""
        df_copy = df.copy()
        unique_labels = sorted(df_copy['label'].unique())
        
        result_dfs = []
        
        pbar = tqdm(enumerate(unique_labels), 
                   total=len(unique_labels),
                   desc="Creating gradual imbalance")
        
        for i, label in pbar:
            label_data = df_copy[df_copy['label'] == label]
            
            reduction_factor = 1 - (i * decrease_rate)
            reduction_factor = max(0.1, reduction_factor)  # Minimum 10% samples
            
            n_keep = int(len(label_data) * reduction_factor)
            n_keep = max(1, n_keep)  # Keep at least 1 sample
            
            if n_keep < len(label_data):
                label_data = label_data.sample(n=n_keep, random_state=RANDOM_SEED)
            
            pbar.set_postfix({
                'label': label, 
                'reduction_factor': f"{reduction_factor:.2f}",
                'samples_kept': n_keep
            })
            
            result_dfs.append(label_data)
        
        result_df = pd.concat(result_dfs, ignore_index=True)
        result_df = result_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        
        print(f"Original shape: {df.shape} -> Gradual imbalance shape: {result_df.shape}")
        
        return result_df
    
    # =============================================================================
    # OUTLIER GENERATION
    # =============================================================================
    
    def add_gaussian_noise_outliers_major(self, df, major_classes=5, outlier_ratio=0.2):
        """Add Gaussian noise to major classes to create outliers"""
        df_copy = df.copy()
        
        label_counts = df_copy['label'].value_counts()
        major_labels = label_counts.head(major_classes).index.tolist()
        
        total_outliers = 0
        
        pbar = tqdm(major_labels, desc="Adding outliers to major classes")
        
        for label in pbar:
            label_mask = df_copy['label'] == label
            label_data = df_copy[label_mask]
            
            n_outliers = int(len(label_data) * outlier_ratio)
            outlier_indices = np.random.choice(label_data.index, size=n_outliers, replace=False)
            
            # Add noise to text by duplicating random words
            for idx in tqdm(outlier_indices, desc=f"Processing outliers for label {label}", leave=False):
                original_text = df_copy.loc[idx, 'text']
                words = original_text.split()
                if len(words) > 0:
                    # Add random noise by repeating random words
                    noise_words = np.random.choice(words, size=min(5, len(words)), replace=True)
                    noisy_text = original_text + " " + " ".join(noise_words)
                    df_copy.loc[idx, 'text'] = noisy_text
                    total_outliers += 1
            
            pbar.set_postfix({'outliers_added': n_outliers})
        
        print(f"Added {total_outliers} outliers to major classes: {major_labels}")
        
        return df_copy
    
    def add_gaussian_noise_outliers_class0(self, df, outlier_ratio=0.2):
        """Add Gaussian noise to class 0 to create outliers"""
        df_copy = df.copy()
        
        class0_mask = df_copy['label'] == 0
        class0_data = df_copy[class0_mask]
        
        if len(class0_data) == 0:
            print("No class 0 data found, skipping outlier generation")
            return df_copy
        
        n_outliers = int(len(class0_data) * outlier_ratio)
        outlier_indices = np.random.choice(class0_data.index, size=n_outliers, replace=False)
        
        pbar = tqdm(outlier_indices, desc="Adding outliers to class 0")
        
        for idx in pbar:
            original_text = df_copy.loc[idx, 'text']
            words = original_text.split()
            if len(words) > 0:
                noise_words = np.random.choice(words, size=min(3, len(words)), replace=True)
                random_chars = ''.join(np.random.choice(list('abcdefghijklmnopqrstuvwxyz'), size=5))
                noisy_text = original_text + " " + " ".join(noise_words) + " " + random_chars
                df_copy.loc[idx, 'text'] = noisy_text
        
        print(f"Added {n_outliers} outliers to class 0")
        
        return df_copy
    
    # =============================================================================
    # DUPLICATE GENERATION
    # =============================================================================
    
    def generate_duplicates(self, df, config):
        """
        Generate duplicates in different forms for text datasets.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset with at least 'text' and 'label' columns
        config : dict
            Dictionary specifying which duplicate types to add
            Example: {"exact": 0.1, "near": 0.1, "semantic": 0.1}
        """
        new_rows = []
        
        total_operations = len([frac for frac in config.values() if frac > 0])
        operation_pbar = tqdm(total=total_operations, desc="Generating duplicates")
        
        for dup_type, frac in config.items():
            n_samples = int(len(df) * frac)
            if n_samples == 0:
                continue
            
            operation_pbar.set_description(f"Generating {dup_type} duplicates")
            
            sampled = df.sample(n_samples, replace=True, random_state=RANDOM_SEED)
            
            if dup_type == "exact":
                # Exact copy
                new_rows.append(sampled.copy())
                operation_pbar.update(1)
            
            elif dup_type == "near":
                modified = sampled.copy()
                # Use duplicate_word method for near duplicates with progress
                tqdm.pandas(desc=f"Creating near duplicates")
                modified["text"] = modified["text"].progress_apply(
                    lambda x: x + " " + x.split()[-1] if len(x.split()) > 0 else x
                )
                new_rows.append(modified)
                operation_pbar.update(1)
            
            elif dup_type == "semantic":
                modified = sampled.copy()
                # Backtranslate_batch already has its own progress bar
                modified["text"] = self.backtranslate_batch(modified["text"].tolist())
                new_rows.append(modified)
                operation_pbar.update(1)
            
            elif dup_type == "augmented":
                # Simple augmentation: swap a word with synonym
                modified = sampled.copy()
                tqdm.pandas(desc=f"Creating augmented duplicates")
                modified["text"] = modified["text"].progress_apply(
                    lambda x: self.synonym_replace(x, n=1)
                )
                new_rows.append(modified)
                operation_pbar.update(1)
        
        operation_pbar.close()
        
        print(f"Original shape: {df.shape}")
        if new_rows:
            print("Concatenating all duplicate datasets...")
            df_aug = pd.concat([df] + new_rows, ignore_index=True)
        else:
            df_aug = df.copy()
        
        print(f"Augmented shape: {df_aug.shape}")
        return df_aug

def visualize_artificial_datasets(datasets_info):
    
    datasets = []
    for name, df in datasets_info.items():
        datasets.append((df, name))
    
    print("Creating visualizations...")
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    axes = axes.flatten()
    
    pbar = tqdm(enumerate(datasets), total=len(datasets), desc="Creating plots")
    
    for i, (df, title) in pbar:
        if i >= len(axes) // 2:
            break
            
        pbar.set_description(f"Plotting {title}")
        
        label_counts = df['label'].value_counts().sort_index()
        axes[i*2].bar(label_counts.index, label_counts.values)
        axes[i*2].set_title(f'{title} - Label Distribution')
        axes[i*2].set_xlabel('Label')
        axes[i*2].set_ylabel('Count')
        axes[i*2].tick_params(axis='x', rotation=45)
        
        df_temp = df.copy()
        df_temp['text_length'] = df_temp['text'].str.len()
        axes[i*2+1].hist(df_temp['text_length'], bins=30, alpha=0.7)
        axes[i*2+1].set_title(f'{title} - Text Length')
        axes[i*2+1].set_xlabel('Text Length')
        axes[i*2+1].set_ylabel('Frequency')
    
    for j in range(len(datasets)*2, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "artificial_datasets_overview.png"), dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def main():
    print("="*50)
    print("PHASE 0: ARTIFICIAL DATASET GENERATION")
    print("="*50)
    
    setup_directories()
    
    try:
        base_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_clean.csv"))
        print(f"Loaded base dataset: {base_df.shape}")
    except FileNotFoundError:
        print("Clean training data not found. Please run phase0_data_loading.py first.")
        return
    
    generator = ArtificialDatasetGenerator()
    
    datasets = {}
    
    total_datasets = 6
    main_pbar = tqdm(total=total_datasets, desc="Overall Progress", position=0)
    
    print("\n1. Creating imbalance dataset - minority classes...")
    datasets['imbalance_minority'] = generator.create_imbalance_minority(
        base_df, 
        minority_classes=IMBALANCE_PARAMS['minority_classes'], 
        target_ratio=IMBALANCE_PARAMS['minority_ratio']
    )
    main_pbar.update(1)
    
    print("\n2. Creating imbalance dataset - gradual decrease...")
    datasets['imbalance_gradual'] = generator.create_imbalance_gradual(
        base_df, 
        decrease_rate=IMBALANCE_PARAMS['gradual_decrease_rate']
    )
    main_pbar.update(1)
    
    print("\n3. Creating outlier dataset - major classes...")
    datasets['outlier_major'] = generator.add_gaussian_noise_outliers_major(
        base_df, 
        major_classes=OUTLIER_PARAMS['major_classes'], 
        outlier_ratio=OUTLIER_PARAMS['outlier_ratio']
    )
    main_pbar.update(1)
    
    print("\n4. Creating outlier dataset - class 0...")
    datasets['outlier_class0'] = generator.add_gaussian_noise_outliers_class0(
        base_df, 
        outlier_ratio=OUTLIER_PARAMS['outlier_ratio']
    )
    main_pbar.update(1)
    
    print("\n5. Creating semantic duplicate dataset...")
    config_semantic = {"semantic": DUPLICATE_PARAMS['semantic_ratio']}
    datasets['duplicate_semantic'] = generator.generate_duplicates(base_df, config_semantic)
    main_pbar.update(1)
    
    print("\n6. Creating near duplicate dataset...")
    config_near = {"near": DUPLICATE_PARAMS['near_ratio']}
    datasets['duplicate_near'] = generator.generate_duplicates(base_df, config_near)
    main_pbar.update(1)
    
    main_pbar.close()
    
    print("\nSaving datasets...")
    save_pbar = tqdm(datasets.items(), desc="Saving datasets")
    for name, df in save_pbar:
        save_pbar.set_description(f"Saving {name}")
        df.to_csv(os.path.join(ARTIFICIAL_DATA_DIR, f"{name}.csv"), index=False)
        save_pbar.set_postfix({'file': f"{name}.csv"})
    
    print("\nCreating visualizations...")
    visualize_artificial_datasets(datasets)
    
    print("\nArtificial dataset generation completed successfully!")
    
    return datasets

if __name__ == "__main__":
    main()