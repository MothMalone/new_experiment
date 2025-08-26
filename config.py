import os
import random
import numpy as np
import torch

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =============================================================================
# DIRECTORY STRUCTURE
# =============================================================================

BASE_DIR = "newsgroups_experiment"
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw_data")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "processed_data")
ARTIFICIAL_DATA_DIR = os.path.join(BASE_DIR, "artificial_data")
PREPROCESSED_ARTIFICIAL_DIR = os.path.join(BASE_DIR, "preprocessed_artificial_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Create directories
DIRECTORIES = [
    BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
    ARTIFICIAL_DATA_DIR, PREPROCESSED_ARTIFICIAL_DIR, 
    RESULTS_DIR, PLOTS_DIR
]

def setup_directories():
    """Create all necessary directories"""
    for dir_path in DIRECTORIES:
        os.makedirs(dir_path, exist_ok=True)
    print("Directory structure created!")


AUTOGLUON_CONFIG = {
    "autogluon": {
        # Core settings
        "problem_type": "multiclass",
        "eval_metric": "accuracy",
        
        # Training configuration
        "time_limit": 500,  # 50 minutes
        "presets": "best_quality",
        "verbosity": 2,
        
        # Models to include
        "included_model_types": [
            "GBM",       # Gradient boosting (LightGBM variants)
            "CAT",       # CatBoost
            "XGB",       # XGBoost
            "RF",        # Random Forest
            "XT",        # Extra Trees
            "KNN",       # K-Nearest Neighbors
            "LR",        # Logistic Regression
            "NN_TORCH",  # Neural Networks (PyTorch)
            "FASTAI",    # FastAI Neural Networks
            "NN_MXNET",  # MXNet Neural Networks
            "TABPFN",    # TabPFN (if available)
            "DUMMY",     # Dummy classifier
            "NB"         # Naive Bayes
        ],
        
        # No HPO
        "hyperparameter_tune_kwargs": None,
        
        # Memory settings
        "ag_args_fit": {
            "ag.max_memory_usage_ratio": 5,
            'num_gpus': 1
        },
        
        # Reproducibility
        "seed": 42
    },
    
    # Evaluation settings
    "evaluation": {
        "metrics": {
            "primary": "accuracy",
            "secondary": ["f1_macro", "f1_weighted"]
        }
    }
}


# Artificial dataset parameters
IMBALANCE_PARAMS = {
    "minority_classes": 5,
    "minority_ratio": 0.1,
    "gradual_decrease_rate": 0.03
}

OUTLIER_PARAMS = {
    "major_classes": 5,
    "outlier_ratio": 0.2
}

DUPLICATE_PARAMS = {
    "semantic_ratio": 0.1,
    "near_ratio": 0.1
}


PREPROCESSING_PARAMS = {
    "outlier_detection": {
        "lof_contamination": 0.05,
        "isolation_forest_contamination": 0.05,
        "z_score_threshold": 3,
        "iqr_multiplier": 1.5
    },
    
    "duplicate_detection": {
        "tfidf_threshold": 0.8,
        "embedding_threshold": 0.85
    },
    
    "imbalance_methods": [
        "smote_not_majority",
        "smote_minority", 
        "smote_constant_150",
        "random_oversample",
        "adasyn",
        "easy_data_aug",
        "undersample"
    ]
}

if __name__ == "__main__":
    setup_directories()
    print("Configuration loaded successfully!")
    print(f"Base directory: {BASE_DIR}")
    print(f"Random seed: {RANDOM_SEED}")
