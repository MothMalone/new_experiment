# Newsgroups Data Quality Experiment

This project is designed to analyze and improve the quality of text classification datasets, specifically focusing on the 20 Newsgroups dataset. It implements a multi-phase pipeline for artificial data generation, data loading, baseline modeling, preprocessing, and final evaluation. The goal is to assess the impact of various data quality issues and preprocessing techniques on model performance.

## Project Structure

- `config.py`: Configuration settings for the experiment.
- `phase0_artificial_generation.py`: Scripts for generating artificial data with controlled quality issues (duplicates, imbalance, outliers).
- `phase0_data_loading.py`: Loads raw and processed data for use in experiments.
- `phase1_autogluon_baseline.py`: Baseline modeling using AutoGluon.
- `phase2_preprocessing.py`: Applies preprocessing techniques to address data quality issues.
- `phase3_final_evaluation.py`: Final evaluation of models after preprocessing.
- `run_full.py`: Runs the full pipeline end-to-end.
- `requirements.txt`: Python dependencies for the project.
- `newsgroups_experiment/`: Contains all experiment data and results.
  - `artificial_data/`: Artificially generated datasets with specific quality issues.
  - `preprocessed_artificial_data/`: Preprocessed versions of artificial datasets.
  - `processed_data/`: Cleaned and raw train/val/test splits.
  - `raw_data/`: Original raw data files.
  - `results/`: Model outputs, summaries, and evaluation results.
  - `plots/`: Visualizations of data quality and results.

## How to Run

1. **Install dependencies**:
   ```zsh
   pip install -r requirements.txt
   ```
2. **Run the full experiment pipeline**:
   ```zsh
   python run_full.py
   ```

   ```zsh
   python run_full.py --phase (0a, 0b, 1, 2, 3)
   ```

3. **Run individual phases**:
   - Artificial data generation: `python phase0_artificial_generation.py`
   - Data loading: `python phase0_data_loading.py`
   - Baseline modeling: `python phase1_autogluon_baseline.py`
   - Preprocessing: `python phase2_preprocessing.py`
   - Final evaluation: `python phase3_final_evaluation.py`

## Data Quality Issues Addressed
- **Duplicates**: Near and semantic duplicates are generated and detected.
- **Imbalance**: Gradual and minority class imbalance scenarios are created and processed.
- **Outliers**: Outlier detection and handling for major and class 0 categories.

## Preprocessing Techniques
- TF-IDF, embeddings, exact matching for duplicates
- Random oversampling, SMOTE, undersampling, and data augmentation for imbalance
- IQR, isolation forest, LOF, z-score for outlier detection

## Results
Results and model artifacts are saved in the `results/` directory, including summaries and trained models for each scenario.

## Visualization
Plots and analysis figures are stored in `newsgroups_experiment/plots/`.

## Requirements
- Python 3.10+
- See `requirements.txt` for all dependencies

## License
This project is for research and educational purposes.

## Contact
For questions or collaboration, please contact the project maintainer.
