# GenAI Project

Machine learning models and analysis for generative modeling, including MRVI (probabilistic modeling) and hurdle models for microbiome/metagenomics data.

## Project Structure

```
.
├── src/                      # Core source code
│   ├── dataset.py           # Data loading and preprocessing
│   ├── components.py        # Model components
│   └── mrvi.py              # MRVI model implementation
│
├── experiments/             # Training and evaluation scripts
│   ├── train_ltn.py         # Training scripts
│   ├── train_ltn_v2.py      # LTN v2 variant
│   ├── mrvi_hurdle*.py      # Hurdle model variants
│   ├── evaluate_*.py        # Evaluation scripts
│   ├── compare_*.py         # Model comparison scripts
│   ├── retrain_all.py       # Batch retraining script
│   └── draw_architecture.py # Architecture visualization
│
├── notebooks/               # Jupyter notebooks for analysis and exploration
│   ├── workshop.ipynb
│   ├── work.ipynb
│   ├── process.ipynb
│   ├── mrvi_analysis.ipynb
│   └── mrvi_hurdle_analysis.ipynb
│
├── data/                    # Data files
│   ├── metaphlan_tree.nwk   # Taxonomic tree
│   └── metaphlan_tree_tips.txt
│
├── outputs/                 # Generated outputs
│   ├── *_output/            # Experiment outputs
│   └── best_model.pt        # Best trained model
│
├── docs/                    # Documentation
│   ├── README files
│   └── Change logs
│
├── assets/                  # Images, diagrams, figures
│   └── arch_*.pdf/png       # Architecture diagrams
│
└── mrvi/                    # MRVI package (subproject)
```

## Quick Start

### Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Review notebook implementations in `notebooks/`

### Running Experiments
- Single model training: `python experiments/train_ltn.py`
- Batch evaluation: `python experiments/evaluate_all_models.py`
- Model comparison: `python experiments/compare_all_models.py`

### Analysis
- Explore results in `notebooks/`
- View architecture diagrams in `assets/`

## Model Variants

### LTN (Latent Traversal Network)
- `train_ltn.py` - Base implementation
- `train_ltn_v2.py` - Decoder changes (see `docs/LTN_V2_DECODER_CHANGES.md`)

### Hurdle Models
- `mrvi_hurdle.py` - Base hurdle model
- `mrvi_hurdle_v2.py` - v2 improvements
- `mrvi_hurdle_v3.py` - v3 refinements

See `docs/` for detailed change logs for each variant.

## Recent Updates
- Training and evaluation pipeline updates (see `docs/TRAINING_AND_EVALUATION_UPDATES.md`)
- Decoder improvements in LTN v2 (see `docs/LTN_V2_DECODER_CHANGES.md`)
- Evaluation metrics and comparison frameworks (see `docs/DECODER_SWAP_AND_EVAL_UPDATES.md`)

## Notes
- Experiment outputs are in `outputs/`
- See `notebooks/` for exploratory analysis and visualizations
- Architecture diagrams in `assets/` show model variants
