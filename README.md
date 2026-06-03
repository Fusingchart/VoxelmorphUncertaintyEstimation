# VoxelMorph Uncertainty Aware Registration

This repository contains a single Jupyter notebook, `VoxelMorph_Uncertainty_Fixed.ipynb`, implementing an uncertainty-aware version of the VoxelMorph deformable image registration framework.

The notebook is designed to demonstrate how to estimate deformation field uncertainty using three different modes:

- `deterministic` — standard VoxelMorph registration baseline
- `mc_dropout` — epistemic uncertainty via Monte Carlo dropout during inference
- `aleatoric` — heteroscedastic uncertainty with a learned per-voxel variance head using a Kendall & Gal 2017-style loss

## Project Overview

The goal is to register pairs of medical image frames while also producing a meaningful uncertainty map for the predicted displacement field.

This implementation is built around:

- a U-Net style VoxelMorph registration network
- normalized cross-correlation (NCC) image similarity loss
- gradient regularization on the deformation field
- optional epistemic uncertainty (MC dropout)
- optional aleatoric uncertainty (heteroscedastic NCC loss)
- deformation stability score evaluation to validate uncertainty predictions

## Notebook Contents

`VoxelMorph_Uncertainty_Fixed.ipynb` includes:

- environment setup and dependency checks
- data loading for EchoNet pediatric echocardiography video frames
- synthetic demo dataset mode for running without external data
- model definitions for deterministic, MC-dropout, and aleatoric variants
- training loop and evaluation pipeline
- uncertainty prediction routines and visualization
- deformation stability analysis and correlation with uncertainty

## Dataset

By default, the notebook is configured to load pediatric echocardiography data from a ZIP archive:

- `DRIVE_ZIP_PATH = "/content/drive/MyDrive/pediatric_echo_avi.zip"`

This archive should contain the extracted EchoNet pediatric A4C videos under a directory such as `pediatric_echo_avi/A4C/Videos`.

If you do not have the EchoNet data available, set:

- `DEMO = True`

When `DEMO` is enabled, the notebook generates synthetic image pairs so the model can still run end-to-end without real EchoNet data.

## Setup

Recommended local setup:

```bash
cd /Users/rishabh/Documents/VoxelMorph_Uncertainty_Fixed
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

In Google Colab, the notebook is already prepared to mount Google Drive and copy the dataset if `RUN_COLAB_SETUP = True`.

## Running the Notebook

1. Open `VoxelMorph_Uncertainty_Fixed.ipynb` in Jupyter or Colab.
2. At the top of the notebook, configure the main options:
   - `UNCERTAINTY_MODE` to choose `deterministic`, `mc_dropout`, or `aleatoric`
   - `DEMO = True` for synthetic data
   - `DATA_ROOT` and `DRIVE_ZIP_PATH` to point to your local or Drive dataset
3. Execute the cells in order.
4. Train and evaluate the model.
5. Review the uncertainty visualizations and stability analysis.

## Key Configuration Options

- `UNCERTAINTY_MODE` — selects the registration and uncertainty strategy
- `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` — control training
- `MC_DROPOUT_P`, `MC_SAMPLES` — configure MC dropout inference
- `LOGVAR_WARMUP_EPOCHS`, `LAMBDA_ENT` — configure aleatoric uncertainty training
- `LAMBDA_GRAD` — weight for deformation smoothness regularization

## Model and Loss Details

- `deterministic` mode uses standard NCC similarity loss and a smoothness penalty.
- `mc_dropout` mode enables dropout at inference to estimate epistemic uncertainty from multiple stochastic passes.
- `aleatoric` mode adds a learned log-variance output per voxel and optimizes a heteroscedastic NCC loss.

The notebook also computes a deformation stability score that measures registration stability under small perturbations, helping validate whether high-uncertainty regions correspond to unstable deformations.

## Project Structure

- `VoxelMorph_Uncertainty_Fixed.ipynb` — main implementation and analysis
- `requirements.txt` — dependency list for the notebook
- `LICENSE` — project license

## Notes

- The notebook is GPU-friendly and is most efficient when run on a machine with CUDA support.
- If you run locally, ensure the Python environment has access to the required packages in `requirements.txt`.
- The notebook currently targets 2D frame registration, with a focus on pediatric echocardiography data.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
```
