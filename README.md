# Learning to Detect Ships with Limited Labels: A Transfer Learning Study

## Overview

This repository contains the dataset, code, and notebooks accompanying *Learning to Detect Ships with Limited Labels: A Transfer Learning Study*.


## Quick start 

1) Prerequisites
- Install Miniconda/Anaconda and ensure `conda` is on your PATH.

2) Unzip the dataset

```bash
# creates seaships.coco/ in the repo root
unzip seaships.coco.zip -d seaships.coco
```

3) Create the environment

```bash
# Create (or update) the environment defined in environment.yml
conda env create -f environment.yml
```

4) Activate the environment

```bash
conda activate seaships-transfer-learning
```

5) Launch JupyterLab

```bash
jupyter lab
```

6) Run notebooks (see note below on `TRAIN_SIZE`)
- Open and run cells in order:
  - `01_Data_Pipeline_and_Explore.ipynb` (builds `seaships_sample/` splits)
  - `02_Model_Training.ipynb` (training loop; produces `saved_models/`)
  - `03_Model_Evaluate.ipynb` (evaluation and report generation)



## Notes
- The variable `TRAIN_SIZE` in [01_Data_Pipeline_and_Explore.ipynb](01_Data_Pipeline_and_Explore.ipynb) can be modified to adjust the size of the reduced training set (200 and 2,000 images were used in the paper).  The subsequent notebooks will detect how many images are placed in the resulting dataset and update model names and other artifacts accordingly.
- Training and inference are written to use PyTorch and (on macOS) attempts to use MPS if available. You may need to modify environment dependencies and adjust device settings in the notebooks to run on CUDA GPUs or other architectures.
- `environment.yml` includes `checkmaite` and `maite` as pip packages as they are not available in a conda channel as of publication.  They are required for the evaluation notebook.