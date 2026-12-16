# L2V-Nav: An Asymmetric Dual-Level Evidence Framework for Efficient Image Goal Navigation

Official implementation of **L2V-Nav**.

## 1. Install 🚀

### 1.1 Install Habitat-Lab and Habitat-Sim 🛰️

The project uses Habitat-Lab commit `1f7cfbdd3debc825f1f2fd4b9e1a8d6d4bc9bfc7`.

```bash
git clone --branch main https://github.com/Su-cap/L2V-Nav.git
cd L2V-Nav

# Download the Habitat-Lab dependency at the revision used by the project.
git clone https://github.com/facebookresearch/habitat-lab.git habitat-lab
cd habitat-lab
git checkout 1f7cfbdd3debc825f1f2fd4b9e1a8d6d4bc9bfc7
cd ..

conda create -n l2vnav python=3.8
conda activate l2vnav

conda install habitat-sim=0.2.2 withbullet headless -c conda-forge -c aihabitat
pip install torch==2.4.1 torchvision==0.19.1

cd habitat-lab
pip install -e habitat-lab
pip install -e habitat-baselines
cd ..
```

### 1.2 Install other requirements 🍔

```bash
pip install -r requirements.txt
```

### 1.3 Install GlueStick

L2V-Nav uses GlueStick for geometric verification. Install GlueStick and its dependencies by following the [official instructions](https://github.com/cvg/GlueStick#installation). The GlueStick checkpoint is a separate model asset and is not included in this repository.

## 2. Prepare dataset 🗂️

### 2.1 Download Datasets 📑

Download the `dataset.zip` file from [Google Drive](https://drive.google.com/file/d/1XNElxwOCUO8BDFO3U1g3wZTzcgjPeCdC/view?usp=drive_link) and extract it so the episode files are available under `data/datasets/imagenav/`.

The Gibson training episodes were generated using [ZER](https://github.com/ziadalh/zero_experience_required). Evaluation uses the test episodes from the original [ImageNav dataset](https://github.com/facebookresearch/image-goal-nav-dataset). The expected layout is:

```text
data/datasets/imagenav/
├── gibson/v1
│   ├── train
│   │   └── content
│   └── val
├── hm3d/v1
│   ├── train
│   │   └── content
│   ├── val_easy
│   ├── val_hard
│   └── val_medium
└── mp3d/v1
    ├── test_easy
    ├── test_hard
    └── test_medium
```

### 2.2 Download Scene Datasets 🕌

Follow the [official Habitat-Sim instructions](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#gibson-and-3dscenegraph-datasets) to download the Gibson, HM3D, and MP3D scene datasets. Place them under `data/scene_datasets/`:

```text
data/scene_datasets/
├── gibson/
├── hm3d/
└── mp3d/
```

The episode files and scene datasets are not included in this repository. Follow the applicable dataset terms when obtaining and using them.

The evaluation helper uses these splits:

- Gibson: `val`
- HM3D: `val_easy`, `val_medium`, `val_hard`
- MP3D: `test_easy`, `test_medium`, `test_hard`

## 3. Run ImageNav Training 🏂

Run the command from the repository root. PPO checkpoints are written under `results/train/ckpts/`:

```bash
MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port=15344 --nnodes=1 \
  --node_rank=0 --master_addr=127.0.0.1 \
  run.py \
  --exp-config exp_config/ddppo_imagenav_gibson.yaml,policy,reward,dataset,sensors,L2V-Nav \
  --run-type train \
  --model-dir results/train
```

## 4. Run Evaluation 🏆

### 4.1 Download the Trained Model to Reproduce the Results 👯‍♀️

Save the trained L2V-Nav checkpoint as `results/train/ckpts/ckpt.1.pth` after downloading it from [Google Drive](https://drive.google.com/drive/folders/1Yog3a4jVzQMtxYXAW9wYHolpssjvBmkY).

Evaluate a trained checkpoint on the Gibson validation split:

```bash
CHECKPOINT="${CHECKPOINT:-results/train/ckpts/ckpt.1.pth}"
MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet python -m torch.distributed.launch \
  --nproc_per_node=1 --master_port=15371 --nnodes=1 \
  --node_rank=0 --master_addr=127.0.0.1 \
  run.py \
  --exp-config exp_config/ddppo_imagenav_gibson.yaml,policy,reward,dataset,sensors,L2V-Nav,eval \
  --run-type eval \
  --model-dir results/eval_gibson \
  habitat_baselines.eval_ckpt_path_dir "$CHECKPOINT" \
  habitat_baselines.eval.split val
```

To evaluate one checkpoint across the configured Gibson, HM3D, and MP3D splits, run:

```bash
CHECKPOINT=results/train/ckpts/ckpt.1.pth GPU_ID=0 bash tools/eval_ckpt_all_splits.sh
```

## Cite This Paper! 🤗

## Acknowledgements 🙌

Thanks to the authors of [REGNav](https://github.com/leeBooMla/REGNav) and [FGPrompt](https://github.com/XinyuSun/FGPrompt) for making their work publicly available. Their work has been a valuable reference for L2V-Nav.
