# KK Dataset Training and Evaluation

This repository provides the scripts for training and testing on the **KK dataset**.

---

## Environment Setup

The code has been successfully tested on **4 × 80GB A100 GPUs** with **CUDA 12.1**.  
To create a working Conda environment, run the following commands:

```bash
conda create -n KK python=3.9
conda activate KK
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
conda install conda-forge::pyairports
pip install vllm==0.6.3 ray
pip install flash-attn --no-build-isolation
pip install -e .
pip install wandb IPython matplotlib
pip install torchdata==0.8.0
pip install pylatexenc
pip install tensordict==0.5.0
```

---

## Running the Code

After setting up the environment, run the following command to start training:

```bash
bash scripts/train_kklogic_CCGSPG.sh
```

During training, the models will be continuously evaluated, and all experimental records will be automatically logged on wandb.

---

## Using Pretrained Models

We also provide pretrained models. You need to:

1. Download the model from **[this link](https://huggingface.co/happy0050/Qwen2.5-3B-Instruct-kklogic_ccpo_bce_beta0.03_beta_clip_sig_3_r)**.

2. Place the `checkpoints` folder inside the directory:

   ```
   KK_Code/outputs/verl_logic_kk_Qwen2.5-3B-Instruct-kklogic_ccpo_bce_beta0.03_beta_clip_sig_3_r
   ```

3. Run the script again:

   ```bash
   bash scripts/train_kklogic_CCGSPG.sh
   ```

This will allow you to see results in **wandb** or check the log file at:

```
KK_Code/outputs/verl_logic_kk_Qwen2.5-3B-Instruct-kklogic_ccpo_bce_beta0.03_beta_clip_sig_3_r/training_process.log
```

---

## Evaluating Metrics

To compute evaluation metrics such as **Accuracy**, **Expected Calibration Error (ECE)**, and **Brier Score (BS)**, simply specify the path to your generated outputs and run:

```bash
python cal_metric.py
```


---

## Acknowledgements

* This repository is built on top of [verl](https://github.com/volcengine/verl) and [AR-Lopti](https://github.com/zhyang2226/AR-Lopti). We thank the **verl** team for open-sourcing such a powerful RL4LLMs framework.
* We also acknowledge the datasets and reward functions provided by [LogicRL](https://github.com/Unakar/Logic-RL), [DeepScaleR](https://github.com/agentica-project/rllm), and [AdaRFT](https://github.com/limenlp/verl)

---
