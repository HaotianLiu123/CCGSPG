# 🚀 C²GSPG

This repository contains the official implementation of the paper:  
**C²GSPG: Confidence-Calibrated Group Sequence Policy Gradient towards Self-Aware Reasoning.**

---

## 📌 Introduction

Reinforcement Learning (RL) methods, exemplified by Group Relative Policy Optimization (GRPO) and its variants, play a central role in developing reasoning models.  
However, these methods often suffer from a critical overconfidence issue, which prevents them from achieving self-aware reasoning models.  
In this study, we propose a simple yet effective confidence-calibration group sequence policy gradient method, called **C²GSPG**, which simultaneously enhances reasoning performance while suppressing overconfidence.  
In principle, we introduce a Group Sequence Policy Gradient (GSPG) framework for learning reasoning models, which eliminates the token-level bias commonly observed in GRPO and its variants.  
Within this framework, we define the model confidence for each reasoning problem using the normalized sequence-level probability, and then apply a cross-entropy regularizer to calibrate the model confidence to the sequence’s reward.  
We demonstrate that the confidence calibration regularizer and GSPG are collaborative for binary rewards, as their objectives always share the same gradient direction.  
For non-binary rewards, we apply nonlinear reward normalization and adaptive regularizer clipping, mitigating potential conflicts between the two objectives.  
Applying **C²GSPG** to post-train large language models on logical and mathematical reasoning tasks, we show its superiority over state-of-the-art methods in both reasoning accuracy and confidence calibration.

---

## 📂 Repository Structure

This repository contains two major components of our experiments:

- **Mathematical Reasoning**  
  Implementation available in the [`MATH_Code`](./MATH_Code) folder.  
  See the [`MATH_Code/README.md`](./MATH_Code/README.md) for detailed instructions.

- **Logical Reasoning**  
  Implementation available in the [`KK_Code`](./KK_Code) folder.  
  See the [`KK_Code/README.md`](./KK_Code/README.md) for detailed instructions.
---
## 🙏 Acknowledgements

This repository builds upon the following open-source projects, to which we are deeply grateful:
[verl](https://github.com/volcengine/verl), [AR-Lopti](https://github.com/zhyang2226/AR-Lopti), [LogicRL](https://github.com/Unakar/Logic-RL), [DeepScaleR](https://github.com/agentica-project/rllm), [AdaRFT](https://github.com/limenlp/verl)  


---

[//]: # (## ✨ Highlights)

[//]: # ()
[//]: # (- 🔥 **Confidence calibration** integrated into group sequence policy optimization  )

[//]: # (- 📊 Superior **reasoning accuracy** & **calibration quality**  )

[//]: # (- 🧩 Unified framework for **binary & non-binary rewards**  )

[//]: # (- ⚡ Easy-to-reproduce **mathematical & logical reasoning experiments**  )

[//]: # (---)

[//]: # (## 📜 Citation)

[//]: # ()
[//]: # (If you find our work useful, please consider citing:)

[//]: # ()
[//]: # (```bibtex)

[//]: # (@article{liu2025ccgspg,)

[//]: # (  title   = {C$^2$GSPG: Confidence-Calibrated Group Sequence Policy Gradient towards Self-Aware Reasoning},)

[//]: # (  author  = {Liu, Haotian and ...},  )

[//]: # (  journal = {arXiv preprint arXiv:xxxx.xxxxx},  )

[//]: # (  year    = {2025})

[//]: # (})
