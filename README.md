<<<<<<< HEAD

<h2 align="center">Semantic-Spatial Discriminability Enhancement for Generalized Visual Grounding</h2>


<p align="center">
  <a href="https://arxiv.org/abs/2608.30233" target="_blank"><img src="https://img.shields.io/badge/arXiv-2509.13747-b31b1b.svg?logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/Dmmm997/InstanceVG" target="_blank"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-yellow.svg"></a>

[//]: # (  <a href="https://huggingface.co/datasets/Dmmm997/InstanceVG_Data" target="_blank"><img src="https://img.shields.io/badge/Dataset-Available-brightgreen.svg"></a>)
[//]: # (</p>)

[//]: # ()
[//]: # (<p align="center">)

[//]: # (  <a href="https://dmmm1997.github.io/">Kaiyan Lei</a><sup>1</sup>,)

[//]: # (  <a href="https://scholar.google.com/citations?hl=zh-CN&user=9c_ZcDcAAAAJ">Wenxuan Cheng</a><sup>1</sup>,)

[//]: # (  <a href="https://scholar.google.com/citations?hl=zh-CN&user=lpFrrs8AAAAJ">Jiang-Jiang Liu</a><sup>2</sup>,)

[//]: # (  <a href="https://scholar.google.com/citations?user=RLhH0jwAAAAJ&hl=zh-CN">Lingfeng Yang</a><sup>3</sup>,)

[//]: # (  <a href="https://scholar.google.com/citations?user=Y6KtijIAAAAJ&hl=zh-CN">Zhenhua Feng</a><sup>4</sup>,)

[//]: # (  <a href="https://automation.seu.edu.cn/ywk/list.htm">Wankou Yang</a><sup>1*</sup>,)

[//]: # (  <a href="https://jingdongwang2017.github.io/">Jingdong Wang</a><sup>2</sup>)

[//]: # (</p>)

[//]: # ()
[//]: # (<p align="center">)

[//]: # (  <sup>1</sup>Southeast University &nbsp;&nbsp;)

[//]: # (  <sup>2</sup>Baidu VIS &nbsp;&nbsp;)

[//]: # (  <sup>3</sup>Jiangnan University &nbsp;&nbsp;)

[//]: # (  <sup>4</sup>Nanjing University of Science and Technology)

[//]: # (</p>)

---

## 📢 News
- **[2026.7.11]** Accepted by ACM MM2026 🎉 .
- **[2026.12.11]** Codes, pretrained models, and datasets are now released! 🎉 .

---

## 🧩 Abstract

**Generalized Visual Grounding (GVG)** task aims to localize targets in an image based on referring expressions, extends the classical visual grounding paradigm by integrating multi-target and non-target scenarios. Previous methods typically rely on global semantic matching or coarse-grained region interactions for localization, where the discriminative cues are primarily derived from sentence-level semantics or regional context. In complex multi-target scenarios, such approaches tend to confuse visually similar targets, making it difficult to establish stable instance-level decision boundaries. To address these limitations, this paper proposes a novel **Semantic–Spatial Discriminability Enhancement (SSDE)** framework for generalized visual grounding, which aims to enhance the discriminative ability on fine-grained semantics and spatial localization, improving both cross-modal understanding and instance-level grounding. Specifically, to enhance the semantic discriminability of query representations at the fine-grained level, we propose a **Semantic Discriminability Enhancement (SeDE)** module, which leverages spatially guided cross-attention to disentangle fine-grained target-relevant visual attributes and integrates them with the textual subject semantics. Furthermore, to strengthen the spatial discriminability of the referred targets, we introduce a **Spatial Discriminability Enhancement (SpDE)** module, which models an instance center density map to characterize the spatial distribution of targets, and explicitly constructs instance separation structures in the spatial domain by employing them as an auxiliary supervision signal. Extensive experiments show that SSDE achieves superior performance on ten datasets across both classic and generalized visual grounding tasks. 

---

## 🏗️ Framework Overview

<p align="center">
  <img src="./asserts/SSDE.png" width="80%">
</p>

---

## ⚙️ Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

SSDE depends on components from **[detrex](https://detrex.readthedocs.io/en/latest/tutorials/Installation.html)** and **[detectron2](https://github.com/facebookresearch/detectron2)**.

```bash
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
git clone https://github.com/IDEA-Research/detrex.git
cd detrex
git submodule init && git submodule update
pip install -e .
```


## 🧮 Data Preparation

The instructions of data preparation can be found from the [InstanceVG](https://github.com/Dmmm1997/InstanceVG).

---

## 🧠 Pretrained Weights

SSDE uses **[BEiT-3](https://github.com/microsoft/unilm/blob/master/beit3/README.md)** as multi-modal backbone.

Download pretrained weights and tokenizer from BEiT-3’s official repository.

```bash
mkdir pretrain_weights
```

Place the following files:

```
pretrain_weights/
├── beit3_base_patch16_224.zip
├── beit3_large_patch16_224.zip
└── beit3.spm
```

---

## 🚀 Demo

**Example 1 — GVG task**

```bash
python tools/demo.py \
  --img "asserts/images/Figure_1.jpg" \
  --expression "all three people" \
  --config "configs/gres/SSDE_B_grefcoco.py" \
  --checkpoint /PATH/TO/gres/grefcoco.pth
```

**Example 2 — CVG task**

```bash
python tools/demo.py \
  --img "asserts/imgs/Figure_2.jpg" \
  --expression "girl right orange shirt" \
  --config "configs/refcoco/SSDE-B/SSDE_B_refcoco.py" \
  --checkpoint /PATH/TO/refcoco/refcoco.pth
```

For additional options (e.g., thresholds, alternate checkpoints), see `tools/demo.py`.

---

## 🧩 Training

To train SSDE from scratch:

```bash
python tools/train.py [PATH_TO_CONFIG]
```

---

## 📊 Evaluation

To reproduce reported results:

```bash
python tools/test.py [PATH_TO_CONFIG] \
  --load-from [PATH_TO_CHECKPOINT_FILE]
```

All best checkpoints are available for downloading on [Checkpoints](https://huggingface.co/Letitia/GVG-SSDE).

---

## 📚 Citation

If you find our work useful, please cite:

```bibtex
@article{lei2026semantic,
  title={Semantic-Spatial Discriminability Enhancement for Generalized Visual Grounding},
  author={Lei, Kaiyan and Zhang, Xu-Yao},
  journal={arXiv preprint arXiv:2608.30233},
  year={2026}
}
```

---

## ⭐ Acknowledgements

Our implementation builds upon

* [Detrex](https://github.com/IDEA-Research/detrex)
* [Detectron2](https://github.com/facebookresearch/detectron2)
* [BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3)
* [InstanceVG](https://github.com/Dmmm1997/InstanceVG)

We thank these excellent open-source projects for their contributions to the community.
=======
# GVG-SSDE
>>>>>>> 1d6b93d59ce9d229907fdf447089ff7995059f79
