# MoAKE

[ECCV'26] Official code for **MoAKE: Toward Unified All-in-One Action Quality Assessment via Mixture of Action Knowledge Experts**.

## Abstract
Action Quality Assessment (AQA) aims to objectively evaluate performance quality from action videos. Most existing methods follow a "one-by-one" paradigm, training a separate model for each action type. This setting limits real-world deployment, as it requires prior action-type knowledge to select the corresponding model and suffers from poor generalization across diverse actions. To address these limitations, we study the challenging task of all-in-one AQA, which aims to assess heterogeneous actions within a single unified model. We propose a novel Mixture of Action Knowledge Experts (MoAKE) framework, designed to mitigate negative knowledge transfer caused by large semantic discrepancies among actions. MoAKE learns complementary experts that capture diverse action patterns within a shared semantic space and dynamically aggregates their knowledge to adapt the assessment to the input action. Each expert is tailored with segment-aware prototypes to handle varying temporal lengths, together with an Adaptive Intra- and Inter-Segment Relationship Modeling (AIISRM) module to model multi-granularity temporal dynamics. Furthermore, we establish comprehensive benchmarks for all-in-one as well as zero/few-shot AQA. Extensive experiments on three long-term datasets demonstrate that MoAKE significantly outperforms existing methods in the all-in-one setting, while also achieving consistent generalization on three short-term datasets under zero/few-shot evaluation.

![Framework](Framework.png)

## Environments

- RTX 3090
- CUDA: 12.4
- Python: 3.8.19
- PyTorch: 2.4.1+cu124

## Code Names

The implementation uses the same terminology as the paper:

- `MoAKE`: Mixture of Action Knowledge Experts framework.
- `segment_aware_prototypes`: learnable prototypes for Segment-Aware Temporal Aggregation (SATA).
- `segment_aware_temporal_aggregation`: cross-attention aggregation with segment-aware prototypes.
- `aiisrm_intra_segment_global`: intra-segment global relationship modeling branch in AIISRM.
- `aiisrm_inter_segment_local`: inter-segment local relationship modeling branch in AIISRM.
- `aiisrm_inter_segment_global`: inter-segment global relationship modeling branch in AIISRM.
- `soft_router`: dynamic router for action-adaptive expert mixing.
- `grade_aware_decoder`: Transformer decoder for grade-aware score prediction.
- `MoAKELoss`: score loss, routing loss, and diversity loss used for end-to-end optimization.

## Data Preparation

- The features and label files of Rhythmic Gymnastics and Fis-V can be downloaded from the [PAMFN](https://github.com/qinghuannn/PAMFN) repository.
- The features and label files of LOGO can be downloaded from the [UIL-AQA](https://github.com/dx199771/Interpretability-AQA/tree/main) repository.
- The MTL-AQA dataset is available from [[Parmar and Morris]](https://github.com/ParitoshParmar/MTL-AQA).
- The JIGSAWS dataset is available from [[Gao, Yixin, et al.]](http://cirl.lcsr.jhu.edu/jigsaws).
- Download AQA-7 Dataset:

```bash
mkdir AQA-Seven && cd AQA-Seven
wget http://rtis.oit.unlv.edu/datasets/AQA-7.zip
unzip AQA-7.zip
```

## Training and Evaluation

```bash
# train MoAKE
python -u main.py --model-name moake --lr 3.4e-4 --epoch 380 --lr-decay cos --decay-rate 0.01 --dropout 0.3

# test a trained MoAKE checkpoint
python -u main.py --model-name moake --test --ckpt moake_best
```

## Citation
If our project is helpful for your research, please consider citing:
```
@misc{xu2026moakeunifiedallinoneaction,
      title={MoAKE: Toward Unified All-in-One Action Quality Assessment via Mixture of Action Knowledge Experts}, 
      author={Huangbiao Xu and Huanqi Wu and Xiao Ke and Jiaxin Cai and Junyi Wu and Jinglin Xu},
      year={2026},
      eprint={2607.19826},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.19826}, 
}
```