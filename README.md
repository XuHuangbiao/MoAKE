# MoAKE

[ECCV'26] Official code for **MoAKE: Toward Unified All-in-One Action Quality Assessment via Mixture of Action Knowledge Experts**.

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

```