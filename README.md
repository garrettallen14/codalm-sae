# CodaLM SAE

Sparse autoencoders decompose cultural structure in sperm whale communication.

**[Paper](https://arxiv.org/abs/XXXX.XXXXX)** | **[Interactive Explorer](https://gallen.dev/codalm-sae)**

We train a small transformer (CodaLM) on sperm whale coda sequences and apply sparse autoencoders to decompose its hidden states into interpretable features. The SAE discovers features that encode clan identity without the model ever seeing clan labels. Injecting a single feature's decoder direction into the residual stream causally steers predictions to the target clan.

## Key results

| Metric | IDcall tokens | K-means tokens |
|--------|:---:|:---:|
| Same-era classification | 91.2% | 88.8% |
| Temporal transfer | 75.9% | 74.7% |
| Cross-ocean (Dominica) | N/A | 89.6% |
| Causal steering | 90.0% | 74.3% |
| Null model (shuffled) | 17.5% | 18.9% |

## Setup

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib
```

Or with pyproject.toml:

```bash
pip install .
```

## Data

The two CSV datasets are included in `data/`:

```
data/
  pacific/pacific_coda_data.csv    # 23,555 codas, 7 clans (Hersh et al. 2022)
  dominica/DominicaCodas.csv       # 8,719 codas, 2 clans (Gero et al. 2016)
```

Sources: [Hersh et al. 2022](https://doi.org/10.1073/pnas.2201692119) (PNAS), [Gero et al. 2016](https://doi.org/10.1098/rsos.150372) (Royal Society Open Science).

## Reproduce

```bash
# Full reproduction (trains models, runs all 7 experiments)
python reproduce.py

# Skip training if checkpoints exist
python reproduce.py --skip-training

# Run a single experiment
python reproduce.py --experiment 4

# Verify existing results against paper claims
python reproduce.py --verify-only
```

## Structure

```
src/
  model.py      CodaLM transformer (800K params, 4 layers, d=128)
  sae.py        TopK sparse autoencoder (k=12, 512 features)
  data.py       Data loading and window construction
  utils.py      Group-aware CV, clan specificity, helpers

experiments/
  01_train_models.py    Train v1, v2, v3 CodaLMs
  02_same_era.py        Same-era classification
  03_temporal.py        Temporal transfer
  04_cross_ocean.py     Pacific -> Dominica transfer
  05_steering.py        Causal steering
  06_controls.py        Null model, shuffle, ablation
  07_galapagos.py       Single-location temporal analysis
```

## Citation

```bibtex
@article{allen2026codalmsae,
  title={Sparse Autoencoders Decompose Cultural Structure in Sperm Whale Communication},
  author={Allen, Garrett},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```
