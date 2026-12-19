<div align="center">

<h1>🎯🌐🔍 Beyond Determinism: Regularized Probabilistic Features for Cross-View Geo-Localization</h1>

[![Code](https://img.shields.io/badge/Code-GitHub-007ACC.svg)](https://github.com/HobeFrank/RPF)

</div>

# Description 📜
--------------

Cross-view geo-localization (CVGL) aims to localize ground images using geotagged satellite imagery. Existing methods project images onto deterministic point features in a shared embedding space, which limits their ability to model real-world image uncertainty arising from factors such as sparse textures and noise. Consequently, the resulting features are often corrupted by unreliable information.

We propose the **Probabilistic CVGL (PCVGL)** paradigm, which extends cross-view representations from point features to probabilistic features for the first time. To instantiate this paradigm, we introduce the **Regularized Probabilistic Features (RPF)** framework. RPF incorporates:

* **Uncertainty Mix Module (UMM)**: Models uncertainty across feature dimensions via cascaded MLPs with residual connections.

* **Uncertainty-Aware Probabilistic Contrastive (UAPC) Loss**: Leverages Bhattacharyya distance to enable variance-driven adaptive feature alignment.

* **Dual Regularization Mechanism (DRM)**: Integrates localization difficulty and feature discriminability into variance learning, consisting of Difficulty-Aware Alignment (DAA) loss and Sparsity Constraint (SC) loss.

## Installation & Usage 🚂

### Requirements

```bash
pip install -r requirements.txt
```

### Training

```bash
cd rpf/train
python train_universitySD.py
```
## Code Availability 📦

The remaining code will be released upon paper acceptance.

## Acknowledgements 🙏

This work is supported by the Natural Science Foundation of China. We thank the authors of:
- [CV-cities](https://github.com/GaoShuang98/CVCities)
- [Sample4Geo](https://github.com/Skyy93/Sample4Geo)
---

<div align="center">
  <strong>🌟 Star us on GitHub if you find this project helpful! 🌟</strong>
</div>
