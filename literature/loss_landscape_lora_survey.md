# Loss Landscape + LoRA: Literature Survey

Surveyed 2026-03-22 in response to the "satellite + A*" idea for LoRA hyperparameter optimization.

## Key Papers

### Flat-LoRA (ICML 2025)
- **Title:** Flat-LoRA: Low-Rank Adaptation over a Flat Loss Landscape
- **Authors:** Tao Li, Zhengbao He, Yujun Li, Yasheng Wang, Lifeng Shang, Xiaolin Huang
- **Key finding:** A flat minimum in LoRA subspace can be SHARP in full parameter space, degrading generalization. Uses Bayesian expectation loss to find solutions flat in both spaces.
- **URL:** https://arxiv.org/abs/2409.14396
- **Relevance:** Directly explains our H6 failure — LoRA fine-tuning found a LoRA-flat but full-space-sharp solution.

### FourierPathFinder (2026)
- **Title:** Neural network optimization strategies and the topography of the loss landscape
- **Authors:** Jianneng Yu, Alexandre V. Morozov
- **Key finding:** Novel algorithm using Fourier expansion of paths to find low-barrier paths between points on loss landscapes. SGD solutions occupy flatter, more connected basins.
- **URL:** https://arxiv.org/abs/2602.21276

### Language-aided Bayesian Optimization for LoRA (2026)
- **Title:** Efficient Hyper-Parameter Search for LoRA via Language-aided Bayesian Optimization
- **Key finding:** Integrates LLM knowledge into BO for LoRA HP search. 20%+ improvement over standard HPs in ~30 iterations.
- **URL:** https://arxiv.org/abs/2602.11171

### Hyperparameter Loss Landscapes (KDD 2025)
- **Title:** On the Hyperparameter Loss Landscapes of Machine Learning Models
- **Key finding:** Mapped 1,500 HP landscapes across 6 ML models, 63 datasets, 11M+ configs. Landscapes are relatively smooth with large plateaus.
- **URL:** https://arxiv.org/abs/2311.14014
- **Gap:** Only covers classical ML models, not LoRA/LLM fine-tuning.

## Identified Novelty Gaps

1. **No A*/graph-search on discretized loss landscapes** — FourierPathFinder uses continuous optimization, not graph search
2. **No dedicated LoRA landscape visualization framework**
3. **No "satellite view" mapping of LoRA HP landscape** (the KDD work only covers classical ML)
4. **No combined surrogate-model + pathfinding for LoRA subspace navigation**

## Practical Tools
- `loss-landscapes` PyTorch library: https://github.com/marcellodebernardi/loss-landscapes
- Flat-LoRA code: https://github.com/nblt/Flat-LoRA
