<p align="center">
  <img src="assets/verispec_logo.svg" width="72%" alt="VeriSpec Logo" />
</p>

# VeriSpec: Hazard-Optimal, Soundly Decomposed, and Risk-Bounded Speculative Execution for Physical Robot-Use Agents 🚀

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This is the official project repository of the paper **VeriSpec: Hazard-Optimal, Soundly Decomposed, and Risk-Bounded Speculative Execution for Physical Robot-Use Agents** by **Yang Zhang, Songyuan Wu, Jihai Xu, Tingting Gong, and Jie Zhao** (*Boden AI*).


## 💻 Code

The code of VeriSpec **will be released soon**. Stay tuned! 🔥


## 📖 What is VeriSpec?

**VeriSpec** is a theoretical and algorithmic framework for accelerating physical **Robot-Use Agents (RUAs)**, where a frontier vision-language model (VLM) controls a manipulator through multi-turn perception–reasoning–action loops. Unlike digital agents, physical manipulation permits **no rollback**: a single misaligned speculative action perturbs the physical scene and triggers an unbounded recovery cascade.

Building on [SpecRUA](https://github.com/LAMDA-effML/SpecRUA), we analyze physical speculation under realistic frontier VLM latencies ($\Delta_{\text{llm}} \approx 11.5\text{ s/call}$, $>84\%$ of wall time) and resolve three core bottlenecks of naive asynchronous speculation:
1. **Zero-wait desynchronization** — dispatching Target Call 0 at $\tau = 0$ causes $0\%$ of fast phase-boundary groundings ($p_{50}=1.56\text{ s}$, $p_{90}=2.01\text{ s}$) to arrive in time.
2. **Weak-drafter geometric overrides** — escalating deterministic RGB-D verifier rejections ($V=0$) to an uncalibrated local drafter injects uncompensated 3D coordinates, exploding post-grasp calls by **$+132.1\%$** ($p=0.0113$) and collapsing success by **$-27.3\%$**.
3. **Brittle caching and risk control** — exact-string caches drop safe lexical rewordings, naive semantic matching risks cross-instance spatial aliasing, and fixed consecutive-miss halting suffers $>91\%$ false-halt risk on beneficial episodes.

Across **172 sealed LIBERO-Pro episodes** spanning **DeepSeek-V4.1-Flash** and **Kimi-K3.2-Flash**, **VeriSpec** achieves **100.0% task success** across all eight LIBERO-Pro perturbation suites (vs. **92.3%** for SpecRUA), reverses post-grasp inflation into a **$-22.4\%$** reduction, and simultaneously cuts Target VLM calls (**$-13.7\%$**), physical decisions (**$-25.3\%$**), and P90 tail latency (**$-21.7\%$**) with **zero fallback crashes** ($0$ vs. $35$).


## 🔬 How VeriSpec Works

VeriSpec operationalizes three formal theorems—optimal barrier stopping, sound geometric decomposition, and anytime-valid sequential risk control—within a unified dual-lane execution loop:

<div align="center">

![VeriSpec Overview](assets/overview.png)
*Overview of VeriSpec: hazard-rate optimal synchronization barrier at phase boundaries, strictly asynchronous heavy-tailed grasp prefetch, sound RGB-D geometric decomposition, and physical-instance-sound semantic memoization with anytime-valid risk gating.*

</div>


### (i) Module A — Hazard-Rate Optimal Synchronization Barrier & Carry-Aware Filter ⏱️

- **Optimal Barrier Stopping (Theorem 1)** → Solves $h_{T_d}(\tau^*) = (p\,\Delta_{\text{llm}})^{-1}$ online at phase boundaries with event-driven wakeup $\min(T_d, \tau^*_t)$, elevating pre-Call-0 arrival from **$0.0\% \to 95.8\%$** ($1.37\text{ s}$ avg wait) and cutting pre-grasp Target calls by **$-49.3\%$** over SpecRUA.
- **Heavy-Tail Async Separation** → Keeps heavy-tailed 6-DoF grasp-plan prefetch ($p_{90}=13.85\text{ s}$, $6.9\times$ wider) strictly asynchronous ($\tau = 0$).
- **Carry-Aware Failure Filter** → Excludes nominal gripper-close object-contact receipts from motion-failure classification, preventing spurious recovery barriers during object transport.


### (ii) Module B — Sound Speculative Decomposition 🛡️

- **Inviolable Geometric Soundness (Theorem 2)** → Treats deterministic RGB-D geometric verification $V(a_{\text{draft}}, o_t) \in \{0, 1\}$ as a strict soundness barrier—*never* overriding rejected 3D placement drafts ($V=0$) with weak-drafter fallback guesses ($\epsilon_{\text{phys}} = 0$).
- **Read-Only Salvage** → When $V=0$, abstains on the 3D action draft while salvaging the already-executed read-only destination grounding into the read-through cache and delivering it once per grasp, reversing post-grasp call inflation from **$+132.1\%$** into **$-22.4\%$** with **0 fallback crashes**.


### (iii) Module C — Instance-Sound SemCache & Anytime-Valid Risk Control 🎯

- **Physical-Instance Invariant** → Matches lexical rewordings if and only if modifier sets $\mathcal{I}(q) = (\text{Color}, \text{Spatial}, \text{Landmark}, \text{Size})$ match identically and content-token Jaccard clears $0.40$, lifting adoption $P(\text{hit})$ by **$2.96\times$** with zero cross-instance spatial aliasing.
- **Hoeffding–Ville Sequential Gate (Theorem 3)** → Maintains an anytime-valid upper confidence bound $\hat{p}^{\text{UCB}}_n(\delta)$ ($\delta=0.05$, $n_{\min}=5$) guaranteeing lifetime false-halt risk $\le \delta/2$, paired with a bounded 2-step thrashing cooldown after $\ge 3$ consecutive genuine physical failures.


## 📊 Main Results

<div align="center">

![VeriSpec Empirical Results](assets/empirical.png)
*Cross-family empirical verification on LIBERO-Pro (172 sealed episodes): (a) worker latency bimodality and empirical Theorem 1 optimum; (b) non-rollback tail-latency audit on DeepSeek-V4.1-Flash; (c) pre-grasp barrier speedup, weak-drafter override blowup, and full VeriSpec reversal.*

</div>

### End-to-End Evaluation Across All Eight LIBERO-Pro Suites (`DeepSeek-V4.1-Flash`, $n=13$ Matched Triplet)

| Method | Success | Target Calls | Post-Grasp Calls | Decisions | Mean / P90 Latency (s) | $P(\text{hit})$ | Fallback Crashes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ORA (unassisted) | 13/13 (100%) | 25.3 | 18.5 | 14.5 | 348.3 / 591.1 | — | 0 |
| SpecRUA (baseline) | 12/13 (92.3%) | 38.1 | 27.9 | 20.4 | 276.3 / 744.5 | 23.1% | 35 |
| **VeriSpec (ours)** | **13/13 (100%)** | **32.9** | **21.6** | **15.2** | **302.7 / 582.7** | **35.0%** | **0** |
| *$\Delta$ vs. SpecRUA* | **+7.7%** | **-13.7%** | **-22.4%** | **-25.3%** | **P90 -21.7%** | **1.52×** | **-100%** |

*(All 14/14 sealed VeriSpec runs across all eight LIBERO-Pro suites achieve 100.0% task success.)*


## 📝 Citation

If you find VeriSpec useful for your research, please star our project and cite our work:

```bibtex
@article{zhang2026verispec,
  title   = {VeriSpec: Hazard-Optimal, Soundly Decomposed, and Risk-Bounded Speculative Execution for Physical Robot-Use Agents},
  author  = {Yang Zhang and Songyuan Wu and Jihai Xu and Tingting Gong and Jie Zhao},
  journal = {arXiv preprint},
  year    = {2026}
}
```

<div align="center">

⭐ Star us on GitHub and cite our paper if you find this project helpful!

</div>
