# Imagine When It Matters: Budgeted Predictive Correction for Robust World-Action Models

Jisheng Dang, Jiachang Tian, Jiahui Tang, Qiangqiang Ma, Ronghao Lin, Bimei Wang, Jingwen Zhao, Hong Peng, Wei-Shi Zheng, Bin Hu, Qi Tian

Corresponding authors: Ronghao Lin, Bimei Wang, and Bin Hu

[Manuscript](paper.pdf) · [Supplementary material](supplement.pdf) · [Reproducing the tables](REPRODUCIBILITY.md)

Hybrid Predictive Correction (HPC) schedules video prediction in a frozen world-action model. A prediction consumes one call and prevents another call for the next three replans. This means an early request can block a later scheduled correction even when the episode still has budget.

HPC-Anchor requests prediction at replans 3, 10, and 17. HPC-State adds proposals from a state score. HPC-Rand adds random proposals calibrated by task suite and episode stage. All three use a four-call budget and a minimum interval of four replans.

## LIBERO with Gaussian noise

On 1,280 paired episodes, HPC-State completed 849 tasks (66.33%) and Direct completed 793 (61.95%). In the separate 160-episode timing subset, mean policy time was 13.59 s for HPC-State and 30.50 s for Always-IDM, a reduction of 55.4% (Table II).

## LIBERO-Plus

Table IV reports 10,030 paired instances. Calls count executions of full prediction followed by the inverse dynamics model.

| Configuration | Successes | Success rate | Predictive calls |
|---|---:|---:|---:|
| HPC-State | 6,680 | 66.60% | 28,797 |
| HPC-Anchor | 6,747 | 67.27% | 24,380 |

The [controller code](src/policy.py) implements the proposal and eligibility rules. Run `python verify_results.py` to check the selected [episode records](results/) against the manuscript.
