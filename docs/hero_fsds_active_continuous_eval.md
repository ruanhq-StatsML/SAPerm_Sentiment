# HERO × FSDS：漂移下更稳健的持续评测（explore-traffic / active gold）

| 字段 | 内容 |
|---|---|
| 论文锚点 | [HERO (arXiv:2606.29784)](https://arxiv.org/abs/2606.29784v1) |
| 本地武器 | FSDS / Thompson + `deep_active_sampling` + OnlineRFPerm |
| 可跑原型 | `experiments/hero_fsds_active_eval/`（v2 explore-traffic） |
| Manuscript | `docs/manuscripts/hero_fsds_active_continuous_eval.tex` |
| OOD-Uniform | `docs/manuscripts/OOD_Uniform_Notes.pdf` + `experiments/ood_uniform/` |

---

## 1. 机会一句话

持续评测不是「再跑一次 offline benchmark」，而是一条 **exploit / explore 双车道**：

- **Exploit**：银标 + 历史校准的 HERO-2*（FSDS-stable CV）给出当轮 \(\widehat\mu\)。  
- **Explore**：已知倾向 \(\pi\) 的金牌预算车道——刷新 \((\alpha,\beta)\)，并用 Hájek IPW 审计 \(\mu\)。

FSDS 回答「漂移在哪块」；HERO 回答「银标怎么校准、方差怎么压」；**explore traffic** 回答「有限金牌打在哪、估计还是否可识别」。

---

## 2. 为什么「探索流量」是产品级机会

| 现状痛点 | Explore-traffic 回答 |
|---|---|
| 金牌贵，随机抽浪费在无信息区 | 把预算压到高漂移应力 × 银标分歧 × \(\lvert\psi\rvert\) |
| 主动抽样的子集均值有选择偏倚 | **已知 \(\pi\)** → IPW / Hájek，不当成裸均值 |
| HERO-2 在漂移坐标上 CV 变偏 | FSDS \(w\) 屏蔽不稳定块（stable CV） |
| 多 judge / 多模型银标池 | Thompson + FSDS penalty 选本轮主臂 |
| 「传承 / 方法论」空转 | 可跑闭环：门控 → 归因 → 校准 → 主动金牌 → 持续 \(\mu\) |

配方（与 OOD-Uniform / PAI 同一合约——**uniform floor**）：

\[
\pi_i=(1-\varepsilon)\,\mathrm{softmax}(\mathrm{acq}_i/T)+\varepsilon\,U(\mathcal{E}).
\]

默认 \(\varepsilon\in[0.1,0.2]\)：既保留 acquisition 的效率，又保证 IPW 权重有界（理论见 `ood_uniform_theory_support.tex` Prop.~1）。
OOD-Uniform 总线把 \(\Omega_t\)（PO / FSDS shares）发布给 exploit（HERO-2*）与 explore（本 \(\pi\)）两类订阅者；**不要跨接口搬数字 \(\lambda\)**。

---

## 3. Active continuous-eval 逻辑（v2）

```
batch t
  Z_t 银标（可缺省）
  w_t ← FSDS(pre, cur; Y_cur ← silver soft)   # 无金牌泄漏
  stable ← lowest-w blocks
  acq ← PO-stress × disagreement × |ψ| × high-w mass
  π ← (1-ε) softmax(acq) + ε Uniform
  gold ← sample B ~ π (explore lane)
  (α,β) ← calibrate(hist gold ∪ explore gold)
  μ̂ ← HERO-2*(Z_t; CV on stable; m̂_X hist)
  μ_IPW ← Hájek(Y*_S, π_S)                    # audit only
  if OnlineRFPerm/R-risk significant: reset TS / widen ε
```

硬规则：

1. **金牌只服务校准与审计，不服务裸 subsample \(\mu\)**。  
2. **FSDS 当前批不得吃真金牌**（用银标 soft label）。  
3. **同预算 random routing** 是 acquisition 的诚实对照。

---

## 4. Demo 读数（v2）

见 `experiments/hero_fsds_active_eval/results/hero_fsds_active_eval.md`。预期形状：

- majority ≳ HERO-1 ≳ HERO-2*+explore  
- HERO-2 all-X ≫ HERO-2*（漂移下全特征 CV 伤精度）  
- explore-traffic ≤ random-gold（同预算）≲ hist-only

---

## 5. 与仓库菜单

| 层 | 模块 |
|---|---|
| 坐标 | conventional FE `both` |
| 门控 | OnlineRFPerm / R-risk / C2ST |
| 块归因 | FSDS / `fsds_blocks.blockwise_shift_share` |
| 选臂 | Thompson |
| 持续 μ | HERO-1/2* |
| Explore | `acquisition_to_propensity` + `route_gold(mode=mixture)` |
| 下游 AS | `deep_active_sampling` `_po` 权重 |

```bash
PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
```
