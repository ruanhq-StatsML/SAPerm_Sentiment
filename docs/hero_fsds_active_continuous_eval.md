# HERO × FSDS：漂移下更稳健的持续评测（active-sampling 赋能）

| 字段 | 内容 |
|---|---|
| 论文 | [HERO: History Enhanced RObust model evaluation](https://arxiv.org/abs/2606.29784v1) |
| 本地武器 | FSDS / Thompson（block PO-risk · VIMP）+ `deep_active_sampling` + OnlineRFPerm 菜单 |
| 可跑原型 | `experiments/hero_fsds_active_eval/` |

---

## 1. 机会一句话

**HERO** 解决「多轮评测里银标噪声 + 历史可迁移」的 **偏差/方差**；  
**FSDS-Thompson** 解决「分布漂移时该信哪块特征 / 哪条臂」的 **漂移自适应选模**；  
二者缺口正好由 **active gold routing** 填上：把有限金牌预算打到「漂移贡献大 × 银标分歧大 × 对 μ 估计影响大」的实例上，让持续评测在 shift 下仍可靠、可敏感。

---

## 2. HERO 里可直接借的两步

来自 arXiv:2606.29784：

1. **HERO-1（降偏）**：用历史金牌校准每个银标员的灵敏度/特异度 \((\alpha_j,\beta_j)\)，再在当前轮（无金牌）上最大化校准似然得 \(\widehat\mu_{\mathrm{HERO-1}}\)。  
2. **HERO-2（降方差）**：对 Step-1 得分方程做 **score-level control variates**，用历史协变量均值 \(\widehat m_X\) 锚定，解  
   \(\frac1n\sum\psi_i(\mu)-\widehat\gamma^\top(\bar X-\widehat m_X)=0\)。

关键假设：银标员可靠性可迁移；prompt/特征分布在轮次间部分共享。  
**在 distribution shift 下脆弱点**：若漂移落在 control-variate 所用的 \(X\) 上，\(\bar X-\widehat m_X\) 不再均值零 → 方差修正可变成偏差。这正是 FSDS 的切入点。

---

## 3. FSDS-Thompson 带来的漂移柄

上传代码（`fsds_thompson` / `fsds_block_next` / `OOD_vimp_wrapper`）的核心：

- 把 pre/cur batch 叠成 domain \(T\in\{0,1\}\)，用 **pseudo-outcome risk / leave-one-group / sum VIMP** 得到 **block 份额** \(w\)；  
- Thompson（Normal-Gamma / Gaussian / …）在 draw 时减 \(\lambda w\)，显著漂移后 **reset** 后验。

这给持续评测三条可操作信号：

| 信号 | 用途 |
|---|---|
| block \(w\) | 哪些坐标在驱动 shift → **CV 只用稳定块**（shift-robust HERO-2） |
| arm draw | 选哪个银标模型 / 特征块策略当本轮「主裁判」 |
| CPD reset | OnlineRFPerm/概念门控显著 → 重置 Thompson + 触发新一轮金牌审计 |

---

## 4. 主打机会：active-sampling 赋能持续评测

HERO 原文金牌路由是 **已知概率的随机路由**。生产上金牌极贵，应改成 **有限预算下的主动路由**：

```
每轮评测 batch
   │
   ├─ 银标 Z（多 judge / 多模型）
   ├─ FSDS：block PO-risk / VIMP → w，可选 Thompson 选主臂
   ├─ HERO-1：历史 (α,β) 校准 → μ̂₁ 与 per-instance score ψ_i
   ├─ Active gold：在未标注池上打分
   │     score ∝  a·PO残差  +  b·银标分歧  +  c·|ψ_i|  +  d·落在高-w 块的局部敏感度
   │     用预算 B 取 top-B 要金牌 Y*
   ├─ 用新金牌增量更新 (α,β)（或局部 EM）
   └─ HERO-2：仅在 FSDS 判为「稳定」的协变量上做 CV → μ̂₂
```

**为什么这比纯随机金牌更抗漂移**

1. 漂移批次里，随机金牌大量浪费在与决策无关的区域；主动路由对准 **高 PO 残差 / 高分歧**。  
2. FSDS 的 \(w\) 告诉你「别在漂移块上做 CV」——主动采样仍可在漂移块上要金牌做 **校准审计**，CV 则退回稳定块。  
3. 持续评测自然闭环：历史轮 → 校准；当前轮 → 主动金牌 sparse；下一轮历史变大 → HERO 更稳。

---

## 5. 与仓库菜单的接法

| 层 | 模块 |
|---|---|
| 漂移门控 | OnlineRFPerm / R-risk / C2ST（`conventional_fe_tabpfn` 坐标） |
| 块归因 | FSDS `penalty_FSDS` / `blockwise_po_risk` |
| 选臂 | Thompson (`GaussianTS` 等) |
| 持续 μ | HERO-1/2 lite（本包） |
| 金牌预算 | `active_gold_route`（本包） |
| 下游 AS | `experiments/deep_active_sampling` 的 `_po` 权重可接同一 PO 残差 |

推荐默认生产配方：

```text
X_eval = both(raw, engineered)          # FE 共用坐标
gate = concept_or_joint_shift(X_eval)   # 显著才重校准
w = FSDS_block_share(pre, cur)
gold_idx = active_gold(B | PO, disagreement, |ψ|, w)
μ = HERO2(silver, hist_αβ, CV on stable_blocks(w))
```

---

## 6. 可跑原型

```bash
PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
# → results/hero_fsds_active_eval.md
```

对比：majority vote · HERO-1 · HERO-2(全特征 CV) · **HERO-2 + FSDS-stable CV** · **+ active gold**。  
在 concept/covariate 混合漂移的合成银标设定下，后两者应显示更低 |bias| 与 RMSE。

---

## 7. 结论（机会优先级）

1. **P0 — Active gold × HERO**：把 HERO 的随机金牌改成 FSDS/PO 加权主动路由（持续评测立刻变便宜、抗漂移）。  
2. **P1 — Shift-robust CV**：FSDS \(w\) 屏蔽不稳定块，避免 HERO-2 在漂移坐标上「降方差变加偏」。  
3. **P2 — Thompson 选银标臂**：多 LLM-as-judge / 多模型银标池下，用 FSDS-penalty TS 选本轮主臂，再喂 HERO 校准。  
4. **P3 — 与 FE 坐标统一**：检测、归因、评测、主动采样吃同一张 `both` 表（与 conventional FE 论证一致）。
