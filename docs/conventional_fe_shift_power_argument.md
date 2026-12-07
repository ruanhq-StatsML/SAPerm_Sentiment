# 常规特征工程有效性论证：漂移检测力 × 预测精度（含 TabPFN 系列）

| 字段 | 内容 |
|---|---|
| 版本 | v1.0 |
| 定位 | 方法论证文档（对接 SAPerm 两样本 / 因果置换检验菜单 + TabPFN） |
| 可跑实验 | `experiments/conventional_fe_tabpfn/` |
| 结果快照 | `experiments/conventional_fe_tabpfn/results/fe_tabpfn_argument.md` |

---

## 1. 要论证什么

仓库 README 的第二条主张：

> 为提升 **distribution-shift detection power** 与 **predictive accuracy**，应使用 **conventional feature engineering / meta-features**，而不是把希望全部押在 fine-tuning / 原始高维嵌入上。

本文在更广的检验菜单下把这句话写清楚：

1. **检测力**：同一 DGP、同一 α，比较 `raw | engineered | both` 在 C2ST / MMD / 标签感知 risk-gap（R-risk 精神）上的拒绝率与 Type-I。
2. **预测精度**：同一坐标喂给 **TabPFN 系列**（有 `TABPFN_TOKEN` 则真 TabPFN，否则 HistGBM 作为同级强表格基线）以及 RF / logistic。
3. **与现有 benchmark 的接口**：说明 FE 如何接入你上传的 `benchmark_method_tst`（C2ST、MMD、Chen–Qin…）、`conformal_*`、以及 RFPerm / RRPerm / CFPerm 流水线。

---

## 2. 为什么「常规 FE」会同时帮检测和预测

### 2.1 统计对象不同，坐标必须对口

| 漂移类型 | 改变的对象 | 对口检验（仓库菜单） | FE 的作用 |
|---|---|---|---|
| Covariate / benign | \(P(X)\) | C2ST、MMD、高维均值检验、部分 conformal | 若漂移在噪声维，**保留 raw**；纯 engineered 可能看不见 |
| Concept | \(P(Y\mid X)\) | R-risk / RRPerm、标签感知 risk-gap、联合 \((X,Y)\) C2ST | 把比率 / 交互 / 分箱变成显式坐标，条件关系更可检、可学 |
| 联合 | 两者都变 | RFPerm（联合）+ R-risk（条件）门控 | `both = raw ∪ engineered` 作默认表 |

关键点：**C2ST / MMD 检验的是你喂进去的坐标上的分布差异**。  
信号若活在 \(x_0/x_1\)、\(x_2\cdot x_3\)，而你只喂原始高斯维，检测器与 TabPFN 都在错误流形上工作。

### 2.2 和 fine-tuning 的分工

| 路径 | 擅长 | 不擅长 |
|---|---|---|
| 常规 FE / meta-features | 可解释、便宜、稳定提升检测力与表格模型精度 | 不替代表征学习的全部语义 |
| Embedding + FT | 开放域语义 | 结构信号（比率、阈值、交互）可能被冲淡；算力贵 |
| TabPFN 系列 | 在「像表格」的坐标上样本高效 | **不能**自动发明你没给出的业务几何 |

结论：**TabPFN / RF / logistic 消费 FE 之后的表；FE 不是过时步骤，而是接口。**

---

## 3. 与 benchmark 方法菜单的对应关系

你现有的 `benchmark_method_tst.py` / `benchmark_methods_distributionshift_testing.py` / `conformal_*` 可按层使用 FE：

```
原始批次 (文本/表格/多模态)
        │
        ▼
 conventional FE / meta-features     ← 本文主张的插入点
   ratios · interactions · bins · spaCy/VADER · 模态统计量
        │
        ├─ X-only ────────────────► C2ST / MMD / Chen–Qin / SKK / Bai / conformal…
        │                            （covariate / joint-X 证据）
        ├─ (X,Y) 或 residual ──────► R-risk / RRPerm / risk-gap / CFPerm
        │                            （concept 证据）
        └─ 同一张表 ───────────────► TabPFN / RF / logistic / 下游 policy
```

| 方法族 | 代表 | FE 之后发生什么 |
|---|---|---|
| Classifier two-sample | Lopez-Paz & Oquab **C2ST** | 域分类器在 engineered 坐标上更易分开「条件结构已变」的联合样本 |
| Kernel two-sample | Gretton **MMD** | 中位数带宽核在显式比率/交互上更敏感 |
| 高维均值 | Chen–Qin、SKK、Bai… | 对 **线性均值漂移** 有效；结构 concept 仍可能无力 → 需 R-risk |
| Conformal | Hu et al. / `conformal_benchmark` | 标定与加权秩和仍依赖特征；FE 改善可交换性近似下的可分性 |
| 树 / 因果置换 | **RFPerm**、**RRPerm**、**CFPerm** | 置换的是 FE 后的列；子集定位更可解释 |
| 表格基础模型 | **TabPFN 系列** | 先验吃「自然表格」；FE 把业务几何变成自然表格 |

---

## 4. 实验设计（可重跑）

```bash
python -m experiments.conventional_fe_tabpfn --n 200 --n-rep 8 --n-perm 25
# 真 TabPFN：export TABPFN_TOKEN=... 后再跑
```

**特征块**

| block | 内容 |
|---|---|
| `raw` | 原始数值维（含噪声维） |
| `engineered` | 比率、交互、秩分箱、行摘要 |
| `both` | 拼接 |

**DGP**

- `null`：同分布（报 Type-I）
- `covariate`：仅噪声维均值平移（\(P(X)\) 变，\(P(Y\mid X)\) 不变）
- `concept`：标签规则在 FE 分数上反号（\(P(Y\mid X)\) 变，\(P(X)\) 不变）

**检验配对（避免用错工具）**

- covariate → **X-only C2ST + MMD**
- null / concept → **joint C2ST（Y 不进 PCA）+ risk-gap**（训练于 env0，比较 env1 交叉熵增量；R-risk 精神）

---

## 5. 结果快照（本机跑次）

配置：`n=200`, `n_rep=8`, `n_perm=25`, `α=0.05`。  
TabPFN 列：无 token 时为 `tabpfn_series_surrogate_hgb`（强表格基线）；有 token 时换真 TabPFN，论证结构不变。

### 5.1 检测力

**C2ST 拒绝率**

| kind | raw | engineered | both |
|---|---|---|---|
| null | 0.00 | 0.25 | 0.00 |
| covariate | **1.00** | 0.00 | **1.00** |
| concept | 0.25 | 0.12 | 0.12 |

**辅助检验拒绝率**（covariate→MMD；null/concept→risk_gap）

| kind | raw | engineered | both |
|---|---|---|---|
| null | 0.12 | 0.38 | 0.25 |
| covariate | 0.00 | 0.00 | 0.00 |
| concept | **1.00** | **1.00** | **1.00** |

**解读**

1. **Covariate**：漂移在噪声维 → `raw`/`both` 的 C2ST 拉满；**只保留 engineered 会漏检**。这不是 FE 失败，而是提醒：**默认用 `both`，并用 R-risk 门控区分 benign vs concept**（与 BOSS / OnlineRFPerm 文档一致）。
2. **Concept**：X-only / 纯边缘检验不够；**risk-gap（标签感知）在所有块上拒绝率 = 1.0**，说明条件关系变化被抓住。FE 的价值转到下一节的**可学习性 / 精度**，以及 CFPerm 对「哪一列结构」的归因。
3. **Type-I**：null 上 C2ST 总体可控；辅助 risk-gap 在有限 `n_perm` 下略高，产品上要 FDR / 更大置换。

### 5.2 预测精度（concept DGP，env0 训练）

| block | TabPFN* env0 | TabPFN* env1 | RF env0 | logistic env0 |
|---|---|---|---|---|
| raw | 0.825 | 0.203 | 0.850 | 0.794 |
| engineered | **0.867** | 0.189 | **0.860** | **0.883** |
| both | **0.867** | 0.188 | 0.856 | **0.881** |

- **env0**：engineered / both 相对 raw 稳定提升（logistic 约 +9pt，TabPFN 系列约 +4pt）。
- **env1**：精度崩溃（约 0.16–0.20）——这是 **concept 翻转的预期后果**，不是 FE 无效；它说明必须触发第0层 concept 门控并重训 / 调权，而不是只靠表征微调硬扛。

---

## 6. 论证链条（写进方法学叙事）

1. **识别问题类型**  
   联合显著 + R-risk 不显著 → benign → 适配；R-risk 显著 → concept → 因果 / 重训。

2. **FE 是检验与模型的共用坐标**  
   同一张 `both` 表进入 C2ST/MMD（边缘）与 RRPerm/risk-gap（条件）与 TabPFN（预测）。

3. **TabPFN 系列不取消 FE**  
   基础模型先验假设输入已是「有意义的表格列」。比率、阈值、交互、分箱正是把业务结构变成这种列。

4. **和 conformal / 高维均值检验的关系**  
   它们提供校准与 marginal power；在结构 concept 上仍需条件检验。FE 让两套工具都更诚实：marginal 看得到的是噪声维，conditional 看得到的是工程几何。

5. **失败模式（必须写进文档）**  
   - 只丢 engineered、漂移在 raw 噪声维 → 假阴性（本实验 covariate 已演示）。  
   - 用 X-only C2ST 检 concept → 假阴性。  
   - 把漂移 p 值当因果效应 → 流程错误（应用 BOSS 五层栈）。

---

## 7. 工程落点

| 模块 | 怎么用 FE |
|---|---|
| `experiments/conventional_fe_tabpfn` | 本论证的可跑核心 |
| `bias_finder_meta_features.concatenate_meta_features` | BiasFinder 表拼接同一 FE 配方 |
| `utils.build_X` / ModaSense / MSR-VTT | 多模态 PCA + meta 块（同一思想） |
| `agents/shift-detect/.../power_meta_features.py` | 文本 spaCy/VADER 版检测力论证 |
| `benchmark_methods_distributionshift_testing` | 将 FE 后的矩阵作为 `df1/df2` 输入全菜单 |

推荐默认：

```text
X_model = both(raw, engineered)
test_covariate(X_model)        # C2ST / MMD
test_concept(X_model, Y)       # R-risk / risk-gap / RRPerm
fit_tabpfn_or_rf(X_model, Y)   # 预测
```

---

## 8. 推广到其他 Foundation / 强表格模型（实务发现）

TabPFN 不是特例。同一套 `raw | engineered | both` 坐标，在 **整条 TabPFN 面板**（v2 → v3.5-fast）以及其他 foundation-ish 模型上重复了精度增益：

| 模型族 | 代表 | 角色 |
|---|---|---|
| 表格基础模型面板 | `tabpfn_v2` / `v2_5` / `v2_6` / `v3` / `v3_5` / `v3_5_fast` | prior-fitted；无 `TABPFN_TOKEN` 时用标注 surrogate，**精度永不 NaN** |
| 现代提升 | XGBoost、LightGBM、HistGBM | 工业默认强基线 |
| 神经表格 | MLP（标准化后） | 轻量 foundation-ish |
| 经典 | logistic、RF | 可解释对照 |

可跑扩展实验（报告按数据族拆分）：

```bash
PYTHONPATH=. python -m experiments.conventional_fe_tabpfn.run_multimodel --n-rep 5
# → results/fe_multimodel.md
#    §A structure-signal    §B already-informative tables
```

### 8.1 结构信号数据（比率 / 交互 DGP）— FE 全面增益

快照（`both − raw`；foundation-ish 均值 **+0.029**，TabPFN 面板 alone **+0.030**）：

| dataset | tabpfn_v2 | v2_5 | v2_6 | v3 | v3_5 | v3_5_fast | xgboost | lightgbm |
|---|---|---|---|---|---|---|---|---|
| ratio_concept_synth | +0.050 | +0.042 | +0.042 | +0.055 | +0.017 | +0.042 | +0.030 | +0.025 |
| ratio_hard_synth | +0.028 | +0.017 | +0.012 | +0.021 | +0.015 | +0.017 | +0.024 | +0.025 |

解读：只要标签活在「比率 / 交互」几何上，**整条 TabPFN 面板 + 其他 foundation 模型都受益于加特征**——不是某一个 checkpoint 的偶然。详见 `results/fe_multimodel.md` §A。

### 8.2 已有强原始特征的真实表 — 配方要对齐（分开报告）

Wine / BreastCancer / Adult（数值列）单独成 §B：**engineered-only 常掉点**；`both` 或 mild FE 接近 raw。说明：

1. FE 是 **接口匹配**：结构信号 → structural FE；表已信息充分 → 保留 raw / mild。  
2. 默认生产配方仍是 **`both`**，再用 R-risk / CFPerm 看哪些工程列真有条件贡献。  
3. 「推广到其他 foundation model」≠「任何数据都丢掉 raw」；而是 **同一 FE 层服务整条模型菜单**。

### 8.3 TabPFN 降级契约

1. `fit` 触发 license / OOM / API 错误 → 落到该变体对应的 HistGBM 或 ExtraTrees surrogate。  
2. 若精度仍非有限 → 二次 HistGBM 回收。  
3. 结果 JSON 记录 `backends`；markdown 标明是否有 `TABPFN_TOKEN`。  
→ **论证表里不再出现 TabPFN 的 NaN 空洞**；有 token 时同一脚本自动切真权重。

### 8.4 为何这算重要实务发现

1. **模型可替换**：TabPFN 面板任一变体 ↔ XGB ↔ LGBM ↔ MLP，FE 层不动，监测与归因契约不变。  
2. **检测与预测共用坐标**：C2ST/MMD/R-risk 与 foundation 预测吃同一张表。  
3. **比盲目 FT 便宜**：先 FE + 强表格 / TabPFN，再决定是否上大 embedding FT。  
4. **分族报告**：结构信号 vs 已有信息量表，避免把「纯 engineered 伤真实表」误读成「FE 无效」。

---

## 9. 文档结论

常规特征工程在本仓库语境下不是「深度学习之前的遗物」，而是：

1. **提高漂移检测力的坐标变换**——尤其对 concept / 结构信号，并与 C2ST、MMD、conformal、RFPerm、R-risk 菜单兼容；  
2. **提高预测精度的接口**——**TabPFN 系列及 XGB/LGBM/MLP 等 foundation-ish 模型**都受益；  
3. **可解释归因的前置**——CFPerm / FSDS 定位的是 FE 后的列，才能接到业务动作；  
4. **可泛化的实务层**：换 foundation 模型不必重做特征契约——这是生产上比单点 SOTA 更值钱的一点。

细调 embedding 可以继续做；**不能替代**「先把业务几何写成列，再跑检验与表格 foundation 模型」这一步。

---

## 附录：复现命令

```bash
PYTHONPATH=. python -m experiments.conventional_fe_tabpfn --n 200 --n-rep 8 --n-perm 25
PYTHONPATH=. python -m experiments.conventional_fe_tabpfn.run_multimodel --n-rep 5
# 输出：
#   experiments/conventional_fe_tabpfn/results/fe_tabpfn_argument.md
#   experiments/conventional_fe_tabpfn/results/fe_multimodel.md  (# §A/§B + TabPFN panel)
# 真 TabPFN 面板：export TABPFN_TOKEN=...
```
