# BOSS 直聘国际化增长因果机会论证技术文档

| 字段 | 内容 |
|---|---|
| 版本 | v1.1 |
| 定位 | 内部技术方案，面向增长算法 / 数据科学 / 实验平台团队 |
| 仓库映射 | SAPerm：RFPerm / OnlineRFPerm / RriskPerm / FSDS / CFPerm / PO-risk / online PFI |
| 目标 | 将**分布漂移检验、因果推断、约束 policy learning、OOD-as-Regularization 在线决策**组合成可落地的国际化增长机会论证系统 |

---

## 1. 背景与目标

国际化增长的核心问题不是「哪个市场流量涨了」，而是：

1. **机会发现**：哪些「国家 × 语言 × 岗位族 × 企业规模 × 渠道 × 人群」细分发生了真实的**条件关系变化**，而不是 benign / covariate shift？
2. **机会量化**：候选细分上，触达、信任建设、社交推荐等干预的**双边因果增量**是多少？能否迁移？是否满足公平与合规约束？
3. **机会决策**：在预算、溢出、护栏约束下，如何组合市场、分配处理强度、按什么顺序进入？
4. **机会监控**：上线后条件关系是否漂移？**保留多少历史策略 / 何时放开更新**？如何归因到可操作维度？

本方案将上述问题组织为 **五层机会栈 + 在线学习闭环**，并把现有方法按「估计目标」嵌入对应层，**禁止把漂移 p 值直接当因果结论**。

第 3–4 层额外嵌入 **OOD-as-Regularization** 视角：用决策相关的条件漂移半径（可由 PO-risk 估计）调节「沿用旧策略」与「更新策略」的权重，而不是给所有动作加同一个无关 OOD 分数。

---

## 2. 问题定义与因果对象

### 2.1 双边潜在结果

对细分 \(x\)，定义：

- 求职者侧 \(Y_S\)
- 雇主侧 \(Y_E\)
- 匹配侧 \(M\)（申请、面试、offer、入职、留存）

干预 \(T\) 可以是触达强度、认证 / 薪资透明、社交推荐、治理投入。条件平均处理效应：

\[
\tau_S(x)=E[Y_S(1)-Y_S(0)\mid X=x],\quad
\tau_E(x)=E[Y_E(1)-Y_E(0)\mid X=x],\quad
\tau_M(x)=E[M(1)-M(0)\mid X=x].
\]

机会价值：

\[
V(x)=N(x)\big[\alpha\tau_E(x)+\beta\tau_S(x)+\gamma\tau_M(x)+\delta\,\mathrm{spillover}(x)\big]-C(x)-\lambda R(x),
\]

其中 \(N(x)\) 为可触达规模，\(C(x)\) 为成本，\(R(x)\) 为合规 / 公平风险。

### 2.2 漂移类型与处理规则

| 类型 | 含义 | 处理 |
|---|---|---|
| Benign / covariate shift | \(P(X)\) 变、\(P(Y\mid X)\) 不变 | 低成本适配 / 校准，**不进入因果实验** |
| Concept drift | \(P(Y\mid X)\) 变 | 进入因果估计与实验确认 |
| 联合漂移 | 两者都变 | 先归因，再决定适配或实验 |

### 2.3 决策相关漂移（对接 OOD 正则）

对策略比较，真正要惩罚的不是全体动作共同经历的漂移，而是会改写相对损失差的部分。记参考期 / 目标期条件损失为 \(m_0,m_1\)，在目标人群 \(Q\) 与参考动作分布 \(\mu\) 下：

\[
\delta(x,a)=m_1(x,a)-m_0(x,a),\quad
r(x,a)=\delta(x,a)-E_\mu[\delta(x,A)\mid X=x],\quad
R_\perp=E_{Q\mu}[r(X,A)^2].
\]

候选策略 \(\pi\) 相对基线 \(b\) 的迁移偏差满足 \(\langle h_{\pi,b}, r\rangle\)，其中 \(h\) 是策略相对 \(\mu\) 的敏感度。因此：

- **正则强度**应对 \(\|r\|\)（或有覆盖的上界 \(U\)）与 \(\|h\|\) 相乘；
- 给「保留」和「更新」加**同一个** OOD 分数不会改变排序，必须随动作 / 策略变化；
- 平方损失双头融合的特例：\(w^2 R_{PO}\)，最优旧权重 \(w^*=V_1/(V_0+V_1+R_{PO})\)。

第 3–4 层用该结构做 **drift_gate / 刷新幅度**，第 0 层仍只输出漂移诊断。

---

## 3. 总体架构：五层机会栈 + 在线闭环

```
[第0层] 漂移预筛与归因
   RFPerm / OnlineRFPerm / RriskPerm / FSDS / CFPerm
        ↓ 候选池（drift_type、top_features、affected_subgroups）
[第1层] 因果估计
   DML / R-learner / X-learner / Causal Forest / GCF / BART·DeepMed
   重加权迁移 / 路径特定公平 / 重叠诊断
        ↓ CATE/GATE + 假设标注 + 公平可行性
[第2层] 实验确认
   EgoCluster / MultiEgoCluster / 两向随机化 / RBSD / 饱和设计 / 均衡效应 / 准实验
        ↓ 直接效应 + 溢出效应 + 负对照
[第3层] 约束 Policy Learning
   图约束 + 动作空间 + PO-risk / R_⊥ 惩罚 + 公平·护栏·预算
   （OOD-as-Regularization：决策敏感的漂移半径）
        ↓ 策略规则 + 实验建议 + 回退动作
[第4层] 上线监控与刷新
   OnlineRFPerm / R-risk 门控 / online PFI / PO-risk / Contextual MAB
   （延迟反馈下的半径 U_s + v_{s,t} → 更新幅度）
        ↓ 刷新信号 + 归因 + 保守回退
```

**原则**：每层只回答本层估计目标；跨层传递结构化对象（JSON schema），不传递「显著」二字当结论。

---

## 4. 模块详细设计

### 4.1 第0层：漂移预筛与归因

**输入**

- 按「国家 × 语言 × 岗位族 × 企业规模 × 渠道 × 推荐来源 × 月」切分的批次；
- 多语言嵌入 + 元特征（语言距离、签证难度、薪资、供需比、远程标志、文化距离、认证类型、社交背书强度等）。

**方法**

| 方法 | 作用 | 输出 |
|---|---|---|
| RFPerm / GBDTPerm | 联合分布 \(P(X,Y)\) 漂移检测 | `joint_p` |
| OnlineRFPerm | 流式批次检测 + 在线 FDR | `stream_p`、`refresh_signal` |
| RriskPerm | 隔离概念漂移，区分 benign / concept | `rrisk_p`、`drift_type` |
| FSDS（MMD-LOCO / RF 领域分类器 / 因果元学习器） | 特征级归因 | `top_features` |
| CFPerm + 子集定位 | 子群 / 内容单元归因 | `affected_subgroups` |

**门控规则**

| 条件 | 动作 |
|---|---|
| `joint_p < α` 且 `rrisk_p ≥ α` | benign / covariate → **适配队列** |
| `joint_p < α` 且 `rrisk_p < α` 且 `top_features` 可操作 | → **因果候选池** |
| 两者都不显著 | 保留监控 |
| `rrisk_p < α` 但 `joint_p ≥ α` | 优先检查标签 / 评分口径变化 |

**输出 schema**

```json
{
  "segment_id": "VN__logistics__SME__social_referral__2026Q1",
  "joint_p": 0.003,
  "rrisk_p": 0.012,
  "drift_type": "concept_drift",
  "top_features": ["salary_credibility", "fee_disclosure", "commute_distance"],
  "affected_subgroups": ["3线城市×日结×工友背书"],
  "action": "enter_causal_estimation"
}
```

**边界**：R-risk / 联合检验只产生**可操作优先级**，不是因果比例；禁止输出「某特征贡献 22%」类表述。

---

### 4.2 第1层：因果估计

**输入**：第0层候选池、历史实验 / 观察日志、图结构、公平属性。

**按估计目标选方法**

| 估计目标 | 方法 | 适用条件 | 输出 |
|---|---|---|---|
| 高维 CATE | DoubleML / R-learner | 重叠尚可、nuisance 灵活 | `tau_hat` + CI |
| 弱重叠 / 不均衡 | X-learner | 处理组 / 对照组不均衡 | 粗粒度 / 稳健 CATE |
| 异质性发现 | Causal Forest | 探索未知修饰因子 | 假设生成 |
| 连续处理 | GCF | 触达强度 / 认证深度连续 | CATE 曲线 |
| 中介机制 | BART / DeepMed | 拆直接 / 间接效应 | 机制拆解 |
| 迁移 | 重加权双重稳健 + 层次贝叶斯 | 选择忽略性 + 修饰因子稳定 + 重叠 | `transportable_GATE` |
| 公平 | 路径特定公平 + 跨侧约束 | 合法 / 非法路径拆分 | `feasible_flag` |

**关键诊断**

1. **重叠**：倾向得分分布、`overlap_score`；低重叠区域标记 `no_cate`。
2. **迁移**：源 / 目标 R-risk、修饰因子稳定性、支持重叠；不通过则禁止迁移。
3. **公平**：非法路径效应、护栏指标、正性违反标记。

**输出 schema**

```json
{
  "segment_id": "...",
  "estimand": "CATE",
  "tau_hat": 0.042,
  "ci": [0.018, 0.066],
  "overlap_score": 0.71,
  "transportability": {"status": "not_tested", "source": null},
  "fairness": {"illegal_path_effect": 0.004, "guardrail_ok": true},
  "assumptions": ["overlap_ok", "no_unobserved_confounding"],
  "action": "enter_experiment"
}
```

---

### 4.3 第2层：实验确认

**设计选择**

| 场景 | 设计 | 颗粒度 | 关键方法 |
|---|---|---|---|
| 触达只影响求职者、雇主池共享 | 雇主聚类随机化 | 雇主 / 雇主×岗位族 | EgoCluster / MultiEgoCluster + 图结构偏差校正 |
| 信任治理公共品 | 城市×岗位族聚类 | 城市×岗位族 | 饱和设计 + 剂量反应 |
| 市场进入、跨境流动低 | 市场级随机化 / 配对市场 | 国家×语言市场 | 配对 / 分层 + wild cluster bootstrap |
| 远程岗位跨市场共享 | 岗位族×远程聚类或 RBSD | 岗位族×时间片 | RBSD + 携带效应检验 |
| 单市场高度整合 | 均衡效应框架 | 市场内单位级 | 价格中介 + 增强设计 |
| 无法随机化 | 合成控制 / DID / RD / IV | 市场 / 区域 / 阈值 | 平行趋势 / 排他性 / 拟合诊断 |
| 求职者×雇主因子实验 | 两向随机化 | 求职者×雇主 | 双向聚类标准误 |

**负对照与证伪**

- NCO：非目标岗位申请率、无关品类曝光；
- NCE：假曝光图标、历史批次伪处理；
- 安慰剂时间：提前 / 推后上线；
- 敏感性：E-value、暴露阈值、聚类带宽。

**输出**：实验报告含直接效应、溢出效应、净双边效应、负对照结果、敏感性区间。

---

### 4.4 第3层：约束 Policy Learning

#### 4.4.1 目标

\[
\max_{\pi_\theta}
\mathbb{E}_{s\sim P}\Big[\sum_a \pi_\theta(a\mid s)\big(
\hat\tau(s,a)-\lambda\,\widehat{\mathrm{PO\text{-}risk}}(s,a)-\mu C(s,a)
\big)\Big]
\]

\[
\text{s.t.}\quad F_j(\pi_\theta)\le \epsilon_j,\quad j=1,\ldots,J.
\]

#### 4.4.2 约束清单

| 约束 | 形式 / 含义 |
|---|---|
| 图容量 / 社区预算 | \(\sum_{i\in c}\sum_a \pi(a\mid s_i)C(a)\le B_c\) |
| 边容量 / 匹配 | 二部图匹配约束 |
| 图平滑 | 相邻节点策略差异惩罚 |
| 溢出 | \(S_i=\sum_j w_{ij}D_j\le \bar S\)，或把溢出项写入目标 |
| 公平路径 | 非法路径效应 \(\le\epsilon_c\) |
| 护栏 | 求职者体验 / 雇主响应 / 投诉率阈值 |
| 重叠 | `overlap_mask` 强制回退 |
| 漂移门控 | `drift_gate ∈ {update, adapt, hold}` |

#### 4.4.3 OOD-as-Regularization（决策相关）

不要对所有动作加同一 OOD 标量。采用：

1. 用交叉拟合 PO / 三折伪结果估计决策相关漂移 \(\hat r\) 或分组 \(\widehat R_\perp\)；
2. 用有覆盖的上界 \(U\)（而非点估计截断）作为半径；
3. 惩罚项 \(\propto U\cdot\|h_{\pi,b}\|\)（或平方损失下的 \(w^2 R_{PO}\)）；
4. 若漂移方向已由近期数据学准，使用有向修正 \(\tilde r_t\)，只对残差 \(\rho_t\) 正则，避免长期压制合理更新。

**直觉**：条件漂移大 → 更应放开旧策略；同样漂移下近期估计不稳 → 更应保留历史。长尾细分尤其依赖后者。

#### 4.4.4 动作空间

- Slate ranking：Plackett-Luce / policy tree / slate bandit；
- Bipartite matching：整数规划 / 最大权重匹配 / LP 松弛；
- 连续剂量：GCF 曲线 + \(\arg\max_a\)；
- 两阶段：图约束候选生成 → 重排 / 匹配优化。

#### 4.4.5 接口（Python-like）

```python
class GraphConstrainedPolicyLearner:
    def fit(
        self, logs, graph, features, outcome, exposure,
        guardrail, fairness_attrs, cost, drift_diag, config,
    ): ...

    def predict(
        self, state_batch, graph_snapshot, budget, mode="constrained",
    ): ...

    def evaluate(self, policy, eval_logs, design="cluster_rct"): ...

    def monitor(self, new_batch, graph_snapshot, reference_batch): ...
```

**输出 schema**

```json
{
  "policy_rule": "...",
  "value_estimate": {"mean": 0.031, "ci": [0.012, 0.049]},
  "constraint_report": {
    "graph_capacity": "satisfied",
    "fairness_path_specific": "satisfied",
    "guardrail": "satisfied",
    "overlap": "ok"
  },
  "drift_gate": "update",
  "ood_regularization": {
    "R_perp_hat": 0.08,
    "radius_U": 0.15,
    "old_weight_w": 0.42,
    "note": "decision-relevant radius; not raw OOD score"
  },
  "attribution": {
    "top_features": ["salary_credibility"],
    "affected_subgroups": ["..."]
  },
  "recommended_experiment": {
    "design": "EgoCluster",
    "granularity": "employer_cluster"
  }
}
```

---

### 4.5 第4层：上线监控与刷新

**监控单元**：与第0 / 第2层 MultiEgoCluster 聚类层级对齐，避免跨簇溢出污染归因。

**方法**

| 方法 | 作用 | 触发动作 |
|---|---|---|
| OnlineRFPerm | 流式联合分布检测 + FDR | `stream_p < α` → 预警 |
| RriskPerm 在线化 | 条件关系漂移 | `rrisk_p < α` → 策略复审 |
| online PFI | 特征重要性演化 | 重要性突变 → 归因 |
| PO-risk / online bootstrap | 高风险子群不确定性 | 风险上升 → 增加评测预算 |
| CFPerm | prompt / embedding / 内容归因 | 定位到可操作维度 |
| Contextual MAB | 刷新收益 vs 成本 | 调度重训 / 影子模型 |

**刷新规则（含延迟反馈）**

记最近标签已返回窗口为 \(s\)，决策时刻为 \(t\)：

\[
\rho_{t\mid s}=U_s+v_{s,t},
\]

其中 \(U_s\) 是对 \(\|r_s\|\) 的统计上界，\(v_{s,t}\) 是标签延迟带来的不可消除变化预算。

| 信号 | 动作 |
|---|---|
| R-risk 显著且 \(U_s\) 大 | 策略复审 / 降低旧权重 \(w\) / 重训 |
| 仅 benign shift | 适配 / 校准（不重做因果） |
| 高风险子群 PO-risk 上升 | 定向数据增强 / 重加权 |
| 携带效应显著 | 延长 washout 或回退市场级设计 |
| \(U_s\) 小但 \(v_{s,t}\) 大 | 保守 hold，等待标签成熟 |

**验收关注点（相对纯经验调参）**

- 同一标签延迟、同一更新预算下的累计预测 / 策略误差；
- 漂移后恢复所需批数；
- 长尾组相对基线的误差增量（fairness constraint 落点）。

---

## 5. 与 SAPerm 仓库的方法落点

| 层级 | 仓库内可复用入口（示意） | 说明 |
|---|---|---|
| L0 联合漂移 | `benchmark_methods*`、RFPerm / OnlineRFPerm 相关实验 | 批次 / 流式 joint 检验 |
| L0 概念漂移 | R-risk / RRPerm、`experiments/synth_site_drivers` | 隔离 \(P(Y\mid X)\) |
| L0 归因 | FSDS、CFPerm、`OOD_vimp_wrapper.py`、`experiments/deep_active_sampling/ood_vimp.py` | 特征 / 子群 / PO 残差 |
| L3–L4 PO 正则 | `pseudo_outcome` / `po_risk` / `po_risk_index` | 决策相关权重与半径原料 |
| L4 特征演化 | `onlinePFI.py` | 在线置换重要性 |
| L4 主动加深评测 | `experiments/deep_active_sampling` | PO 加权查询 |

新增产品化代码建议落在独立服务仓；本仓库继续作为**统计方法与实验复现**底座，通过稳定 JSON schema 对接。

---

## 6. 实施路线图

| 阶段 | 交付物 | 验收指标 |
|---|---|---|
| P0 数据与埋点 | 批次切分 schema、元特征表、图快照 | 数据覆盖率 ≥ 95% |
| P1 预筛与归因 | RFPerm / RriskPerm / FSDS / CFPerm pipeline | 候选池 precision@20 ≥ 0.6 |
| P2 因果估计 | DML / GCF / 迁移 / 公平模块 | 重叠诊断报告、CATE CI 覆盖率 |
| P3 实验平台 | EgoCluster / RBSD / 两向随机化模板 | 溢出估计误差 ≤ 20% |
| P4 Policy Learning | 图约束 learner + PO/OOD 正则 + 约束报告 | 约束违反率 ≤ 5% |
| P5 在线监控 | OnlineRFPerm + online PFI + PO-risk 看板 + 延迟半径 | MTTD ≤ 30min，误报率 ≤ 10% |

阶段顺序固定；并行度与排期由项目负责人按资源决定，本文不绑定日历承诺。

---

## 7. 评估与验收标准

| 层 | 指标 |
|---|---|
| 预筛 | 候选池召回率、FDR、归因稳定性（bootstrap top features 一致率） |
| 因果 | CATE 区间覆盖率、重叠诊断通过率、迁移证伪通过率、公平约束违反率 |
| 实验 | 溢出估计偏差、负对照通过率、MDE 与设计效应 |
| Policy | 约束违反率、策略价值 CI、护栏、**相对「近期 MSE 调权」的增量** |
| 监控 | MTTD、误报率、刷新后恢复幅度、归因 top-3 命中率、长尾组超额误差 |

---

## 8. 风险与边界

1. **漂移分解不可完全解耦**：输出是可操作优先级，不是因果比例。
2. **R-risk 不是因果识别**：batch 对比中的差异是统计差异；因果结论必须来自第1 / 2层。
3. **正性违反**：低重叠区域不输出细粒度 CATE / policy，强制回退。
4. **GCF 外推**：无重叠剂量区域不 interpolate；单调性需上线验证。
5. **RBSD** 只估短期：携带效应强时结论不可靠。
6. **均衡效应框架**结构假设强：结论标注「均衡校正」，不与其他 ATE 直接比较。
7. **公平约束**：路径特定效应依赖因果图；中介无未观测混杂需敏感性分析。
8. **标签延迟**：用长期留存 / 投诉率做护栏；半径用 \(U_s+v_{s,t}\)，避免用申请量高估机会。
9. **PO 点估计低估半径**：正则强度必须用有覆盖的上界，不能直接截断 \(\widehat R\) 开方。
10. **格子饱和时**：完整有向漂移修正可能退化为「直接用最近一期相对损失」；方法学收益应主张在高维 / 部分反馈 / 长尾结构设定。

---

## 9. 附录：方法—环节映射表

| 环节 | 方法 | 解决什么 | 关键假设 / 局限 |
|---|---|---|---|
| 预筛 | RFPerm / OnlineRFPerm | 联合分布漂移 | 验证集定义良好 |
| 预筛 | RriskPerm | 条件关系漂移 | 正交性；不保证精确校准 |
| 归因 | FSDS / CFPerm | 特征 / 子群定位 | 不可完全解耦 |
| CATE | DML / R-learner | 高维条件效应 | 重叠、正交 |
| 弱重叠 | X-learner | 不均衡 | 结局 / 处理模型 |
| 连续处理 | GCF | 剂量反应异质性 | 重叠、平滑 |
| 中介 | BART / DeepMed | 直接 / 间接效应 | 中介无混杂 |
| 迁移 | 重加权双重稳健 | 源→目标 | 选择忽略性、修饰因子稳定 |
| 溢出 | EgoCluster / MultiEgoCluster | 聚类 ATE + 偏差校正 | 二分图、残余边可估 |
| 时间交替 | RBSD | 短期直接效应 | 携带效应可刻画 |
| 整合市场 | 均衡效应框架 | 溢出校正 | 价格中介、市场力量衰减 |
| 组合 | 约束 policy learning | 预算 / 公平 / 溢出 | 优化器可外置 |
| 正则 | PO-risk / \(R_\perp\) / \(w^2 R_{PO}\) | 决策相关漂移惩罚 | 需上界而非裸点估计 |
| 监控 | OnlineRFPerm / online PFI / PO-risk | 刷新与归因 | 流式校准、FDR、延迟 |

---

## 10. 文档结论

本方案把

**漂移预筛 → 因果估计 → 实验确认 → 约束 policy learning（含 OOD-as-Regularization）→ 在线监控**

串成闭环：

- RFPerm / OnlineRFPerm / RriskPerm / FSDS / CFPerm：**发现与归因**；
- DML / GCF / 中介 / 迁移 / 公平：**量化**；
- EgoCluster / 两向随机化 / RBSD / 均衡效应：**确认**；
- 图约束 policy learning + 决策相关 PO / \(R_\perp\) 半径：**组合决策与更新幅度**；
- OnlineRFPerm / online PFI / PO-risk：**上线刷新**。

各层接口明确、假设标注清晰、边界可控，可直接进入 **P0 数据准备** 与 **P1 预筛 pipeline** 建设。
