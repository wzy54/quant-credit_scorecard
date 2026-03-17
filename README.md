# 消费金融信用评分卡建模

基于 Kaggle Give Me Some Credit 数据集，模拟消费金融公司信用风险评估全流程，涵盖数据清洗、WOE 编码、特征筛选、Logistic 回归建模、评分卡转换及模型评估。

---

## 项目背景

信用评分卡是消费金融公司贷前审批的核心工具，用于量化客户违约概率并将其映射为直观分数，帮助业务部门制定差异化授信策略。本项目完整复现银行风控建模标准流程，验证评分卡在真实数据集上的有效性。

---

## 数据说明

- **来源**：[Kaggle - Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)
- **规模**：150,000 条客户记录，11 个字段
- **目标变量**：`SeriousDlqin2yrs`（2年内严重逾期，1=违约，0=正常）
- **违约率**：6.68%

| 字段 | 含义 |
|------|------|
| RevolvingUtilizationOfUnsecuredLines | 信用卡使用率 |
| age | 年龄 |
| NumberOfTime30-59DaysPastDueNotWorse | 逾期30-59天次数 |
| DebtRatio | 负债率 |
| MonthlyIncome | 月收入（约20%缺失） |
| NumberOfOpenCreditLinesAndLoans | 开放信用额度数 |
| NumberOfTimes90DaysLate | 逾期90天次数 |
| NumberRealEstateLoansOrLines | 房产贷款数 |
| NumberOfTime60-89DaysPastDueNotWorse | 逾期60-89天次数 |
| NumberOfDependents | 家属数量（约3%缺失） |

---

## 建模流程

### 1. 数据清洗
- `MonthlyIncome` 缺失值用中位数填充（约20%缺失）
- `NumberOfDependents` 缺失值填0（约3%缺失）
- 过滤 `age = 0` 的异常记录（1条）
- `RevolvingUtilizationOfUnsecuredLines` 截断至1（信用使用率不应超过100%）
- 逾期次数字段截断至10（96/98等明显为数据录入错误）

### 2. WOE 编码与 IV 值筛选

WOE（证据权重）将分类/连续变量转换为对数优势比，保证变量单调性和可解释性：

$$WOE_i = \ln\left(\frac{\text{坏样本占比}_i}{\text{好样本占比}_i}\right)$$

$$IV = \sum_{i}(\text{坏样本占比}_i - \text{好样本占比}_i) \times WOE_i$$

各特征 IV 值如下（IV > 0.02 保留）：

| 特征 | IV值 | 有效性 |
|------|------|--------|
| NumberOfTime30-59DaysPastDueNotWorse | 0.7405 | 强 |
| NumberOfTimes90DaysLate | 0.8375 | 强 |
| NumberOfTime60-89DaysPastDueNotWorse | 0.5724 | 强 |
| RevolvingUtilizationOfUnsecuredLines | — | 强 |
| DebtRatio | 0.0700 | 弱 |
| MonthlyIncome | 0.0691 | 弱 |
| NumberOfOpenCreditLinesAndLoans | 0.0754 | 弱 |
| NumberRealEstateLoansOrLines | 0.0554 | 弱 |
| NumberOfDependents | 0.0338 | 弱 |
| age | — | 弱 |

最终保留全部 10 个有效特征（IV > 0.02）。

### 3. 建模

- 算法：Logistic 回归（`C=0.1`，L2 正则）
- 划分：训练集 70% / 测试集 30%，按违约率分层抽样
- 选择 Logistic 而非树模型的原因：**可解释性**——每个特征对评分的贡献可直接向业务部门说明，符合监管要求

### 4. 评分卡转换

将模型输出概率映射为标准评分（基准分 600，PDO=20，基准 odds=1/19）：

$$\text{Score} = 600 - 20 \times \log_2(odds)$$

评分范围：449 ~ 653 分，正常客户均分 613，违约客户均分 557，差距 56 分。

---

## 模型结果

| 指标 | 数值 | 说明 |
|------|------|------|
| 训练集 AUC | 0.8570 | — |
| 测试集 AUC | 0.8573 | 好模型标准：> 0.75 |
| KS 值 | 0.5621 | 区分能力强：> 0.4 |
| PSI | 0.0001 | 模型稳定：< 0.1 |
| AUC 差值 | -0.0003 | 无过拟合：< 0.02 |

![模型评估结果](output/scorecard_result.png)

---

## 业务解读

**评分区间建议：**

| 评分区间 | 风险等级 | 建议策略 |
|----------|----------|----------|
| ≥ 620 | 低风险 | 优先放款，提升额度 |
| 580 ~ 619 | 中风险 | 正常审批，标准额度 |
| < 580 | 高风险 | 人工复核或拒绝 |

KS=0.56 意味着在最优切分点处，模型能将好坏客户的累计分布拉开 56 个百分点，具备较强的实际风控价值。

---

## 项目结构

```
credit-scorecard/
├── data/
│   └── cs-training.csv        # 原始数据（从 Kaggle 下载）
├── notebooks/
│   └── credit_scorecard.ipynb # 完整建模代码
├── output/
│   └── scorecard_result.png   # 模型评估图表
└── README.md
```

---

## 环境依赖

```bash
pip install pandas numpy matplotlib scikit-learn scorecardpy
```

---

## 参考资料

- [Kaggle - Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit)
- scorecardpy 文档：https://github.com/ShichenXie/scorecardpy
