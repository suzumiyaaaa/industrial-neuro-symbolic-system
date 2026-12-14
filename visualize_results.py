
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# 读取实验06的数据
summary = pd.read_csv(
    DATA_DIR / "robustness_summary.csv"
)

details = pd.read_csv(
    DATA_DIR / "robustness_details.csv"
)

# 固定显示顺序
groups = [
    ("standard", "MLP", "Standard MLP"),
    ("standard", "RF", "Standard RF"),
    ("high_noise", "MLP", "Noise MLP"),
    ("high_noise", "RF", "Noise RF"),
    ("weak_drift", "MLP", "Drift MLP"),
    ("weak_drift", "RF", "Drift RF"),
]

lookup = summary.set_index(["scenario", "model"])

names = [name for _, _, name in groups]

before = [
    lookup.loc[(s, m), "accuracy_before"] * 100
    for s, m, _ in groups
]

after = [
    lookup.loc[(s, m), "accuracy_after"] * 100
    for s, m, _ in groups
]

fixed = [
    lookup.loc[(s, m), "fixed_errors"]
    for s, m, _ in groups
]

new_errors = [
    lookup.loc[(s, m), "new_errors"]
    for s, m, _ in groups
]

x = np.arange(len(groups))
width = 0.36

# 图1：准确率对比
fig, ax = plt.subplots(figsize=(11, 5))

bars1 = ax.bar(
    x - width / 2, before, width,
    label="Before Rules"
)

bars2 = ax.bar(
    x + width / 2, after, width,
    label="After Rules"
)

ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy Before and After Logical Constraints")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15)
ax.set_ylim(0, 105)
ax.legend()

ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=8)
ax.bar_label(bars2, fmt="%.2f", padding=3, fontsize=8)

fig.tight_layout()
fig.savefig(
    FIG_DIR / "accuracy_comparison.png",
    dpi=300
)
plt.close(fig)

# 图2：成功修正与新增错误
fig, ax = plt.subplots(figsize=(11, 5))

bars1 = ax.bar(
    x - width / 2, fixed, width,
    label="Corrected Errors"
)

bars2 = ax.bar(
    x + width / 2, new_errors, width,
    label="New Errors"
)

ax.set_ylabel("Number of Samples")
ax.set_title("Benefits and Risks of Logical Constraints")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15)
ax.legend()

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

fig.tight_layout()
fig.savefig(
    FIG_DIR / "correction_analysis.png",
    dpi=300
)
plt.close(fig)

# 图3所需统计：五次测试间的变化幅度
details["improvement_pp"] = (
    details["accuracy_after"]
    - details["accuracy_before"]
) * 100

statistics = details.groupby(
    ["scenario", "model"]
).agg(
    test_runs=("seed", "count"),
    mean_improvement_pp=("improvement_pp", "mean"),
    std_improvement_pp=("improvement_pp", "std"),
    min_improvement_pp=("improvement_pp", "min"),
    max_improvement_pp=("improvement_pp", "max")
).reset_index()

statistics.to_csv(
    DATA_DIR / "robustness_statistics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 实验07：统计分析 ==========")
print(statistics.round(4).to_string(index=False))

print("\n图片已生成：")
print(FIG_DIR / "accuracy_comparison.png")
print(FIG_DIR / "correction_analysis.png")
print("\n统计数据已保存：")
print(DATA_DIR / "robustness_statistics.csv")
