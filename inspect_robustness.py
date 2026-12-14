
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "data" / "robustness_details.csv"
)

# 计算每次测试的准确率变化
df["improvement_pp"] = (
    df["accuracy_after"] -
    df["accuracy_before"]
) * 100

print("\n===== 所有测试结果 =====")

print(
    df[[
        "scenario",
        "seed",
        "model",
        "accuracy_before",
        "accuracy_after",
        "improvement_pp",
        "fixed_errors",
        "new_errors"
    ]].round(4).to_string(index=False)
)

# 筛选加入规则后性能下降的情况
negative = df[df["improvement_pp"] < 0]

print("\n===== 逻辑约束导致准确率下降的测试 =====")

if negative.empty:
    print("没有发现准确率下降的测试")
else:
    print(
        negative[[
            "scenario",
            "seed",
            "model",
            "improvement_pp",
            "fixed_errors",
            "new_errors"
        ]].round(4).to_string(index=False)
    )

print("\n性能下降的测试次数：", len(negative))
