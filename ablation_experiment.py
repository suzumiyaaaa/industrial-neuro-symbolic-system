
from pathlib import Path
import pandas as pd

from sklearn.metrics import accuracy_score
from rules import rule_masks

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "data" / "test_predictions.csv"
)

# 定义规则触发条件
masks = rule_masks(df)
r1, r2 = masks["R1"], masks["R2"]

# 检查规则之间是否有冲突
assert not (r1 & r2).any(), "R1和R2存在触发冲突"


def apply_rules(use_r1, use_r2):
    predictions = df["model_prediction"].copy()

    if use_r1:
        predictions.loc[r1] = "sensor_drift"

    if use_r2:
        predictions.loc[r2] = "overheat"

    return predictions


experiments = {
    "Baseline": (False, False),
    "R1_Only": (True, False),
    "R2_Only": (False, True),
    "Full_Model": (True, True)
}

rows = []

for name, (use_r1, use_r2) in experiments.items():

    pred = apply_rules(use_r1, use_r2)
    original = df["model_prediction"]
    truth = df["label"]

    accuracy = accuracy_score(truth, pred)

    # 原始预测被修改的位置
    changed = pred != original

    # 原先错误，修正后正确
    fixed = (
        (original != truth)
        & (pred == truth)
    ).sum()

    # 原先正确，修正后错误
    new_errors = (
        (original == truth)
        & (pred != truth)
    ).sum()

    # 违反两条预设规则的样本数
    violations = (
        (r1 & (pred != "sensor_drift"))
        | (r2 & (pred != "overheat"))
    ).sum()

    rows.append({
        "method": name,
        "accuracy": round(accuracy, 4),
        "correct": int((pred == truth).sum()),
        "changed": int(changed.sum()),
        "fixed_errors": int(fixed),
        "new_errors": int(new_errors),
        "rule_violations": int(violations)
    })


result = pd.DataFrame(rows)

print("\n========== 实验04：消融实验 ==========")
print(result.to_string(index=False))

output = BASE_DIR / "data" / "ablation_results.csv"

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n实验完成！")
print("结果保存位置：", output)
