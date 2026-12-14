
from pathlib import Path
import pandas as pd
from rules import apply_rules

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ===========================
# 1. 读取实验02预测结果
# ===========================

BASE_DIR = Path(__file__).resolve().parent

input_path = BASE_DIR / "data" / "test_predictions.csv"

df = pd.read_csv(input_path)

print("成功读取实验02预测结果")
print("测试样本数：", len(df))


# ===========================
# 2. 定义符号逻辑规则
# ===========================

def apply_logic_constraints(row):
    prediction, triggered = apply_rules(row, row["model_prediction"])
    return prediction, f"{triggered}_{'sensor_drift' if triggered == 'R1' else 'overheat'}" if triggered else "no_rule"


# ===========================
# 3. 对测试集应用逻辑约束
# ===========================

results = df.apply(
    apply_logic_constraints,
    axis=1,
    result_type="expand"
)

df["corrected_prediction"] = results[0]
df["triggered_rule"] = results[1]

df["prediction_changed"] = (
    df["model_prediction"] != df["corrected_prediction"]
)


# ===========================
# 4. 计算约束前后的准确率
# ===========================

y_true = df["label"]

y_before = df["model_prediction"]
y_after = df["corrected_prediction"]

acc_before = accuracy_score(y_true, y_before)
acc_after = accuracy_score(y_true, y_after)

print("\n========== 实验03结果 ==========")

print(f"约束前准确率：{acc_before * 100:.2f}%")
print(f"约束后准确率：{acc_after * 100:.2f}%")

print(
    f"准确率变化：{(acc_after - acc_before) * 100:+.2f}个百分点"
)


# ===========================
# 5. 分析规则修正情况
# ===========================

changed = df[df["prediction_changed"]].copy()

fixed_errors = (
    (changed["model_prediction"] != changed["label"])
    & (changed["corrected_prediction"] == changed["label"])
).sum()

new_errors = (
    (changed["model_prediction"] == changed["label"])
    & (changed["corrected_prediction"] != changed["label"])
).sum()

print("\n========== 规则修正分析 ==========")

print("规则触发数量：")
print(df["triggered_rule"].value_counts())

print("\n实际修改预测数量：", len(changed))
print("成功修正的错误：", fixed_errors)
print("新引入的错误：", new_errors)

# ===========================
# 6. 输出新的分类报告
# ===========================

print("\n========== 约束后分类报告 ==========")

print(classification_report(
    y_true,
    y_after,
    zero_division=0
))

labels = ["normal", "overheat", "sensor_drift"]

print("\n约束后混淆矩阵：")
print("类别顺序：", labels)

print(confusion_matrix(
    y_true,
    y_after,
    labels=labels
))


# ===========================
# 7. 保存实验结果
# ===========================

output_path = (
    BASE_DIR / "data" / "constraint_comparison.csv"
)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n实验03完成！")
print("结果保存位置：", output_path)

if len(changed) > 0:
    print("\n被修改的预测样本：")
    print(changed[
        [
            "main_temp",
            "backup_temp",
            "load",
            "label",
            "model_prediction",
            "corrected_prediction",
            "triggered_rule"
        ]
    ].to_string(index=False))
