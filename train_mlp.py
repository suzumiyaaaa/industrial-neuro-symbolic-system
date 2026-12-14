
from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 1. 读取数据
df = pd.read_csv(
    DATA_DIR / "industrial_sensor_data.csv"
)

rf_test = pd.read_csv(
    DATA_DIR / "test_predictions.csv"
)

features = [
    "main_temp",
    "backup_temp",
    "load",
    "vibration"
]

# 2. 复用随机森林的测试集索引
test_indices = rf_test["source_row_index"].astype(int)

assert test_indices.is_unique
assert test_indices.between(0, len(df) - 1).all()

test_df = df.loc[test_indices].copy()
train_df = df.drop(index=test_indices).copy()

assert test_df["label"].tolist() == rf_test["label"].tolist()

X_train = train_df[features]
y_train = train_df["label"]

X_test = test_df[features]
y_test = test_df["label"]

print("训练集：", len(X_train))
print("测试集：", len(X_test))

# 3. 创建MLP神经网络
# StandardScaler只在训练集上拟合，避免数据泄漏
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.01,
        learning_rate_init=0.001,
        max_iter=600,
        early_stopping=True,
        random_state=42
    )
)

# 4. 训练神经网络
model.fit(X_train, y_train)

# 5. 得到原始预测结果
pred_before = model.predict(X_test)

# 6. 定义符号逻辑约束
r1 = (
    (X_test["main_temp"] - X_test["backup_temp"] >= 15)
    & (X_test["backup_temp"] <= 80)
    & (X_test["load"] <= 0.70)
)

r2 = (
    (X_test["main_temp"] >= 85)
    & (X_test["backup_temp"] >= 85)
    & (X_test["load"] >= 0.75)
)

assert not (r1 & r2).any()

# 7. 应用规则修正
pred_after = pd.Series(
    pred_before,
    index=X_test.index
)

pred_after.loc[r1] = "sensor_drift"
pred_after.loc[r2] = "overheat"

# 8. 比较准确率
acc_before = accuracy_score(y_test, pred_before)
acc_after = accuracy_score(y_test, pred_after)

print("\n========== 实验05 ==========")
print(f"MLP准确率：{acc_before * 100:.2f}%")
print(f"MLP + Rules准确率：{acc_after * 100:.2f}%")

print(
    f"准确率变化："
    f"{(acc_after - acc_before) * 100:+.2f}个百分点"
)

# 9. 分析规则的修正效果
original = pd.Series(
    pred_before,
    index=X_test.index
)

changed = original != pred_after
truth = y_test

fixed = (
    changed
    & (original != truth)
    & (pred_after == truth)
).sum()

new_errors = (
    changed
    & (original == truth)
    & (pred_after != truth)
).sum()

print("\n修改预测数量：", int(changed.sum()))
print("成功修正错误：", int(fixed))
print("新引入错误：", int(new_errors))

# 10. 输出评价报告
labels = ["normal", "overheat", "sensor_drift"]

print("\nMLP原始混淆矩阵：")
print(confusion_matrix(
    y_test, pred_before, labels=labels
))

print("\n加入规则后的混淆矩阵：")
print(confusion_matrix(
    y_test, pred_after, labels=labels
))

print("\n加入规则后的分类报告：")
print(classification_report(
    y_test, pred_after, zero_division=0
))

# 11. 保存结果
result = test_df.copy()

result["mlp_prediction"] = pred_before
result["mlp_corrected"] = pred_after
result["prediction_changed"] = changed

result.to_csv(
    DATA_DIR / "mlp_constraint_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

joblib.dump(
    model,
    MODEL_DIR / "mlp_model.joblib"
)

print("\n实验05完成，结果已保存！")
