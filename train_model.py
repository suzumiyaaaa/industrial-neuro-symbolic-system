
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. 设置文件路径
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "industrial_sensor_data.csv"

# 2. 读取数据
df = pd.read_csv(DATA_PATH)

print("数据维度：", df.shape)
print("\n类别分布：")
print(df["label"].value_counts())

# 3. 定义输入特征和预测目标
features = [
    "main_temp",
    "backup_temp",
    "load",
    "vibration"
]

X = df[features]
y = df["label"]

# 4. 划分训练集和测试集
train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]

y_train = y.loc[train_idx]
y_test = y.loc[test_idx]

print("\n训练集数量：", len(X_train))
print("测试集数量：", len(X_test))

# 5. 创建随机森林分类器
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    min_samples_leaf=3,
    random_state=42
)

# 6. 训练模型
model.fit(X_train, y_train)

print("\n模型训练完成！")

# 7. 在测试集上预测
y_pred = model.predict(X_test)

# 8. 计算准确率
accuracy = accuracy_score(y_test, y_pred)

print("\n========== 实验02结果 ==========")
print(f"测试集准确率：{accuracy:.4f}")
print(f"测试集准确率：{accuracy * 100:.2f}%")

# 9. 输出分类评价报告
print("\n分类报告：")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 10. 输出混淆矩阵
labels = ["normal", "overheat", "sensor_drift"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n混淆矩阵：")
print("类别顺序：", labels)
print(cm)

# 11. 保存模型
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "random_forest.joblib"
)

# 12. 保存测试集预测结果
result = df.loc[test_idx, features + ["label"]].copy()

result["model_prediction"] = y_pred
result["model_confidence"] = (
    model.predict_proba(X_test).max(axis=1).round(4)
)

result.index.name = "source_row_index"

output_path = BASE_DIR / "data" / "test_predictions.csv"
result.to_csv(output_path, encoding="utf-8-sig")

print("\n模型和预测结果保存成功！")
print("预测文件：", output_path)
print("模型文件：", MODEL_DIR / "random_forest.joblib")
