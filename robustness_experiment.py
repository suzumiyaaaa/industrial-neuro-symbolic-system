
from pathlib import Path
import random

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from rules import apply_rules_frame

BASE_DIR = Path(__file__).resolve().parent

FEATURES = [
    "main_temp",
    "backup_temp",
    "load",
    "vibration"
]

# 读取已经训练好的模型，不重新训练
models = {
    "RF": joblib.load(
        BASE_DIR / "models" / "random_forest.joblib"
    ),
    "MLP": joblib.load(
        BASE_DIR / "models" / "mlp_model.joblib"
    )
}


# 1. 生成独立模拟数据
def generate_test_data(
    seed,
    sensor_noise=2,
    drift_mean=25,
    drift_sd=5
):
    rng = random.Random(seed)
    rows = []

    def sample(mean, std, low, high):
        value = rng.gauss(mean, std)
        return max(low, min(high, value))

    for label in ["normal", "overheat", "sensor_drift"]:
        for _ in range(200):

            if label == "normal":
                true_temp = sample(65, 8, 40, 90)
                load = sample(0.48, 0.15, 0, 1)
                vibration = sample(3.0, 1.2, 0, 10)

            elif label == "overheat":
                true_temp = sample(90, 6, 70, 110)
                load = sample(0.85, 0.12, 0, 1)
                vibration = sample(6.8, 1.1, 0, 10)

            else:
                true_temp = sample(67, 7, 40, 90)
                load = sample(0.45, 0.15, 0, 1)
                vibration = sample(2.8, 1.0, 0, 10)

            main_temp = true_temp + rng.gauss(
                0, sensor_noise
            )
            backup_temp = true_temp + rng.gauss(
                0, sensor_noise
            )

            if label == "sensor_drift":
                main_temp += rng.gauss(
                    drift_mean, drift_sd
                )

            rows.append({
                "main_temp": round(main_temp, 2),
                "backup_temp": round(backup_temp, 2),
                "load": round(load, 3),
                "vibration": round(vibration, 2),
                "label": label
            })

    rng.shuffle(rows)
    return pd.DataFrame(rows)


# 2. 应用符号规则
def apply_rules(df, original_predictions):
    return apply_rules_frame(df, original_predictions)


# 3. 定义测试场景
scenarios = {
    "standard": {
        "sensor_noise": 2,
        "drift_mean": 25,
        "drift_sd": 5
    },
    "high_noise": {
        "sensor_noise": 6,
        "drift_mean": 25,
        "drift_sd": 5
    },
    "weak_drift": {
        "sensor_noise": 2,
        "drift_mean": 12,
        "drift_sd": 4
    }
}

results = []

# 4. 使用五个新种子测试
for scenario_name, params in scenarios.items():

    for seed in [3101, 3102, 3103, 3104, 3105]:

        df = generate_test_data(
            seed=seed,
            **params
        )

        X = df[FEATURES]
        y = df["label"]

        for model_name, model in models.items():

            before = pd.Series(
                model.predict(X),
                index=df.index
            )

            after = apply_rules(df, before)

            fixed = (
                (before != y)
                & (after == y)
            ).sum()

            new_errors = (
                (before == y)
                & (after != y)
            ).sum()

            results.append({
                "scenario": scenario_name,
                "seed": seed,
                "model": model_name,
                "accuracy_before": accuracy_score(
                    y, before
                ),
                "accuracy_after": accuracy_score(
                    y, after
                ),
                "fixed_errors": int(fixed),
                "new_errors": int(new_errors)
            })


# 5. 汇总结果
result_df = pd.DataFrame(results)

summary = result_df.groupby(
    ["scenario", "model"]
).agg(
    accuracy_before=("accuracy_before", "mean"),
    accuracy_after=("accuracy_after", "mean"),
    fixed_errors=("fixed_errors", "sum"),
    new_errors=("new_errors", "sum")
).reset_index()

summary["improvement_pp"] = (
    summary["accuracy_after"]
    - summary["accuracy_before"]
) * 100

print("\n========== 实验06：鲁棒性实验 ==========")

print(summary.round(4).to_string(index=False))


# 6. 保存结果
output_dir = BASE_DIR / "data"

result_df.to_csv(
    output_dir / "robustness_details.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    output_dir / "robustness_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n实验06完成！")
print("已保存详细结果与汇总结果。")


# ==============================
# 实验08：高噪声环境下的规则误修正分析
# ==============================

error_records = []

for seed in [3101, 3102, 3103, 3104, 3105]:

    df = generate_test_data(
        seed=seed,
        **scenarios["high_noise"]
    )

    from rules import rule_masks
    masks = rule_masks(df)
    r1, r2 = masks["R1"], masks["R2"]

    for model_name, model in models.items():

        before = pd.Series(
            model.predict(df[FEATURES]),
            index=df.index
        )

        after = apply_rules(df, before)

        # 原本正确，但加入规则后错误
        new_errors = (
            (before == df["label"])
            & (after != df["label"])
        )

        for idx in df.index[new_errors]:

            rule = "R1" if r1.loc[idx] else (
                "R2" if r2.loc[idx] else "Unknown"
            )

            error_records.append({
                "seed": seed,
                "model": model_name,
                "rule": rule,
                "true_label": df.loc[idx, "label"],
                "before": before.loc[idx],
                "after": after.loc[idx],
                "main_temp": df.loc[idx, "main_temp"],
                "backup_temp": df.loc[idx, "backup_temp"],
                "load": df.loc[idx, "load"]
            })


errors = pd.DataFrame(error_records)

print("\n========== 规则误修正分析 ==========")

if errors.empty:
    print("没有发现新增错误")
else:
    print("\n各规则引入的错误数量：")
    print(
        errors.groupby(["model", "rule"]).size()
    )

    print("\n被误修正样本的真实类别：")
    print(
        pd.crosstab(
            errors["rule"],
            errors["true_label"]
        )
    )

    output = (
        BASE_DIR / "data" / "rule_failure_analysis.csv"
    )

    errors.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n错误样本已保存：", output)
