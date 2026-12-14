
import csv
import os
import random
from collections import Counter

# 固定随机种子，保证实验可以复现
rng = random.Random(2026)

# 每类生成200条，共600条数据
n_per_class = 200

data = []

def sample(mean, std, low, high):
    """生成具有一定随机波动的数据"""
    value = rng.gauss(mean, std)
    return max(low, min(high, value))


for label in ["normal", "overheat", "sensor_drift"]:
    for _ in range(n_per_class):

        if label == "normal":
            # 正常运行
            true_temp = sample(65, 8, 40, 90)
            load = sample(0.48, 0.15, 0, 1)
            vibration = sample(3.0, 1.2, 0, 10)

        elif label == "overheat":
            # 设备真实过热
            true_temp = sample(90, 6, 70, 110)
            load = sample(0.85, 0.12, 0, 1)
            vibration = sample(6.8, 1.1, 0, 10)

        else:
            # 主温度传感器发生正向漂移
            true_temp = sample(67, 7, 40, 90)
            load = sample(0.45, 0.15, 0, 1)
            vibration = sample(2.8, 1.0, 0, 10)

        # 模拟两个温度传感器
        main_temp = true_temp + rng.gauss(0, 2)
        backup_temp = true_temp + rng.gauss(0, 2)

        if label == "sensor_drift":
            main_temp += rng.gauss(25, 5)

        data.append({
            "main_temp": round(main_temp, 2),
            "backup_temp": round(backup_temp, 2),
            "load": round(load, 3),
            "vibration": round(vibration, 2),
            "label": label
        })


# 打乱数据顺序
rng.shuffle(data)

# 创建数据文件夹
os.makedirs("data", exist_ok=True)

# 保存CSV
file_path = "data/industrial_sensor_data.csv"

with open(file_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)


# 检查生成结果
print("数据生成成功！")
print("总样本数：", len(data))
print("类别分布：", dict(Counter(row["label"] for row in data)))
print("保存位置：", os.path.abspath(file_path))

print("\n前5条数据：")
for row in data[:5]:
    print(row)
