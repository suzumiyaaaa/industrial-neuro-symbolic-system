"""Shared R1/R2 rule definitions for the app and experiments."""
from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

RULES = {
    "R1": {"name": "传感器漂移", "target": "sensor_drift", "conditions": {
        "主温度与备用温度之差 ≥ 15℃": lambda r: float(r["main_temp"]) - float(r["backup_temp"]) >= 15,
        "备用温度 ≤ 80℃": lambda r: float(r["backup_temp"]) <= 80,
        "设备负载 ≤ 0.70": lambda r: float(r["load"]) <= 0.70,
    }},
    "R2": {"name": "设备过热", "target": "overheat", "conditions": {
        "主温度 ≥ 85℃": lambda r: float(r["main_temp"]) >= 85,
        "备用温度 ≥ 85℃": lambda r: float(r["backup_temp"]) >= 85,
        "设备负载 ≥ 0.75": lambda r: float(r["load"]) >= 0.75,
    }},
}

def check_rules(row: Mapping) -> dict:
    result = {}
    for rule_id, rule in RULES.items():
        conditions = {name: bool(test(row)) for name, test in rule["conditions"].items()}
        result[rule_id] = {"name": rule["name"], "target": rule["target"],
                           "conditions": conditions, "triggered": all(conditions.values())}
    return result

def rule_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {key: df.apply(lambda row: check_rules(row)[key]["triggered"], axis=1) for key in RULES}

def apply_rules(row, prediction):
    checked = check_rules(row)
    for rule_id in RULES:
        if checked[rule_id]["triggered"]:
            return RULES[rule_id]["target"], rule_id
    return prediction, None

def apply_rules_frame(df: pd.DataFrame, predictions):
    return pd.Series([apply_rules(row, pred)[0] for (_, row), pred in zip(df.iterrows(), predictions)], index=df.index)
