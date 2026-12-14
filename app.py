
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
from rules import check_rules, apply_rules, rule_masks

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

FEATURES = [
    "main_temp",
    "backup_temp",
    "load",
    "vibration"
]

LABELS = {
    "normal": "正常运行",
    "overheat": "设备过热",
    "sensor_drift": "传感器漂移"
}

ADVICE = {
    "normal": (
        "建议继续运行并定期监测温度、负载和振动。"
    ),
    "overheat": (
        "建议降低设备负载，复核温度读数，"
        "并通知相关人员检查设备。"
    ),
    "sensor_drift": (
        "建议检查主、备用温度传感器和采集链路，"
        "必要时安排传感器校准。"
    )
}

st.set_page_config(
    page_title="工业神经符号异常识别系统",
    page_icon="⚙️",
    layout="wide"
)
st.markdown("""<style>.block-container{max-width:1840px;padding-top:1.2rem;padding-bottom:1rem} [data-testid="stMetric"]{padding:.45rem .65rem}</style>""", unsafe_allow_html=True)


@st.cache_data
def read_data(filename):
    return pd.read_csv(DATA / filename)


@st.cache_resource
def load_models():
    return {
        "MLP": joblib.load(
            MODELS / "mlp_model.joblib"
        ),
        "Random Forest": joblib.load(
            MODELS / "random_forest.joblib"
        )
    }


# ================================
# 一、符号逻辑规则
# ================================

# ================================
# 二、规则一致性与正确性统计
# ================================

def calculate_metrics(df, before_col, after_col):
    truth = df["label"]
    before = df[before_col]
    after = df[after_col]

    main = df["main_temp"]
    backup = df["backup_temp"]
    load = df["load"]

    masks = rule_masks(df)
    r1, r2 = masks["R1"], masks["R2"]

    def count_violations(pred):
        violations = (
            (r1 & (pred != "sensor_drift"))
            | (r2 & (pred != "overheat"))
        )
        return int(violations.sum())

    changed = before != after

    fixed = (
        (before != truth)
        & (after == truth)
    ).sum()

    introduced = (
        (before == truth)
        & (after != truth)
    ).sum()

    n = len(df)

    return {
        "accuracy_before": (before == truth).mean() * 100,
        "accuracy_after": (after == truth).mean() * 100,
        "violations_before": count_violations(before),
        "violations_after": count_violations(after),
        "rule_coverage": float((r1 | r2).mean() * 100),
        "missed_anomalies": int(((truth != "normal") & (after == "normal")).sum()),
        "violation_rate_before":
            count_violations(before) / n * 100,
        "violation_rate_after":
            count_violations(after) / n * 100,
        "changed": int(changed.sum()),
        "fixed": int(fixed),
        "introduced": int(introduced),
        "n": n
    }


# ================================
# 三、绘制规则卡片
# ================================

def rule_card(rule_id, rule):
    with st.container(border=True):
        st.markdown(
            f"#### {rule_id}：{rule['name']}"
        )

        if rule["triggered"]:
            st.success("当前输入满足该规则")
        else:
            st.info("当前输入不满足该规则")

        for text, passed in rule["conditions"].items():
            symbol = "✅" if passed else "❌"
            st.write(f"{symbol} {text}")


# ================================
# 四、读取已有模型与实验数据
# ================================

try:
    models = load_models()

    rf_df = read_data("constraint_comparison.csv")
    mlp_df = read_data("mlp_constraint_comparison.csv")
    ablation = read_data("ablation_results.csv")
    robustness = read_data("robustness_summary.csv")
    details = read_data("robustness_details.csv")
    failures = read_data("rule_failure_analysis.csv")
    dataset = read_data("industrial_sensor_data.csv")

except Exception as exc:
    st.error(f"读取模型或实验数据失败：{exc}")
    st.info(
        "请检查 models 文件夹和 data 文件夹，"
        "确认模型及 CSV 文件存在。"
    )
    st.stop()


rf_metrics = calculate_metrics(
    rf_df,
    "model_prediction",
    "corrected_prediction"
)

mlp_metrics = calculate_metrics(
    mlp_df,
    "mlp_prediction",
    "mlp_corrected"
)


# ================================
# 五、页面标题
# ================================

st.title("⚙️ 工业设备神经符号异常识别系统")

st.caption(
    "SENSA-inspired Neuro-Symbolic Prototype "
    "| 工业设备模拟实验与逻辑约束分析平台"
)

st.warning(
    "本系统仅用于课程模拟实验。"
    "设备状态及决策建议不应用于真实工业控制。",
    icon="⚠️"
)

tabs = st.tabs([
    "📊 系统总览",
    "🧠 实时异常识别",
    "📈 实验结果",
    "✅ 正确性与一致性",
    "🛡️ 鲁棒性分析"
])


# ================================
# 页面1：系统总览
# ================================

with tabs[0]:

    st.subheader("系统核心指标")

    a, b, c, d = st.columns(4)

    a.metric("模拟数据", len(dataset))

    b.metric(
        "RF + Rules",
        f"{rf_metrics['accuracy_after']:.2f}%"
    )

    c.metric(
        "MLP + Rules",
        f"{mlp_metrics['accuracy_after']:.2f}%"
    )

    d.metric(
        "初始测试成功修正",
        mlp_metrics["fixed"]
    )

    st.subheader("模型预测准确率")

    chart_df = pd.DataFrame({
        "模型": [
            "RF",
            "RF + Rules",
            "MLP",
            "MLP + Rules"
        ],
        "准确率 (%)": [
            rf_metrics["accuracy_before"],
            rf_metrics["accuracy_after"],
            mlp_metrics["accuracy_before"],
            mlp_metrics["accuracy_after"]
        ]
    })

    st.bar_chart(
        chart_df.set_index("模型"),
        y="准确率 (%)"
    )

    st.info(
        "以上结果来自 120 条模拟测试样本，"
        "MLP 和随机森林使用同一批测试数据。"
    )


# ================================
# 页面2：实时异常识别
# ================================

with tabs[1]:

    st.subheader("交互式设备异常识别")

    model_name = st.selectbox(
        "选择基础预测模型",
        list(models.keys())
    )

    # 优先选择一条RF发生修正的样本用于演示
    demo_candidates = rf_df.index[
        rf_df["model_prediction"]
        != rf_df["corrected_prediction"]
    ].tolist()

    demo_id = demo_candidates[0] if demo_candidates else 0

    options = [demo_id] + [
        i for i in range(len(rf_df))
        if i != demo_id
    ]

    sample_id = st.selectbox(
        "选择已有测试样本",
        options,
        format_func=lambda i: (
            f"样本 {i + 1}"
            + ("（推荐演示）" if i == demo_id else "")
        )
    )

    sample = rf_df.iloc[sample_id]
    demo_scenarios = {
        "自定义/测试样本": None,
        "成功修正：规则纠正错误预测": {"main_temp":76.0,"backup_temp":58.0,"load":0.55,"vibration":3.0,"prediction":"normal"},
        "无需修正：正常预测保持": {"main_temp":65.0,"backup_temp":64.0,"load":0.48,"vibration":3.0,"prediction":"normal"},
        "异常漏检：模型将过热判为正常": {"main_temp":92.0,"backup_temp":91.0,"load":0.88,"vibration":7.0,"prediction":"normal"},
        "高噪声误修正：正确预测被规则覆盖": {"main_temp":90.0,"backup_temp":89.0,"load":0.82,"vibration":6.8,"prediction":"normal"},
    }
    demo_name = st.selectbox("快捷演示场景", list(demo_scenarios))
    preset = demo_scenarios[demo_name]

    st.markdown("### 1. 输入传感器数据")

    left, right = st.columns(2)

    with left:
        main_temp = st.number_input(
            "主温度（℃）",
            value=float(preset["main_temp"] if preset else sample["main_temp"]),
            key=f"main_{sample_id}_{demo_name}"
        )

        load = st.number_input(
            "设备负载（0~1）",
            min_value=0.0,
            max_value=1.0,
            value=float(preset["load"] if preset else sample["load"]),
            key=f"load_{sample_id}_{demo_name}"
        )

    with right:
        backup_temp = st.number_input(
            "备用温度（℃）",
            value=float(preset["backup_temp"] if preset else sample["backup_temp"]),
            key=f"backup_{sample_id}_{demo_name}"
        )

        vibration = st.number_input(
            "振动强度",
            min_value=0.0,
            value=float(preset["vibration"] if preset else sample["vibration"]),
            key=f"vib_{sample_id}_{demo_name}"
        )

    row = {
        "main_temp": main_temp,
        "backup_temp": backup_temp,
        "load": load,
        "vibration": vibration
    }

    st.markdown("### 2. 逻辑规则检查")

    st.write(
        f"两个温度传感器的差值："
        f"**{main_temp - backup_temp:.2f}℃**"
    )

    rule_results = check_rules(row)

    r1_col, r2_col = st.columns(2)

    with r1_col:
        rule_card("R1", rule_results["R1"])

    with r2_col:
        rule_card("R2", rule_results["R2"])

    st.markdown("### 3. 神经符号预测与修正")

    if st.button(
        "开始异常识别",
        type="primary",
        use_container_width=True
    ):

        X = pd.DataFrame([row], columns=FEATURES)

        prediction = preset["prediction"] if preset else models[model_name].predict(X)[0]

        corrected, triggered = apply_rules(
            row, prediction
        )

        rule_message = (
            f"{triggered}："
            f"{rule_results[triggered]['name']}"
            if triggered else "未触发任何规则"
        )

        st.session_state["latest_prediction"] = {
            "signature": (
                model_name,
                sample_id,
                main_temp,
                backup_temp,
                load,
                vibration
            ),
            "original": prediction,
            "corrected": corrected,
            "rule_message": rule_message,
            "changed": prediction != corrected
        }

    signature = (
        model_name,
        sample_id,
        main_temp,
        backup_temp,
        load,
        vibration
    )

    result = st.session_state.get("latest_prediction")

    if result and result["signature"] == signature:

        step1, step2, step3 = st.columns(3)

        with step1:
            with st.container(border=True):
                st.caption("第一步：神经网络预测")
                st.subheader(
                    LABELS[result["original"]]
                )

        with step2:
            with st.container(border=True):
                st.caption("第二步：逻辑规则检查")
                st.write(result["rule_message"])

                if result["changed"]:
                    st.warning("规则与预测发生冲突")
                else:
                    st.success("无需修改预测")

        with step3:
            with st.container(border=True):
                st.caption("第三步：最终预测")
                st.subheader(
                    LABELS[result["corrected"]]
                )

        if result["changed"]:
            st.success(
                "预测修正成功执行："
                "原始预测已被符号规则覆盖。"
            )
        else:
            st.info(
                "模型预测与规则要求没有冲突，"
                "因此保留原始预测。"
            )

        st.markdown("### 4. 决策建议")

        st.info(
            f"**最终状态："
            f"{LABELS[result['corrected']]}**\n\n"
            f"{ADVICE[result['corrected']]}"
        )

        # 如果用户修改了参数，就不再使用原标签评价
        original_values = tuple(
            float(sample[k]) for k in FEATURES
        )

        current_values = tuple(
            float(row[k]) for k in FEATURES
        )

        if current_values == original_values:
            st.caption(
                "该样本的预设真实标签："
                + LABELS[sample["label"]]
            )
        else:
            st.caption(
                "当前输入经过手动修改，"
                "不使用原测试标签评价预测正确性。"
            )


# ================================
# 页面3：实验结果
# ================================

with tabs[2]:

    st.subheader("模型对比实验")

    summary_df = pd.DataFrame([
        {
            "模型": "RF",
            "约束前准确率": rf_metrics["accuracy_before"],
            "约束后准确率": rf_metrics["accuracy_after"]
        },
        {
            "模型": "MLP",
            "约束前准确率": mlp_metrics["accuracy_before"],
            "约束后准确率": mlp_metrics["accuracy_after"]
        }
    ])

    st.dataframe(
        summary_df.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("规则消融实验")

    st.dataframe(
        ablation,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("被符号规则修改的测试样本")

    changed = rf_df[
        rf_df["model_prediction"]
        != rf_df["corrected_prediction"]
    ]

    st.dataframe(
        changed[[
            "main_temp",
            "backup_temp",
            "load",
            "label",
            "model_prediction",
            "corrected_prediction",
            "triggered_rule"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "消融实验用于分析不同规则对整体效果的贡献。"
    )


# ================================
# 页面4：正确性与一致性
# ================================

with tabs[3]:

    st.subheader("逻辑约束对正确性和一致性的影响")

    selected = st.radio(
        "选择评价模型",
        ["MLP", "RF"],
        horizontal=True
    )

    metrics = (
        mlp_metrics if selected == "MLP"
        else rf_metrics
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "约束后准确率",
        f"{metrics['accuracy_after']:.2f}%",
        f"{metrics['accuracy_after'] - metrics['accuracy_before']:+.2f} pp"
    )

    b.metric(
        "约束后规则违反率",
        f"{metrics['violation_rate_after']:.2f}%"
    )

    c.metric("规则覆盖率（触发样本）", f"{metrics['rule_coverage']:.2f}%")
    d.metric("成功修正 / 新增错误", f"{metrics['fixed']} / {metrics['introduced']}")

    st.caption(f"异常漏检（约束后仍预测正常）：{metrics['missed_anomalies']} 条")

    st.markdown("#### 正确性与一致性指标对比")

    comparison = pd.DataFrame([
        {
            "指标": "预测准确率",
            "约束前": f"{metrics['accuracy_before']:.2f}%",
            "约束后": f"{metrics['accuracy_after']:.2f}%"
        },
        {
            "指标": "规则违反率",
            "约束前": f"{metrics['violation_rate_before']:.2f}%",
            "约束后": f"{metrics['violation_rate_after']:.2f}%"
        },
        {
            "指标": "规则违反次数",
            "约束前": metrics["violations_before"],
            "约束后": metrics["violations_after"]
        }
    ])

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "正确性指预测是否与模拟数据的真实标签一致；"
        "规则一致性指预测是否满足 R1/R2。"
        "二者不是同一个概念。"
    )

    st.subheader("高噪声场景的潜在风险")

    high_noise = robustness[
        robustness["scenario"] == "high_noise"
    ]

    st.dataframe(
        high_noise[[
            "model",
            "accuracy_before",
            "accuracy_after",
            "fixed_errors",
            "new_errors"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "高噪声条件下，固定阈值规则可能把原本正确"
        "的预测修改为错误结果。"
        "因此规则一致性提高不代表预测一定更准确。"
    )


# ================================
# 页面5：鲁棒性分析
# ================================

with tabs[4]:

    st.subheader("三种模拟环境下的实验结果")

    st.dataframe(
        robustness.round(4),
        hide_index=True,
        use_container_width=True
    )

    chart = robustness.copy()

    chart["测试组合"] = (
        chart["scenario"] + " / " + chart["model"]
    )

    chart["约束前"] = chart["accuracy_before"] * 100
    chart["约束后"] = chart["accuracy_after"] * 100

    st.bar_chart(
        chart.set_index("测试组合")[
            ["约束前", "约束后"]
        ]
    )

    st.subheader("高噪声失败案例")

    st.metric(
        "新增错误事件总数",
        len(failures)
    )

    st.dataframe(
        failures,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("各规则引入的错误")

    rule_summary = (
        failures.groupby(["model", "rule"])
        .size()
        .reset_index(name="错误次数")
    )

    st.dataframe(
        rule_summary,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("随机种子稳定性")

    details = details.copy()

    details["improvement_pp"] = (
        details["accuracy_after"]
        - details["accuracy_before"]
    ) * 100

    negative = details[
        details["improvement_pp"] < 0
    ]

    st.write(
        "准确率下降的评估次数：",
        len(negative)
    )

    st.dataframe(
        negative[[
            "scenario",
            "seed",
            "model",
            "improvement_pp",
            "fixed_errors",
            "new_errors"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "高噪声新增错误按模型与测试样本的预测事件统计，"
        "不代表互不重复的实际设备数量。"
    )
