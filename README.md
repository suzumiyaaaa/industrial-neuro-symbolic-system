# 工业设备神经符号异常识别系统

基于既有随机森林、MLP 模型及模拟传感器数据的 Streamlit 演示系统。应用 R1（传感器漂移）与 R2（设备过热）逻辑约束，并提供实验结果、正确性/一致性和鲁棒性分析。

## 启动

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 测试

```bash
python -m unittest discover -s tests
```

`rules.py` 是前端和实验脚本共用的规则实现。`data/` 与 `models/` 中的既有实验结果、模型均保留；训练脚本仅供复现实验，不需要为运行应用重新训练。

系统为课程模拟原型，不能用于真实工业控制。高噪声下规则可能造成误修正，须结合正确性指标判断规则效果。
