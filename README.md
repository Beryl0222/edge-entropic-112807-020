# 分片 Softmax 注意力的来源质量扣减与归因

q/k/v 轴均是 token、head、feature。scores=q·k/sqrt(feature)。ownership 按 query 和 key 范围给出唯一物理根，这个唯一映射由修订版本给，key 不会重复参与。cap 的格式为根 ID、下限、上限，区间闭合。visible 以行查询对应逻辑 key 掩码。replace-caps 依次记录原请求版本、新版本和用作完整质量条款的新字段名。新请求沿用原请求版本的来源归属和可见位。

严格凸 KL 只在可见 key 上定义，mass 为各根概率之和。边界梯度用于活动约束保持不变的局部，近边的门限由请求给。query 与根的贡献向量以实际概率乘 V，概率和为该根质量。可见集为空时返回零向量与空域原因，不能报告可参加归因。极端得分用 q_large 发请求时由调用者给出正缩放乘数，质量条款不改变输入向量的计算单位。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
