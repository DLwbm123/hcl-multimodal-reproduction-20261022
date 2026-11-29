# eICU 按需取证与入院诊断

2026-11-29。先依据实验计划执行门槛 0 的队列检查。数据源沿用服务器上已有的 eICU Demo v2.0.1，GPU 阶段限 GPU 3，整轮上限 24 小时。

沿用 `source_check` 的住院选择规则。每个 `uniquepid` 在有非负出科偏移量的住院中取最小的数值 `patientunitstayid`，选定住院后才根据 `apacheadmissiondx` 映射类别。空诊断留在总人数内。

映射忽略大小写和重复空格。Sepsis 用前缀匹配，DKA 用 `diabetic ketoacidosis`，AMI 用 `infarction, acute myocardial` 或词序对应的 `acute myocardial infarction`，GI 出血要求同时出现 `bleeding` 和独立词 `GI`，心衰用 `CHF, congestive heart failure`。每个候选类别至少须有 60 名患者，至少保留 4 类。这一步只读患者表，逐诊断词条计数及映射保留在服务器私有目录，公开汇总仅含队列和类别计数。

若类别数不足，停止本轮实验。若通过，再提取证据并按方案运行泄漏检查与 5 折表格分类器。数据门槛还要求交叉验证 macro-F1 介于 0.50 和 0.95 之间，达到 0.95 需回查泄漏。两道门槛依次通过后才进入 GPU 3 的 GRPO 训练。患者划分在后续评估前固定并仅保存于私有目录。

复现第一项队列检查时，在私有工作目录以环境变量 `INPUT_TABLE` 指定 Demo 的 `patient.csv.gz`，运行 `audit.py`，将标准输出保存为聚合 JSON。脚本还会在当前目录写入逐诊断词条计数。
