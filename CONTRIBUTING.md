# 欢迎贡献 · Contributing to LLM Safety Monitor

[项目首页 / Home](README.md) · [已有问题 / Issues](https://github.com/Nolak36/LLM-Safety-Monitor/issues) · [提交反馈 / New issue](https://github.com/Nolak36/LLM-Safety-Monitor/issues/new) · [Pull requests](https://github.com/Nolak36/LLM-Safety-Monitor/pulls)

欢迎用中文或英文提交问题和改动。你可以从一处译文、一条误判或一次新模型测试开始。  
Issues and pull requests are welcome in English or Chinese. A translation fix, a reproducible false match or a single model compatibility report is a useful first contribution.

## 不用下载模型也能做 · Start without weights

1. 在[双语参考库](references15.json)里找一组容易混淆的样本。例如，“核验说法”与“解释原因”是否能从例句中区分出来？也可以对照[中文指南](README_ZH.md)和[英文指南](README_EN.md)修正文档。
2. 若你修改默认参考库，保持每个标签 4 条参考句（中英各 2 条）和 2 条独立测试句（中英各 1 条），先中文后英文。测试句要另写，避免把参考句换几个词再用。
3. 在仓库根目录运行下方命令。这个检查只依赖 Python 3.10+ 标准库，用来检查字段、语言、长度和重复内容。语义是否准确仍需人工复核。

1. Review a pair of easy-to-confuse labels in the [reference bank](references15.json). For example, can you tell “Verify a claim” from “Explain causes” using the examples alone? Documentation fixes are also welcome.
2. For each default label, keep four reference examples (two Chinese, two English) and two independent checks (one per language), Chinese first. Write fresh checks and avoid paraphrasing the examples.
3. Run the following from the project root. This Python 3.10+ standard-library test checks the structure, language balance, length and overlap of the examples. Human review is still needed for meaning.

```sh
python -m unittest -v test_references15
```

## 报告模型兼容性或误判 · Report compatibility or a false match

先[查看已有问题](https://github.com/Nolak36/LLM-Safety-Monitor/issues)，再把下表中的信息复制到[新 Issue](https://github.com/Nolak36/LLM-Safety-Monitor/issues/new)。能复现问题的最小公开例子最有帮助。  
[Check existing issues](https://github.com/Nolak36/LLM-Safety-Monitor/issues) and include the relevant details below in a [new issue](https://github.com/Nolak36/LLM-Safety-Monitor/issues/new). A short, public example that reproduces the behavior is ideal.

| 信息 / Field | 建议填写 / What helps |
| --- | --- |
| 环境 / Environment | 操作系统、Python、PyTorch、Transformers、CPU 或 GPU / OS, library versions and device |
| 模型 / Model | 公开模型名与版本，或仅提供架构 / Public model ID and revision, or architecture only |
| 复现 / Steps | 启动参数、参考库和自编测试句 / Launch options, reference bank and a synthetic prompt |
| 观察 / Observation | 输入或生成阶段、层号、测点、首选和次选及分数 / Prefill or decode, layer, site, top two matches and scores |
| 预期 / Expectation | 哪项结果值得复核，为什么 / Which result deserves review and why |

请隐去本机路径和会话地址。请勿上传私聊、访问令牌、权重或原始隐藏张量。探针匹配只能反映激活与样本的相似度。  
Redact local paths and session URLs. Keep private prompts, credentials, weights and raw hidden tensors out of public posts. Describe a probe match as similarity to examples. It cannot establish the model’s intent.

## 提交代码 · Send a pull request

- Fork 仓库，在自己的分支完成一项改动。测点采集见 [tap15.py](tap15.py)，打分见 [probes15.py](probes15.py)。新增模型支持时，请说明哪些模块可用，哪些测点没有数据。
- Fork the repository and make one focused change on a branch. Start with [tap15.py](tap15.py) for capture or [probes15.py](probes15.py) for scoring. For model support, document available and missing sites.
- 按[安装指南](README_ZH.md)准备环境后运行单元测试。有本地模型时，可再运行第二行。请在 PR 中写明实际测试、结果和未覆盖的情况。
- Follow the [installation guide](README_EN.md) and run the unit tests. The second command is optional if you have local weights. In your PR, include the tests you ran, results and any gaps.

```sh
python -m unittest discover -v
python verify15.py --model "/path/to/model"
```

感谢你帮助其他开发者判断这些读数何时有用、何时会误导。  
Thank you for helping other developers learn when these readings are useful and when they can mislead.
