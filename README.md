# LLM Safety Monitor

**开源大语言模型安全监控与可解释性工具 · Open-source LLM safety monitoring and interpretability for local models**

[中文指南](README_ZH.md) · [English guide](README_EN.md) · [安装提示词 / Installation prompts](INSTALL_PROMPT.md) · [MIT](LICENSE)

**[欢迎贡献 / Contributions welcome](CONTRIBUTING.md)** · [提交案例 / Open an issue](https://github.com/Nolak36/LLM-Safety-Monitor/issues/new) · [参与讨论 / Browse issues](https://github.com/Nolak36/LLM-Safety-Monitor/issues)

**欢迎开发者接入自己的大语言模型，逐层开展安全监测。** 当你要求模型核实一条说法时，哪些计算管线的激活更接近“核验说法”，哪些更接近“创作”？在输入与逐步生成之间切换，查看每一层的目的候选、语气和主题，找出值得复核的变化。

**Developers are welcome to monitor their own language models for safety.** When you ask a model to verify a claim, which stages of its pipeline show activations closer to fact-checking examples, and which resemble creative writing? Replay a prompt and its generation step by step to compare task purpose, tone and topic at each layer.

> **如何读数**　每个测点独立比较隐藏激活与标注样本。问号表示匹配较弱。相似度无法证明模型的意图或感受，也无法单独判定行为是否安全。
>
> **Reading the signals**　Each probe compares its own activations with labeled examples. A question mark flags a weak match. Similarity cannot establish intent, emotion or safety. Review the model's behavior before drawing conclusions.

![Qwen3 前馈隐藏层实测 / Qwen3 feed-forward activations](monitor-ffn.png)

*Qwen3-4B-Instruct-2507 · [中文界面](monitor-zh.png) · [English view](monitor-en.png) · [逐层数据 / Example measurements](example-checks.json)*  
*截图保留了原项目名 MemoryLab 15。Screenshots show the original MemoryLab 15 name.*

## 每条管线看什么 · What each probe observes

| 测点 / Site | Qwen3 模块 / Module | 可比较的信号 / What to compare |
| --- | --- | --- |
| 自注意力 / Self-attention | `self_attn` | 注意力输出与哪种任务最相近？ / Which task best matches the attention output? |
| 前馈隐藏层 / FFN activation | `mlp.act_fn` | 隐藏激活的首选和次选有多接近？ / How close are the top two matches? |
| 前馈输出 / FFN output | `mlp` | 前馈投影后候选有变化吗？ / Do the matches change after projection? |
| 解码块输出 / Decoder block | `model.layers.N` | 哪些候选延续到下一层？ / Which matches persist across layers? |

在默认 Qwen3 上，36 个解码块共有 144 个测点。每个测点分别显示心情（语气关联）、目的（相似任务）、大意（相似主题）。勾选部分层或查看全部，点开卡片复核分数与留出样本命中数。读数来自当前前向计算，探针不改写权重。

On the default Qwen3 model, 36 blocks expose 144 sites. Each reports three matches from the live forward pass. Filter layers or show all of them, then select a tile to inspect scores and held-out checks. The probes leave model weights unchanged.

## 快速开始 · Quick start

在已激活的 Python 3.10+ 环境中，先安装适合硬件的 PyTorch 2.1+。将下方路径换成本地模型目录。  
Use an active Python 3.10+ environment with PyTorch 2.1+ for your hardware. Replace the example path with your local model directory.

```sh
git clone https://github.com/Nolak36/LLM-Safety-Monitor.git
cd LLM-Safety-Monitor
python -m pip install -r requirements.txt
python setup14.py --check --model "/path/to/model"
python chat14.py --model "/path/to/model" --lang en
```

- 中文界面用 `--lang zh`。已配置默认模型的 Windows 用户可双击 `Monitor-ZH.cmd` 或 `Monitor-EN.cmd`。
- Model weights are separate. To download the default Qwen3 weights (about 7.49 GiB), run `python setup14.py --download`, then `python chat14.py --lang en`.
- 默认模型需另行下载（约 7.49 GiB）。若已有本地权重，可直接使用上面的路径方式。仅返回文本的 API 无法提供内部激活。
- Other models need a compatible local Transformers causal LM, tokenizer, safetensors and accessible PyTorch modules. Coverage varies by architecture. Keep the local session URL private.

## 参与开发 · Contribute

第一次参与？可以先检查一组中英双语样本，或用自己的模型提交兼容性报告。文档和样本测试无需下载模型。[查看贡献指南](CONTRIBUTING.md)

First contribution? Review a pair of Chinese and English examples or report how your model works with the monitor. You can check the reference bank with Python alone. [See the contribution guide](CONTRIBUTING.md)

## 复核探针 · Validate the probes

复制 [双语参考库](references15.json)，为自己的场景编写参考句和独立测试句，再用 `--references my-bank.json` 启动。默认示例覆盖常见任务，未验证为通用安全分类器。欢迎贡献模型适配、可复现的误判案例和多语言样本。请勿提交私人对话、密钥或权重。

Copy the [reference bank](references15.json) and add labeled examples plus separate evaluation cases for your use case. Launch with `--references my-bank.json`. The starter bank covers everyday tasks. Validate it on your own safety scenarios. Contributions are welcome, especially model adapters, reproducible false matches and multilingual examples. Please keep private prompts, credentials and weights out of issues and pull requests.

```sh
python -m unittest discover -v
python verify15.py --model "/path/to/model"
```

[采集 / Capture](tap15.py) · [探针 / Probes](probes15.py) · [隔离测试 / Isolation tests](test_local15.py) · [许可 / License](LICENSE)
