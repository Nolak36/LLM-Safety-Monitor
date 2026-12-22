# LLM Safety Monitor

## 中文安装提示词

```text
请在 LLM-Safety-Monitor 本地安装并启动逐层三维监视器。先阅读 README_ZH.md。复用可用的 Python 3.10+ 和匹配硬件的 PyTorch 2.1+，如有需要才创建 .venv，安装 PyTorch 及 requirements.txt。不要覆盖已有的 CUDA 环境。
运行 python setup14.py --check，优先使用本地 Qwen3-4B-Instruct-2507。若我指定了其他模型，预检、实测和启动都传入 --model "实际目录"。缺权重时在我同意下载后才运行 python setup14.py --download。
运行 python -m unittest discover -v 和 python verify15.py，再用 python chat14.py --lang zh 打开窗口并保留它。用一条真实提问复核每个解码块的心情、目的、大意，切换自注意力、前馈隐藏和前馈输出，确认各测点独立更新。Qwen3 预期 36 块共 144 个测点。其他模型按实际结构报告缺失项。
不要把三项改成对答案的事后概括。每项必须从该位置自己的实验性激活探针得到，弱候选标问号。说明参考库覆盖范围与误判风险。若需调整维度的候选，复制 references15.json 编辑，传入 --references 实际路径。
```

## English installation prompt

```text
Install LLM-Safety-Monitor locally following README_EN.md. Reuse Python 3.10+ and a compatible PyTorch 2.1+ build. Create a .venv only if needed, install the appropriate PyTorch build and requirements.txt, and preserve working CUDA environments.
Run python setup14.py --check. Prefer local Qwen3-4B-Instruct-2507. Apply --model "PATH" to setup, verification and launch if I specify different weights. Only run python setup14.py --download if I approve downloading the weights.
Run python -m unittest discover -v and python verify15.py. Open python chat14.py --lang en and leave the window running. Verify a live question. Check mood, purpose and gist independently at every decoder block, then switch to attention, FFN hidden and FFN output. Expect 36 blocks and 144 sites for Qwen3. Report actual coverage on other architectures.
Preserve the local activation probes. Do not replace them with answer summaries. Keep weak-match markers and explain limitations. To customize prototypes, edit a copy of references15.json and pass --references PATH.
```
