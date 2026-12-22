# LLM Safety Monitor · Per-layer monitor

[中文](README_ZH.md) · [AI installation prompt](INSTALL_PROMPT.md) · [Measurements](example-checks.json)

Each tile reports three independent reference matches for the selected **layer and observation site**. Mood means similarity to tone examples, purpose means similarity to task examples, and gist means topic similarity. Treat them as hypotheses. They cannot establish feelings, intentions or unspoken sentences.

![FFN example](monitor-en.png)

## Start

Open **Monitor-EN.cmd** or **Monitor-ZH.cmd** on Windows. The default is a local Qwen3-4B-Instruct-2507. Wait for calibration, then ask a question. The language toggle changes labels and descriptions while the original conversation stays unchanged. Select a tile for its full module name, feature width, cosine scores, runner-up labels, margins and held-out check counts. Uncheck weak matches to hide guesses. Freeze affects the display. The slider and the input and decode links replay recorded passes. Clear removes session history and resets the moving averages. About 455 passes are retained for a 36-block model.

For Qwen3 the four tabs show 36 block outputs, 36 self-attention outputs, 36 feed-forward activation outputs and 36 feed-forward block outputs. The feature widths are 2,560, 2,560, 9,728 and 2,560 respectively. That gives 144 sites and 432 readings per forward. Site numbers on screen start at 1. Module names start at 0. Each probe uses all channels at its own site. This does not give separate semantic interpretations for individual neurons or attention heads. Block statistics use at most 4,096 sampled elements. Internal site statistics use pooled vectors.

## How to interpret the display

[HiddenTap](tap15.py) observes tensors in the real forward pass. Each site starts from the mean of up to 32 recent valid prefill positions. During cached decoding the normalized vector at that site updates its own exponential moving average with weight 1/8. Each turn restarts the averages. Generation naturally conditions on the preceding context. Live scores are recorded before the next token goes to the text streamer. No extra model generation explains the answer.

[The probe code](probes15.py) fits layer-local prototypes using labeled examples from [an editable bilingual JSON file](references15.json). Each site and dimension has its own normalized class means and centering vector. The live scorer only receives activation tensors. It compares the centered features with the corresponding prototype directions using cosine similarity. Reference phrases are excluded from user prompts. The model weights stay unchanged.

There are 10 starter labels per dimension, each with four reference and two separate held-out sentences. Edit a copy and use `python chat14.py --references my-bank.json` to change the vocabulary. Keep 2–64 labels per dimension and provide distinct examples and checks. Unrepresented concepts may be misclassified. A question mark denotes cosine below .08, margin below .025, fewer than two held-out hits or a hit rate at or below the uniform baseline. These are heuristic thresholds. Missing, invalid or zero vectors have no interpretation. Neither the score nor the frequency of an activation cluster represents a mood probability.

The table reports average top-1 matches across 36 layers for 20 held-out sentences per dimension. These short examples were written for the project and have no independent human review. They do not measure free-generation accuracy. Cached decoding may differ substantially from prefill.

| Site | Tone | Purpose | Gist |
| --- | ---: | ---: | ---: |
| Block | 65.1% | 87.4% | 97.1% |
| Self-attention | 60.0% | 83.9% | 91.8% |
| FFN activation | 54.4% | 78.2% | 93.6% |
| FFN output | 60.8% | 83.8% | 92.4% |

## Install or change models

Use Python 3.10+ and a compatible PyTorch 2.1+ build. Python 3.12 was tested. In a new installation create a virtual environment using `python -m venv .venv`, activate it and install PyTorch for your hardware. Reuse a working environment when available.

```sh
python -m pip install -r requirements.txt
python setup14.py --check
python chat14.py --lang en
```

The existing entry point names are retained for compatibility. On Windows the launcher looks for a local .venv, then Python on PATH. On other platforms use `sh run.sh --lang en`. Only Windows was tested. Weights are excluded. An explicit `python setup14.py --download` downloads the pinned Qwen release, approximately 7.49 GiB of weights. Normal model loading is local only, with remote model code disabled.

The model search order is --model, MEMORYLAB_MODEL, models/qwen3-4b-instruct-2507 under the project, then the same model folder beside it. Drag another compatible directory onto HF-Local.cmd or add `--model "PATH"` to the Python commands. The model must expose compatible AutoModelForCausalLM modules, a tokenizer and local safetensors. Unsupported components may have no readings. Text-only services cannot supply internal activations. Keep the private loopback session URL local.

The general numeric monitor remains available via Demo.cmd, `python chat14.py --source listen` and monitor13.watch. Non-language models require suitable labeled reference data of their own. No language reference labels are assigned to the demos.

## Reproduce

Run `python -m unittest discover -v`, then `python verify15.py`. For an optional UI check with the default model, run `npm install --no-save playwright`, `npx playwright install chromium` and `node webtest15.cjs`. LAB_PYTHON and LAB_CHROME override executable paths. See [isolation tests](test_local15.py), [local Qwen verification](example-checks.json) and [UI checks](webtest15.cjs). The screenshots retain the original MemoryLab 15 name. No private conversations or raw hidden tensors are archived. Source code uses the [MIT License](LICENSE). Models and third-party packages are separate.
