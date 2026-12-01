<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

## This fork: basalt-dfly

A fork of [Basalt](https://github.com/jesdga95/basalt) for one job: faster drafting. A small drafter guesses the next few tokens,
the big model checks them in one pass, and the output stays exactly what plain decoding gives. This fork is about better guesses.

### Results so far

Qwen3.8-Flash-Next (a fine-tune, as an NVFP4 DQ6_K pack) on one RTX 5090 at 546 W, `--kv int8`, greedy, thinking off, expert
tiers pinned, a fresh engine for every run. Decode tok/s, the mean of two runs. Every drafter's output is token for token what
plain decoding gives.

| Reply | No drafting | MTP (the model's own) | DFlash 2 | DFly2 (first drafter) |
| --- | ---: | ---: | ---: | ---: |
| Code | 68.3 | **96.7** | 94.9 | 56.7 |
| Prose | 69.8 | **95.7** | 88.4 | 58.6 |
| JSON | 55.5 | **89.7** | 88.7 | 52.5 |
| Tokens a window (code / prose / JSON) | 1 | 3.75 / 2.46 / 5.46 | 3.80 / 2.32 / 5.12 | 1.46 / 1.04 / 1.66 |

- **The built-in MTP stays the drafter to use.** DFlash 2 guesses as well on code and JSON and a little worse on prose, but its
  pass costs 1.7-1.8 ms a window against 0.5-0.9 ms. It ties the MTP on code and JSON and trails it by 5-8% on prose. Its code
  figure here is one fast and one slow run (97.1 and 92.6); earlier rounds had it level with the MTP or 1-2% ahead.
- **The model card's 6-17% lead over the MTP does not show up**: not greedy, not sampled, not with three drafts a window. The card
  measured the original FP8 model with thinking on; the fine-tune is the main suspect, not yet proven.
- **The first DFly2 drafter is slower than not drafting.** It had 360 training steps on 1.45M tokens of code and docs and is
  overfit (5.45 accepted drafts a block on its training text, 2.20 held out). The engine accepts exactly what the trainer predicts
  on the same text (1.43 against 1.44 drafts a block), so the path works and the drafter is what is weak.
- **Next: try a real DFly2 drafter.** DFly2 trains on the pack's own outputs, so a fine-tune cannot leave it behind the way it may
  have left DFlash 2. It needs more and broader text, chat included, and a longer run ([how to train one](docs/dfly2-training.md)).

Details per drafter: [drafting](docs/models/qwen38-flash-next.md#drafting).

| Work | What it is | Status |
| --- | --- | --- |
| DFlash 2 on Qwen3.8-Flash-Next | Run the released `incoai/Qwen3.8-Flash-Next-DFlash2` drafter in place of the built-in MTP layer. No training. | On `main`: the converter that attaches the drafter to a pack, the block drafter as shared code, the kernels Flash-Next needs, and the draft loop for `basalt serve` without `--parallel` ([drafting](docs/models/qwen38-flash-next.md#drafting)). Runs on one card with output identical to plain decoding (identity test and every measured run); 1-2% faster than the built-in MTP on code and JSON, level on long structured output, 5-8% slower on prose and conversation ([measured](docs/models/qwen38-flash-next.md#drafting)). `--parallel` slots and `gpu-mode split` still draft with the MTP |
| DFly2 on DeepSeek-V4.1-Flash | Tencent's drafter that reads the target's own cache and index picks, against today's DSpark. | Designed and reviewed; the first part of the shared `dfly2` module is on `main`. The rest waits for a DeepSeek pack to test on |
| DFly2 on Qwen3.8-Flash-Next | No such drafter exists, so: a teacher export in Basalt, a C++ (LibTorch) trainer, and a runtime that picks the drafter up when a pack carries one. | All on `main` and run end to end on one RTX 5090: the teacher export (`--dfly2-export`), the trainer (`tools/dfly2-train`, [how to run it](docs/dfly2-training.md)), the pack attach (`--dfly` with `--into`) and the draft loop for `basalt serve` without `--parallel`, on only with `--exp dfly2=1` ([drafting](docs/models/qwen38-flash-next.md#drafting)). A first drafter, 37 minutes of training on 1.45M tokens of code and docs, gives output identical to plain decoding but is slower than not drafting (56.9 against 67.8 tok/s on code, 58.4 against 69.0 on prose): 19-45% of its first drafts are accepted on chat replies. The engine accepts what the trainer's own eval predicts on the same text (1.43 against 1.44 drafts a block), so more and broader training data is what it needs |
| Grammar-forced drafts | When a JSON schema or tool grammar allows exactly one next token, draft it from the grammar. Today the grammar only vetoes after the fact. | First part on `main`: the grammar reports the tokens it forces. Not wired into serving yet |
| Draft tries | Offer the runner-up guess where the drafter is unsure and let the target pick a branch. Pays on prose, not on code. | Idea; needs a measurement first |
| Header-aware drafts for C and C++ | Build scope tries (`Namespace::`, `Class::`, `Enum::`) from declarations already in the conversation, and draft a definition's signature from its declaration. | First part on `main` (`spec::ScopeDrafter`): the index of the declarations in the conversation and what it proposes. Not wired into serving. Offline, on 91 header and source pairs, it adds 0.3 points of correctly drafted tokens over suffix lookup alone (33.3% to 33.6%), so on its own it is not worth a serving path; it waits for draft tries |

Header-aware drafting needs the header in the conversation before the source file. The engine cannot reorder what a model writes, so
that part is a prompt rule: tell the model to write declarations first.

Everything that works goes upstream as pull requests. The rest of this page is upstream's.

---

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Hy4-flash**, **Inkling 2 Mini** and **ERNIE-5.5-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the DGX Spark (GB10, Arm64), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basalt.jgulfo.com](https://basalt.jgulfo.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- CUDA 13.
- CMake 3.24+, GCC 13+ (Linux), Python 3.10+, and enough system RAM for the experts that do not fit in VRAM.

## Quick start

Prebuilt Linux (x64 and Arm64) and Windows archives are attached to each [release](https://github.com/jesdga95/basalt/releases) ([what they need](docs/platforms.md#release-archives)); otherwise build from source:

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: add -G Ninja to the first line, from an x64 VS 2022 prompt ([platforms](docs/platforms.md#building-on-windows))
                                        # -DBASALT_MODELS is required: all, or the ids of the models you want, such as -DBASALT_MODELS=qwen4exp ([building](docs/building.md#building-only-some-models))
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Models

| | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | Qwen3.8-27B | Hy4-flash | Inkling 2 Mini | ERNIE-5.5-Flash |
|---|---|---|---|---|---|---|
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | default `DeepSeek-V4.1-Flash-1017-UD-IQ1_M`, [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | `Qwen3.8-27B-QUASAR-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | `Hy4-flash-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) | `Inkling-2-Mini-NVFP4-MX8`, [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | `ERNIE-5.5-Flash-Preview-MXFP4`, [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| Context | up to 262,144 (longer with YaRN) | up to 1,048,576 | up to 262,144 | up to 1,048,576 | up to 1,048,576 | up to 1,048,576 |
| Drafting | MTP, on by default | DSpark, on by default | DFlash 2, on by default | DFly2, on by default | DSpark, on by default | DSpark, on by default |
| Images | yes | yes | yes | yes | yes | no |
| Documents (PDF, text) | yes | yes | yes | yes | yes | yes |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [guide](docs/models/deepseek41.md) | [guide](docs/models/qwen38-27b.md) | [guide](docs/models/hy4-flash.md) | [guide](docs/models/inkling2.md) | [guide](docs/models/ernie55.md) |
| Precision | [precision](docs/precision/qwen38-flash-next.md) | [precision](docs/precision/deepseek41.md) | [precision](docs/precision/qwen38-27b.md) | [precision](docs/precision/hy4-flash.md) | [precision](docs/precision/inkling2.md) | [precision](docs/precision/ernie55.md) |

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini and ERNIE-5.5-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/adding-a-model.md),
  [training a DFly2 drafter](docs/dfly2-training.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and ideas from [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini) and [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
