---
title: Climate sentiment classifier
emoji: 🟧
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
pinned: false
license: mit
short_description: Climate disclosures, classified by sentiment.
thumbnail: https://huggingface.co/spaces/e-hossam96/climate-sentiment-classification/resolve/main/static/thumbnail.png
models:
  - climatebert/distilroberta-base-climate-sentiment
datasets:
  - climatebert/climate_sentiment
tags:
  - text-classification
  - climate
  - esg
  - onnx
  - quantization
  - fastapi
---

<p align="center">
  <a href="https://huggingface.co/spaces/e-hossam96/climate-sentiment-classification">
    <img src="static/thumbnail.png" alt="Climate disclosures, classified by sentiment. ClimateBERT on ONNX Runtime, int8 quantized, served by FastAPI with dynamic batching." width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/e-hossam96/climate-sentiment-classification"><img alt="Open the demo" src="https://img.shields.io/badge/demo-open_the_space-B5380A?style=flat-square&labelColor=15171A" /></a>
  <a href="https://huggingface.co/climatebert/distilroberta-base-climate-sentiment"><img alt="Model: ClimateBERT" src="https://img.shields.io/badge/model-ClimateBERT-0E5E5A?style=flat-square&labelColor=15171A" /></a>
  <img alt="Runtime: ONNX int8" src="https://img.shields.io/badge/runtime-ONNX_·_int8-585B61?style=flat-square&labelColor=15171A" />
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-585B61?style=flat-square&labelColor=15171A" />
</p>

`NLP · CLASSIFICATION DEMO`

# Read a climate disclosure, get its sentiment.

Paste a paragraph from a climate report. The model labels it as a **risk**, an **opportunity** or **neutral**, and reports its confidence and the round-trip time.

| `MODEL` | `RUNTIME` | `SERVING` |
| --- | --- | --- |
| ClimateBERT · DistilRoBERTa | ONNX Runtime · int8 quantized | FastAPI · batches of 16 / 50 ms |

## `01 /` Labels

| Label | Meaning | Example |
| --- | --- | --- |
| `risk` | The text describes a climate-related threat to the business. | *Rising sea levels and more frequent extreme weather events could damage our coastal facilities and disrupt our supply chains.* |
| `opportunity` | The text describes a climate-related upside. | *Growing demand for low-carbon products opens new markets for our energy-efficient building solutions.* |
| `neutral` | The text reports a fact without a positive or negative framing. | *We emitted 13.4 million tonnes CO2 of Scope 2 (indirect emissions).* |

The model is [`climatebert/distilroberta-base-climate-sentiment`](https://huggingface.co/climatebert/distilroberta-base-climate-sentiment), fine-tuned on the [`climatebert/climate_sentiment`](https://huggingface.co/datasets/climatebert/climate_sentiment) dataset of paragraphs from corporate climate disclosures. It works best on paragraphs of that kind; short or off-topic text still gets one of the three labels.

## `02 /` How it works

1. **Export.** At image build time, `optimum-cli` exports the PyTorch checkpoint to ONNX (opset 14).
2. **Quantize.** The ONNX graph is quantized to int8, per channel, with the AVX-512 VNNI config, which shrinks the model and speeds up CPU inference.
3. **Serve.** FastAPI loads the quantized model once at startup through an `optimum` pipeline on ONNX Runtime.
4. **Batch.** Each request goes into an async queue. A background task drains it every 50 ms in batches of up to 16, runs them through the model together, and hands each request its own result.

Only the quantized model and the virtual environment are copied into the final image, which runs as a non-root user.

## `03 /` API

`POST /classify`

```bash
curl -X POST https://e-hossam96-climate-sentiment-classification.hf.space/classify \
  -H "Content-Type: application/json" \
  -d '{"sentence": "Growing demand for low-carbon products opens new markets for our energy-efficient building solutions."}'
```

```json
{
  "id": "3f0c9a6e2b8d4c1fa7e5d2b9c4a1e6f0",
  "result": {
    "sentence": "Growing demand for low-carbon products opens new markets for our energy-efficient building solutions.",
    "label": "opportunity",
    "score": 0.98
  }
}
```

`GET /` serves the web page from `static/`.

## `04 /` Run it locally

**With Docker** (recommended, since the build exports and quantizes the model for you):

```bash
docker build -t climate-sentiment .
docker run --rm -p 7860:7860 climate-sentiment
```

Then open <http://localhost:7860>.

**With [uv](https://docs.astral.sh/uv/)** (Python 3.12.10):

```bash
uv sync

uv run optimum-cli export onnx \
  --opset 14 --task text-classification \
  --framework pt --dtype fp32 --device cpu \
  --model climatebert/distilroberta-base-climate-sentiment \
  distilroberta-base-climate-sentiment-onnx

uv run optimum-cli onnxruntime quantize --avx512_vnni --per_channel \
  --onnx_model distilroberta-base-climate-sentiment-onnx \
  -o distilroberta-base-climate-sentiment-onnx-quantized

uv run uvicorn main:app --host 0.0.0.0 --port 7860
```

## `05 /` Load test

`test.py` sends 4,000 concurrent requests of random length to the local server and prints the elapsed time and status codes.

```bash
uv run --with requests --with tqdm python test.py
```

## `06 /` Project layout

```text
main.py            FastAPI app, request queue and batch worker
static/index.html  The web page
static/brand/      Design tokens, component styles, fonts and favicon
static/thumbnail.png
test.py            Concurrency load test
Dockerfile         Two-stage build: export + quantize, then a slim runtime image
```

## `07 /` Credits and license

- Model and dataset: [ClimateBERT](https://huggingface.co/climatebert) (Webersinke et al., 2021).
- Code: MIT license.

---

<p align="center">
  <a href="https://hossammostafa.ai"><b>Hossam Mostafa</b></a><br />
  <code>AI ENGINEERING, MEASURED.</code>
</p>
