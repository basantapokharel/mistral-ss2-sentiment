<div align="center">

# Mistral-7B Fine-tuning on SST2 Sentiment Analysis


---

## 🎯 Project Overview

This project demonstrates how to efficiently fine-tune **Mistral-7B** for binary sentiment analysis with minimal resource requirements.

### Key Technologies
- **[Unsloth](https://github.com/unslothai/unsloth)** - 5-8x faster fine-tuning with 80% less memory
- **[LoRA](https://arxiv.org/abs/2106.09685)** - Parameter-Efficient Fine-Tuning (PEFT)
- **[Weights & Biases](https://wandb.ai/)** - Training visualization and metrics
- **[HuggingFace Hub](https://huggingface.co/)** - Model sharing and deployment
- **4-bit Quantization** - Reduced memory footprint for 7B parameters

---

## 📊 Results

| Metric | Value |
|:------:|:-----:|
| **Model** | `mistralai/Mistral-7B-Instruct-v0.3` |
| **Dataset** | SST2 (10,000 training samples) |
| **Training Time** | ~30-45 minutes (single T4 GPU) |
| **Trainable Parameters** | 50.3M (0.71% of base) |
| **Base Model Parameters** | 7.1B |
| **Batch Size** | 4 |
| **Gradient Accumulation** | 4 steps |
| **Learning Rate** | 2e-4 |
| **LoRA Rank / Alpha** | 16 / 16 |
| **Epochs** | 1 |
| **Memory Usage** | ~10GB VRAM |

---

## 🚀 Quick Start

### Prerequisites

```bash
git clone https://github.com/basantapokharel/mistral-ss2-sentiment.git
cd mistral-sst2-sentiment
pip install -r requirements.txt
```

### Option 1: Google Colab (Recommended ⭐)

1. Open notebook in [Google Colab](https://colab.research.google.com/)
2. Upload `mistral_sst2_sentiment.ipynb`
3. Click `Runtime` → `Change runtime type` → Select **GPU (T4 or better)**
4. Run all cells
5. Model automatically pushes to HuggingFace Hub

### Option 2: Local Machine

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load fine-tuned model
model_name = "Basanta55/mistral-7b-sst2-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Simple inference
text = "This movie was absolutely amazing!"
message = [{"role": "user", "content": f"Classify sentiment: {text}"}]
inputs = tokenizer.apply_chat_template(message, return_tensors="pt")
outputs = model.generate(inputs, max_new_tokens=32)
print(tokenizer.decode(outputs[0]))
```


---

## 🔧 Configuration

Modify these settings in the notebook's **Configuration Cell**:

```python
# Model & Data
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
MAX_SEQ_LENGTH = 512
LOAD_IN_4BIT = True

# Training
TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
NUM_TRAIN_EPOCHS = 1
LEARNING_RATE = 2e-4

# LoRA
LORA_RANK = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# Logging
USE_WANDB = True
HF_PUSH_TO_HUB = True
```

**💡 Tip**: Experiment with `LEARNING_RATE` (try `1e-4` to `5e-4`) and `LORA_RANK` (8 or 32) for different results.

---

## 📈 Training Curves & Metrics

All training metrics are tracked in **Weights & Biases**:

### View Training Dashboard
🔗 **[W&B Run: mistral-7b-sst2-sentiment](https://wandb.ai/pokharelbasanta55-khwopa-college-of-engineering/huggingface/runs/r7fio3pv)**

### Metrics Included
- Training loss progression
- Validation loss monitoring
- Learning rate scheduling
- GPU memory usage
- Training time per epoch

The notebook outputs also display:
- Loss curves (matplotlib plots)
- Training summary statistics
- Model performance metrics

---

## 🤗 Model on HuggingFace Hub

### Download & Use

**Model ID**: `Basanta55/mistral-7b-sst2-sentiment`

```python
from transformers import pipeline

# Text generation approach
generator = pipeline(
    "text-generation",
    model="Basanta55/mistral-7b-sst2-sentiment",
    device=0  # GPU device ID
)

result = generator(
    "This restaurant's food was terrible.",
    max_length=50,
    temperature=0.7
)
print(result[0]['generated_text'])
```



## 💡 Key Features

| Feature | Details |
|---------|---------|
| ⚡ **5-8x Speedup** | Unsloth optimization for fast training |
| 📉 **80% Memory Reduction** | 4-bit quantization + LoRA |
| 🎯 **Parameter Efficient** | Only 0.71% of model trained |
| 🐍 **Colab Ready** | No local GPU required |
| 📊 **Tracked Training** | Full W&B integration |
| 🚀 **Production Ready** | Auto-deploy to HF Hub |
| 📖 **Well Documented** | Detailed notebook comments |
| 🔄 **Reproducible** | Fixed seeds & configs |

---

## 📊 Performance Benchmarks

### Hardware Requirements

| Scenario | VRAM Needed | Training Time |
|----------|-------------|---------------|
| **Colab T4** | ~10GB | 30-45 min |
| **Colab L4** | ~8GB | 15-20 min |
| **Local RTX 4080** | ~12GB | 10-15 min |

### Inference Speed

| Device | Speed | Notes |
|--------|-------|-------|
| **CPU** | 20-50 tok/s | Slow but works |
| **T4 GPU** | 100+ tok/s | Recommended minimum |
| **A100 GPU** | 500+ tok/s | Enterprise grade |

---

## 🔍 Troubleshooting

### ❌ CUDA Out of Memory

**Solution**: Reduce batch size and sequence length

```python
TRAIN_BATCH_SIZE = 2           # Reduce from 4
MAX_SEQ_LENGTH = 256           # Reduce from 512
GRADIENT_ACCUMULATION_STEPS = 8  # Increase to compensate
```

### ❌ Slow Training Speed

**Checklist**:
- ✅ Using GPU (check `nvidia-smi`)
- ✅ `packing=True` enabled in trainer
- ✅ No background processes using GPU memory
- ✅ Sufficient free RAM on system

**Try**: Restart runtime and reduce `MAX_SEQ_LENGTH`



---

## 📚 Resources & References

### Papers & Documentation
- 📄 [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- 📄 [Mistral-7B Technical Report](https://arxiv.org/abs/2310.06825)
- 📖 [Transformers Library Docs](https://huggingface.co/docs/transformers/)

### Tools & Frameworks
- 🔗 [Unsloth GitHub](https://github.com/unslothai/unsloth)
- 🔗 [Weights & Biases](https://wandb.ai/)
- 🔗 [HuggingFace Hub](https://huggingface.co/)

### Datasets
- 📊 [SST2 Dataset](https://huggingface.co/datasets/stanfordnlp/sst2)
- 📊 [IMDB Reviews](https://huggingface.co/datasets/imdb)
- 📊 [Twitter Sentiment](https://huggingface.co/datasets/carblacac/twitter-sentiment-analysis)

---

## 🚀 Advanced Usage

### Fine-tune on Custom Dataset

```python
# Replace in notebook
dataset = load_dataset("your_dataset_name")

# Or load from local CSV
import pandas as pd
df = pd.read_csv("sentiments.csv")
dataset = Dataset.from_pandas(df)
```

### Deploy to Production

```python
from transformers import pipeline
import torch

model_id = "Basanta55/mistral-7b-sst2-sentiment"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

# Use with batching for efficiency
results = pipe(
    ["Great movie!", "Terrible experience."],
    batch_size=2
)
```

---

## 🤝 Contributing

We welcome contributions! Please:

1. 🍴 **Fork** the repository
2. 🌿 **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. 📝 **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. 📤 **Push** to branch (`git push origin feature/amazing-feature`)
5. 🔀 **Submit** a Pull Request

### Contribution Ideas
- Test on new datasets (IMDB, Twitter, etc.)
- Experiment with different hyperparameters
- Add support for other models (Llama, Phi, etc.)
- Create comparison benchmarks
- Improve documentation

---



<div align="center">

**Made with ❤️ by [Basanta Pokharel](https://github.com/yourusername)**

[⬆ Back to Top](#mistral-7b-fine-tuning-on-sst2-sentiment-analysis)

</div>
