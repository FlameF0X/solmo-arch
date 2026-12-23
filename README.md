# SoLMo Architecture

A compact PyTorch implementation of the **SoLMo** language model architecture. SoLMo combines channel-wise diagonal state-space model (SSM) blocks with SwiGLU feed-forward networks and RMS normalization.

The implementation is designed to be easy to inspect, customize, and train. It supports both FFT-accelerated sequence processing and recurrent single-token inference.

## Features

- Channel-wise diagonal SSM layers with learnable log time constants
- FFT-based convolution for efficient sequence processing
- Recurrent `step()` API for autoregressive inference
- SwiGLU feed-forward blocks
- RMSNorm and tied input/output embeddings
- Optional gradient checkpointing
- Optional per-activation-gradient clipping
- FP16/BF16-friendly activation routing

## Requirements

- Python 3.9 or newer
- PyTorch

Install PyTorch following the instructions for your platform, then add the repository to your Python path.

## Quick start

```python
import torch
from arch import SoLMoConfig, SoLMoLM

config = SoLMoConfig(
    vocab_size=32_000,
    seq_len=1024,
)

model = SoLMoLM(config)
input_ids = torch.randint(0, config.vocab_size, (2, 128))

logits = model(input_ids)
print(logits.shape)  # [2, 128, 32000]
```

The `forward()` method returns logits over the vocabulary. The embedding table is shared with the output projection.

## Architecture

Each SoLMo block applies two residual sublayers:

```text
x = x + DiagonalSSM(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

The default `29`-layer configuration uses a model width of `512` and a feed-forward width of `1536`. The SSM time constants are initialized log-uniformly between `min_tau` and `max_tau`.

For an input sequence `x`, the diagonal SSM is described by:

```text
s[t] = a * s[t-1] + (1 - a) * SiLU(u[t])
y[t] = s[t] * sigmoid(gate[t])
```

The sequence implementation constructs a convolution kernel and applies it with FFTs. This is the recommended path for batched training and parallel processing.

## Configuration

`SoLMoConfig` exposes the following options:

| Option | Default | Description |
|---|---:|---|
| `vocab_size` | required | Vocabulary size |
| `seq_len` | `1024` | Intended context length |
| `d_model` | `512` | Hidden dimension |
| `n_layers` | `29` | Number of SoLMo blocks |
| `d_ff` | `1536` | SwiGLU hidden dimension |
| `min_tau` | `1.0` | Minimum initial SSM time constant |
| `max_tau` | `1024.0` | Maximum initial SSM time constant |
| `architecture` | `"SoLMoDiagonalSSM"` | Architecture identifier |
| `attention` | `False` | Attention flag; reserved for configuration compatibility |
| `tied_embeddings` | `True` | Tie input embeddings to the output projection |
| `grad_checkpointing` | `False` | Recompute block activations during backpropagation |
| `act_grad_clip_norm` | `0.0` | Per-sequence activation gradient clipping limit; `0` disables clipping |
| `act_grad_clip_layers` | `None` | Block indices to clip; `None` clips all blocks |

Example small configuration:

```python
config = SoLMoConfig(
    vocab_size=8_000,
    seq_len=512,
    d_model=256,
    n_layers=8,
    d_ff=768,
)
```

Use `parameter_count(config)` to estimate the model parameter count:

```python
from arch import parameter_count

print(f"{parameter_count(config):,} parameters")
```

## Recurrent inference

Use `step()` to process one token at a time:

```python
import torch
from arch import SoLMoConfig, SoLMoLM

config = SoLMoConfig(vocab_size=32_000)
model = SoLMoLM(config).eval()

states = None
for token_id in [10, 20, 30]:
    input_ids = torch.tensor([token_id])
    logits, states = model.step(input_ids, states)
    next_token = logits.argmax(dim=-1)
```

`states` is a list containing one recurrent state tensor for each block. On the first call, it may be omitted and will be initialized automatically.

The recurrent step uses the same SSM decay and block updates as full-sequence forward processing.

## Training considerations

Enable gradient checkpointing with:

```python
config = SoLMoConfig(
    vocab_size=32_000,
    grad_checkpointing=True,
)
model = SoLMoLM(config)
model.train()
```

Gradient checkpointing is applied to block forward calls and is only active during training.

To clip activation gradients per sequence:

```python
config = SoLMoConfig(
    vocab_size=32_000,
    act_grad_clip_norm=1.0,
    act_grad_clip_layers=[0, 1, 2],
)
```

## API overview

- `SoLMoConfig` — model hyperparameters
- `RMSNorm` — root mean square normalization
- `DiagonalSSM` — parallel and recurrent diagonal SSM implementation
- `SwiGLU` — gated feed-forward network
- `SoLMoBlock` — SSM and SwiGLU residual block
- `ActivationGradClip` — custom per-sequence gradient clipping function
- `SoLMoLM` — complete language model
- `parameter_count(config)` — parameter count estimate

## File layout

```text
.
├── arch.py      # Architecture and model API
└── README.md    # Project documentation
```

## License

No license file is currently included. Add one before distributing or reusing this project.