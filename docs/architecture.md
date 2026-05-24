# Architecture & Design Decisions

This document walks through the design of NeuralForge — why specific choices
were made and how the framework hangs together.

## 1. Reverse-Mode Autograd via a Dynamic Computation Graph

Every `Tensor` operation that involves at least one input with
`requires_grad=True` produces a new Tensor with two pieces of bookkeeping:

- `_parents`: the input Tensors that contributed to this one
- `_grad_fn`: a closure that, given the incoming gradient `dL/d(out)`, knows
  how to compute and accumulate `dL/d(parent)` for each parent

When `out.backward()` is called, we:

1. **Topologically sort** the computation graph starting from `out`. This
   ensures we process a node only after all its descendants have been
   processed, so by the time we call a node's `grad_fn`, its `grad` field
   already holds the full sum of contributions from downstream nodes.
2. **Walk the graph in reverse**, invoking each node's `grad_fn` with its
   accumulated gradient. The `grad_fn` distributes that gradient to the
   parents (via `_accumulate`, which handles broadcasting).

This is the same pattern PyTorch uses (its "tape-based autograd"). The
graph is *dynamic*: it's built on each forward pass, which means control
flow (if-statements, loops, dynamic shapes) in your model code Just Works
— a key advantage over the static graphs of TensorFlow 1.x.

### Why closures instead of grad-function classes?

PyTorch uses subclasses of `torch.autograd.Function` with `forward()` and
`backward()` static methods. We use closures over the locals of each forward
function instead. Closures are simpler, work fine in pure Python, and let
each forward function capture exactly the intermediates it needs for its
own backward. The trade-off is that closures are slightly harder to
serialize — fine for our purposes.

## 2. Broadcasting in the Backward Pass

The single most subtle piece of any autograd implementation is handling
broadcasting correctly. Consider:

```python
x = Tensor(np.ones((4, 3)), requires_grad=True)
b = Tensor(np.zeros((3,)),   requires_grad=True)
y = x + b   # broadcasts b across the batch dimension
loss = y.sum()
loss.backward()
```

The upstream gradient flowing into `+` is `ones((4, 3))`. For `x`, the
gradient is simply `ones((4, 3))` — same shape. For `b`, though, we need
`(3,)`, and the value should be the sum across the batch dim. This is what
`_unbroadcast` does: it walks the difference between the upstream gradient
shape and the original parameter shape, summing over any dims that were
broadcast. Get this wrong and 90% of your gradient checks fail.

## 3. Module / Parameter Pattern

`Module` provides:

- Automatic submodule registration via `__setattr__` (assigning a `Module`
  attribute registers it)
- Recursive parameter collection via `parameters()`
- A `train()`/`eval()` switch that propagates through children — needed so
  `Dropout` and `BatchNorm` can behave differently at training vs. inference

This is a near-exact port of PyTorch's `nn.Module` design, chosen because
it's already familiar to anyone who has used PyTorch.

## 4. Conv2D via im2col

Naive Conv2D in pure Python with 6 nested loops takes seconds per forward
pass on tiny inputs. The **im2col** trick rearranges the input so that
convolution becomes a single matrix multiplication, which NumPy executes
at BLAS speed.

The same trick is used by cuDNN's `IMPLICIT_GEMM` algorithm, Caffe, and
most CPU inference engines. It uses extra memory (the unfolded matrix is
`kernel_h * kernel_w` times larger than the input), so production GPU
kernels often use Winograd or direct convolution for small kernels, but
im2col is the right starting point.

## 5. Stable Numerical Operations

A few places where naive math goes wrong:

- **Softmax overflow.** `exp(x)` overflows for large `x`. We subtract the
  max before exponentiating: `softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))`.
  This is the standard trick.
- **log-softmax via logsumexp.** Computing `log(softmax(x))` separately
  loses precision; we use `x - logsumexp(x)` directly.
- **CrossEntropyLoss on logits.** Combines log-softmax + NLL into a single
  fused op, matching PyTorch's `CrossEntropyLoss(logits, labels)`.
- **BCEWithLogitsLoss.** Avoids `log(1 - sigmoid(x))` (which can overflow
  for very negative x) using the equivalent `max(x, 0) - x*y + log(1+exp(-|x|))`.

## 6. Pre-Norm Transformer Blocks

`TransformerBlock` uses **pre-norm** (LayerNorm before each sublayer)
rather than post-norm. Post-norm was the original (Vaswani et al. 2017)
but trains poorly at depth without learning-rate warmup tricks. Pre-norm,
introduced by Xiong et al. (2020), is what GPT-2/3, Llama, and most modern
transformers use. The change is a one-line difference but it makes a
qualitative difference in training stability.

## 7. AdamW vs Adam

`AdamW` (Loshchilov & Hutter 2017) applies weight decay *after* the
adaptive update rather than mixing it into the gradient. The result is
that weight decay becomes a true L2 shrinkage on the weights, independent
of per-parameter gradient magnitudes. Empirically, this generalizes
better; it's the default in HuggingFace transformers training.

## 8. Things We Did *Not* Implement (And Why)

This is a teaching framework, not a production one. Notable omissions:

- **GPU support.** Pure NumPy is CPU-only. A real version would dispatch
  to CuPy / a custom CUDA backend.
- **Mixed precision.** Float64 throughout. Real frameworks use FP16/BF16
  with loss scaling.
- **Distributed training.** No data or model parallelism.
- **JIT compilation.** Real frameworks fuse ops via Triton/XLA/TorchInductor.
- **Static type checking on Tensor shapes.** Would require a more complex
  type system (think: jaxtyping, torchtyping).

These are all in scope for future work — but for the purpose of *understanding*
how PyTorch works internally, the current implementation is complete.
