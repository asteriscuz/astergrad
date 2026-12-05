# astergrad

autograd + a tiny neural net library, from scratch, in numpy.

it trains an MLP on MNIST to **96.04%**, and when you give it the same starting weights as PyTorch, it matches PyTorch's loss and accuracy exactly. not "close". the same.

**[try the demo →](https://huggingface.co/spaces/asteriscuz/astergrad-digits)** draw a digit and see what it guesses. the model was trained entirely with astergrad.

## why

I kept calling `loss.backward()` without really knowing what happens inside it. so I built it.

started with Karpathy's micrograd (scalar autograd, one number at a time), then rewrote it for tensors: broadcasting, matmul gradients, a stable log-softmax, layers, losses, an optimizer, a data loader. no torch inside. just numpy and the chain rule.

## vs PyTorch

same model (784 → 128 → relu → 10), same initial weights, same batch order, float64 on both sides. SGD, lr 0.1, batch 64, 3 epochs.

| epoch | astergrad loss | torch loss | astergrad acc | torch acc |
|------:|---------------:|-----------:|--------------:|----------:|
| 1 | 0.4026 | 0.4026 | 93.13% | 93.13% |
| 2 | 0.2145 | 0.2145 | 94.31% | 94.31% |
| 3 | 0.1602 | 0.1602 | 96.04% | 96.04% |

first batch loss: `2.377949` in both.

![loss curves](results/loss_curves.png)

### it's ~4x slower. here's why

1.73 s/epoch vs 0.42 s for torch. which honestly is better than I expected:

- every op creates a python object + a python closure for its backward. torch does that in C++.
- the graph gets rebuilt and topo-sorted in python on every backward pass.
- torch has fused kernels (log-softmax + cross-entropy in one go). astergrad builds them out of 5–6 small ops, and each one allocates new arrays.

## what's inside

```
astergrad/
├── value.py       scalar autograd, where it started
├── tensor.py      the actual engine
├── nn.py          Module, Linear, ReLU, Sequential
├── functional.py  cross_entropy, mse_loss
├── optim.py       SGD
└── data.py        DataLoader
```

ops: `+ - * / **`, `@`, `sum`, `mean`, `max`, `exp`, `log`, `relu`, `reshape`, `log_softmax`, `detach`. all of them backprop, broadcasting included.

looks like torch on purpose:

```python
model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
opt = SGD(model.parameters(), lr=0.1)

loss = cross_entropy(model(Tensor(x)), y)
opt.zero_grad()
loss.backward()
opt.step()
```

## run it

```bash
git clone https://github.com/asteriscuz/astergrad.git
cd astergrad
pip install -e .
pytest   # every gradient is checked against PyTorch and against finite differences
```

```bash
pip install -r requirements-dev.txt   # torch, sklearn, matplotlib, pytest
python examples/train_mnist.py      # train
python examples/compare_pytorch.py  # the table above (needs torch, sklearn, matplotlib)
python app.py                       # the demo (needs gradio, pillow)
```

## limitations

- CPU only, float64 everywhere
- `matmul` wants 2-D+ inputs
- no conv, pooling, dropout or batchnorm (yet)
- plain SGD only
- no `no_grad`, so evaluation still builds a graph
- `max` splits the gradient on ties. torch's `max(dim)` gives it all to one index
- the demo just squashes the canvas to 28×28 without centring, so it works best on large, centred digits, since MNIST digits are centred. it also mixes up 4 and 9 sometimes, like most MLPs.

## next

- momentum, then Adam
- `no_grad`
- dropout, batchnorm
- Conv2d, then MLP vs CNN on the same data

## credits

inspired by [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy. the way I did `sum`, `max` and `unbroadcast` follows gumran's [mgp](https://github.com/gumran/mgp) and the post "Building A Tensor micrograd".

other things that helped along the way:

- [deeplygrad, part 2: teaching our autograd to classify MNIST digits](https://mandliya.github.io/blog/2026/deeplygrad-part-2-teaching-our-autograd-to-classify-mnist-digits/) by mandliya
- [a deep network like in PyTorch](https://breno.bearblog.dev/a-deep-network-like-in-pytorch/) by breno
- [joelnet](https://github.com/joelgrus/joelnet) by Joel Grus, for how to structure layers and the training loop
