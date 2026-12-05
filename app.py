import numpy as np
import gradio as gr
from PIL import Image

# Hugging Face only gave this Space ZeroGPU hardware, which requires one
# function marked with @spaces.GPU. The model itself runs in NumPy on the CPU.

try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    gpu = lambda fn: fn

from astergrad.tensor import Tensor
from astergrad.nn import Linear, ReLU, Sequential

model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
saved = np.load("weights/mnist_mlp.npz")
for i, p in enumerate(model.parameters()):
    p.data = saved[f"param_{i}"]

@gpu
def predict(drawing):
    if drawing is None:
        return None
    img = np.asarray(drawing["composite"], dtype=float)

    gray = img[..., :3].mean(axis=-1)
    alpha = img[..., 3] / 255 if img.shape[-1] == 4 else 1.0
    ink = (255 - gray) * alpha   # invert: white digit on black, like MNIST

    small = Image.fromarray(ink.astype(np.uint8)).resize((28, 28))
    x = (np.asarray(small) / 255).reshape(1, 784)

    probs = model(Tensor(x)).log_softmax(dim=1).exp().data[0]
    return {str(d): float(probs[d]) for d in range(10)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Sketchpad(type="numpy", brush=gr.Brush(default_size=25, colors=["#000000"], color_mode="fixed")),
    outputs=gr.Label(num_top_classes=3),
    title="astergrad: draw a digit",
    description="A 784-128-10 MLP trained on MNIST with astergrad, my NumPy autograd library. Draw large and centred.",
)

if __name__ == "__main__":
    demo.launch()