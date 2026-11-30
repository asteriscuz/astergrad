import numpy as np
from .tensor import Tensor

class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)
            

class Linear(Module):
    def __init__(self, nin, nout, bias = True):
        self.weight = Tensor(np.random.randn(nin, nout) / (np.sqrt(nin)))
        self.bias = Tensor(np.zeros(nout)) if bias else None
        
    def __call__(self, x): #forward pass
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out
                                                                                                                    
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])
        
        
class ReLU(Module):
    def __call__(self, x):
        return x.relu()
    

class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)
        
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        params = []
        for layer in self.layers:
            for p in layer.parameters():
                params.append(p)
        return params
