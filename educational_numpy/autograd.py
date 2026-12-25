"""Autodiferenciação reversa mínima. NumPy fornece arrays, não gradientes."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


_GRAD_ENABLED = ContextVar("numpy_grad_enabled", default=True)


@contextmanager
def no_grad():
    """Run Tensor operations without retaining parents or backward callbacks."""
    token = _GRAD_ENABLED.set(False)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)


def unbroadcast(grad,shape):
    while grad.ndim>len(shape):
        grad=grad.sum(axis=0)
    for axis,size in enumerate(shape):
        if size==1 and grad.shape[axis]!=1:
            grad=grad.sum(axis=axis,keepdims=True)
    return grad.reshape(shape)

class Tensor:
    def __init__(self,data,requires_grad=False,parents=()):
        self.data=np.asarray(data)
        self.requires_grad=requires_grad and (not parents or _GRAD_ENABLED.get())
        self.parents=parents if self.requires_grad else ()
        self.grad=None
        self._backward=None

    def add_grad(self,grad):
        if self.requires_grad:
            grad=unbroadcast(grad,self.data.shape)
            self.grad=grad.copy() if self.grad is None else self.grad+grad

    def backward(self, *, release=False):
        if self.data.size!=1:
            raise ValueError("backward requer loss escalar")
        if not self.requires_grad:
            return
        if not self.parents:
            self.add_grad(np.ones_like(self.data))
            return
        order=[]
        seen=set()
        # Iterative postorder also handles very deep shared blocks.
        pending = [(self, False)]
        while pending:
            t, expanded = pending.pop()
            if expanded:
                order.append(t)
            elif t not in seen:
                seen.add(t)
                pending.append((t, True))
                pending.extend((parent, False) for parent in reversed(t.parents))
        seen.clear()
        # Clear only intermediates; shared parameter leaves should accumulate
        # gradients across backward calls (including separate microbatches).
        for t in order:
            if t.parents:
                t.grad=None
        self.grad=np.ones_like(self.data)
        while order:
            t = order.pop()
            if t.grad is not None and t._backward is not None:
                t._backward()
            if release and t.parents:
                # Single-use training graph. Preserve parameter gradients.
                t._backward = None
                t.parents = ()
                t.grad = None

    @staticmethod
    def wrap(x):
        return x if isinstance(x,Tensor) else Tensor(x)

    def _operand(self,x):
        # Treat Python literal scalars as weakly typed, preserving explicit
        # NumPy arrays and Tensor operands for intentional mixed precision.
        if type(x) in (int,float) and self.data.dtype.kind=="f":
            return Tensor(np.asarray(x,dtype=self.data.dtype))
        return self.wrap(x)

    def _binary(self,other,forward,backward):
        b=self._operand(other)
        a=self
        o=Tensor(forward(a.data,b.data),a.requires_grad or b.requires_grad,(a,b))
        if o.requires_grad:
            def back():
                da,db=backward(o.grad,a.data,b.data)
                a.add_grad(da)
                b.add_grad(db)
            o._backward=back
        return o

    def __add__(self,x):
        return self._binary(x,lambda a,b:a+b,lambda g,a,b:(g,g))
    __radd__=__add__

    def __neg__(self):
        return self * -1

    def __sub__(self,x):
        return self + (-self._operand(x))

    def __mul__(self,x):
        return self._binary(x,lambda a,b:a*b,lambda g,a,b:(g*b,g*a))
    __rmul__=__mul__

    def __pow__(self,n):
        o=Tensor(self.data**n,self.requires_grad,(self,))
        if o.requires_grad:
            o._backward=lambda:self.add_grad(o.grad*n*self.data**(n-1))
        return o

    def __truediv__(self,x):
        return self * (self._operand(x)**-1.)

    def __matmul__(self,x):
        return self._binary(x,np.matmul,lambda g,a,b:(
            g@np.swapaxes(b,-1,-2),np.swapaxes(a,-1,-2)@g))

    def reshape(self,*shape):
        o=Tensor(self.data.reshape(*shape),self.requires_grad,(self,))
        if o.requires_grad:
            o._backward=lambda:self.add_grad(o.grad.reshape(self.data.shape))
        return o

    def transpose(self,*axes):
        o=Tensor(self.data.transpose(*axes),self.requires_grad,(self,))
        if o.requires_grad:
            inverse=np.argsort(axes)
            o._backward=lambda:self.add_grad(o.grad.transpose(*inverse))
        return o

    def __getitem__(self,key):
        o=Tensor(self.data[key],self.requires_grad,(self,))
        if o.requires_grad:
            def back():
                g=np.zeros_like(self.data)
                np.add.at(g,key,o.grad)
                self.add_grad(g)
            o._backward=back
        return o

    def mean(self,axis=-1,keepdims=False):
        o=Tensor(self.data.mean(axis=axis,keepdims=keepdims),self.requires_grad,(self,))
        if o.requires_grad:
            def back():
                g=o.grad if keepdims else np.expand_dims(o.grad,axis)
                self.add_grad(np.broadcast_to(g,self.data.shape)/self.data.shape[axis])
            o._backward=back
        return o

    def silu(self):
        # Sigmoid estável, derivada fechada: sigmoid(x)+x*sigmoid(x)*(1-sigmoid(x)).
        x=self.data
        sig=np.exp(-np.logaddexp(0,-x))
        o=Tensor(x*sig,self.requires_grad,(self,))
        if o.requires_grad:
            o._backward=lambda:self.add_grad(o.grad*(sig+x*sig*(1-sig)))
        return o

    def softmax(self):
        x=self.data-self.data.max(axis=-1,keepdims=True)
        ex=np.exp(x)
        p=ex/ex.sum(axis=-1,keepdims=True)
        o=Tensor(p,self.requires_grad,(self,))
        if o.requires_grad:
            o._backward=lambda:self.add_grad(p*(o.grad-(o.grad*p).sum(axis=-1,keepdims=True)))
        return o

def stack(tensors,axis=-1):
    ts=[Tensor.wrap(t) for t in tensors]
    o=Tensor(np.stack([t.data for t in ts],axis=axis),any(t.requires_grad for t in ts),tuple(ts))
    if o.requires_grad:
        def back():
            for i,t in enumerate(ts):
                t.add_grad(np.take(o.grad,i,axis=axis))
        o._backward=back
    return o

def cross_entropy(logits,targets):
    shape=logits.data.shape
    a=logits.data.reshape(-1,shape[-1])
    y=np.asarray(targets).reshape(-1)
    if (len(y)!=len(a) or not len(y) or y.dtype.kind not in "iu"
            or np.any(y<0) or np.any(y>=shape[-1])):
        raise ValueError("Alvos incompatíveis")
    z=a-a.max(axis=-1,keepdims=True)
    ex=np.exp(z)
    denom=ex.sum(axis=-1,keepdims=True)
    n=len(y)
    value=(np.log(denom[:,0])-z[np.arange(n),y]).mean()
    out=Tensor(value,logits.requires_grad,(logits,))
    if out.requires_grad:
        def back():
            g=ex/denom
            g[np.arange(n),y]-=1
            logits.add_grad((g.reshape(shape)/n)*out.grad)
        out._backward=back
    return out


def scatter_tokens(values, mask):
    """Inverso de x[mask] para máscara booleana de batch × tempo."""
    restored = np.zeros((*mask.shape, values.data.shape[-1]), dtype=values.data.dtype)
    restored[mask] = values.data
    out = Tensor(restored, values.requires_grad, (values,))
    if out.requires_grad:
        out._backward = lambda: values.add_grad(out.grad[mask])
    return out
