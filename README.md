# superfloat

A computer stores a number as bits. A float uses some of those bits to say
where the point is. Superfloat does not. The point is fixed, so every number is
an integer divided by a constant.

Atreides is a chip designed to compute with these numbers. This library does
the same arithmetic in Python, on your own computer. You install it as
`superfloat` and import it as `sf`.

```
pip install superfloat
```

It needs Python 3.10 or newer, and NumPy.

## The number

An sf16 number has 16 bits. One bit is the sign. The other 15 hold an integer
from 0 to 32767. The value is that integer divided by 32768.

To store 0.1, we need 0.1 × 32768 = 3276.8. That is not an integer, so we store
the nearest one, 3277. Reading it back gives 3277 / 32768 = 0.100006.

```python
import sf

x = sf.sf16(0.1)
x           # sf16(0.100006103515625)
x.code      # 3277
```

Three things follow from this:

- The gap between one number and the next is always 1 / 32768, about 0.00003.
- The largest number is 32767 / 32768 = 0.99997. You cannot store 1 or -1.
- There is no infinity and no NaN.

There are smaller types too, from `sf.sf4` to `sf.sf15`. They work the same way
with fewer bits. sf8 divides by 128, so it stores 0.1 as 13 / 128 = 0.1016.

## Arithmetic

To add two numbers, add their integers. This is exact, as long as the answer
fits.

To multiply two numbers, multiply their integers and divide by 32768. Whatever
is left after the point is dropped, not rounded.

```python
a = sf.sf16(0.3)    # stored as 9830
a + a               # sf16(0.5999755859375)
a * a               # sf16(0.0899658203125)
```

Here 9830 × 9830 / 32768 = 2948.88. The library keeps 2948, and
2948 / 32768 = 0.08997. A float would give you 0.09. The chip drops the .88, so
this library drops it too.

## When the answer does not fit

0.75 + 0.5 = 1.25, and the largest number we can store is 0.99997. The chip
stores 0.99997 and carries on. On your computer, Python stops with an error, so
that you notice. If you turn the error off, you get the value the chip stores.

```python
b, c = sf.sf16(0.75), sf.sf16(0.5)

b + c                               # SFOverflowError

with sf.errstate(over="ignore"):
    b + c                           # sf16(0.999969482421875)
```

There are four cases like this:

| What happened | The value you get | What Python does by default |
|---|---|---|
| The answer is too big | The largest number, with the right sign | Stops with `SFOverflowError` |
| A product is too small to store | 0 | Warns with `SFUnderflowWarning` |
| You divided by zero | The largest number, with the sign of the top number (0 / 0 gives 0) | Stops with `SFZeroDivisionError` |
| There is no answer, such as the square root of a negative number | 0 | Stops with `SFInvalidError` |

Dividing `a / b` only fits when `a` is smaller than `b`, ignoring signs. The
chip has no divide or square root instruction, so those two run only on your
computer.

You can set each case to `"raise"`, `"warn"` or `"ignore"`. The names are
`over`, `under`, `divide` and `invalid`.

## Arrays

Arrays work like NumPy arrays. Each element follows the rules above.

```python
x = sf.array([0.10, -0.25, 0.50], dtype=sf.sf16)
w = sf.array([0.50, 0.50, 0.50], dtype=sf.sf16)

x * w           # each element times each element
x @ w           # multiply, then add up: sf16(0.17498779296875)
x.numpy()       # back to ordinary floats
```

An array can also be placed on a device. The device named `"atreides"` is a
stand-in for the chip that runs on your computer.

```python
xd = sf.asarray([0.75, 0.10], dtype=sf.sf16, device="atreides")
yd = sf.asarray([0.50, 0.10], dtype=sf.sf16, device="atreides")

r = xd + yd     # [0.99997, 0.20001], with a warning
r.status        # what is known about answers that did not fit
```

This differs from the last section. An answer that is too big does not stop
Python here, because the chip has no way to report it. You get 0.99997, and
`r.status` tells you what the library could work out. If it can see beforehand
that every answer will be too big, it refuses to run.

## PyTorch models

```
pip install "superfloat[torch]"
```

A model is mostly multiplying and adding, so it can run on these numbers.
`convert` replaces the layers that do most of that work, `Linear` and `Conv2d`,
with versions that compute in sf16. The other layers stay in float.

```python
import torch
import sf.torch as sft

model = torch.nn.Sequential(
    torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))

sf_model = sft.convert(model, dtype=sf.sf16)
out = sf_model(torch.rand(1, 64))
sft.last_status(sf_model)       # for each layer, what did not fit
```

Weights and inputs in a model can be bigger than 1. So `convert` divides them
by a constant to bring them inside the range, and multiplies the answer back at
the end. By default the constant is large enough that no sum inside a layer can
go past the edge. You can train a converted model too.

To see how much accuracy this costs, we measured GPT-2 on part of the WikiText-2
test set. The score is perplexity, where lower is better. In float it is 49.538.
In sf16 it is 49.526, almost the same. This was computed on an ordinary
computer, not on the chip.

That test used `sft.convert(model, "sf16", accumulate="wide")`. By default, every
product is cut to 16 bits before it is added. With `"wide"`, the products are added
up with more bits, and the total is rounded once at the end.

## Your own kernels

A kernel is a small function that runs many times at once, each time on a
different piece of the data. This one computes `a * x + y`, 256 numbers at a
time.

```python
@sf.jit
def axpy(a, x_ptr, y_ptr, out_ptr, n, BLOCK: sf.constexpr):
    i = sf.program_id(0) * BLOCK + sf.arange(0, BLOCK)    # which numbers are mine
    inside = i < n                                        # do not go past the end
    x = sf.load(x_ptr + i, mask=inside)
    y = sf.load(y_ptr + i, mask=inside)
    sf.store(out_ptr + i, sf.fma(a, x, y), mask=inside)   # a * x + y

n = 1000
dev = sf.device("atreides-sim")
x = dev.upload([0.5] * n)
y = dev.upload([0.25] * n)
out = dev.alloc(n)

r = axpy[(sf.cdiv(n, 256),)](sf.sf16(0.75), x, y, out, n, BLOCK=256)
dev.download(out)       # every element is 0.625
r.cycles                # the simulator's count of clock cycles
```

If you have used Triton, this is the same style. If you have used CUDA, there is
`@sf.kernel`, where you write the code for one thread. Kernels work in sf16
only, and today they run only on the simulator, `"atreides-sim"`.

## What works and what does not

Works today, on your computer:

- Single numbers and arrays, from sf4 to sf16
- PyTorch models
- Your own kernels, on the simulator that comes with this library

Does not work yet:

- Running on a real chip. Every result so far comes from an ordinary computer.
- Compiling your own kernels for the chip. The compiler is still being written.

`sft.run_on_chip` runs a model on a more detailed model of the chip, which counts
every clock cycle. That chip model is not on PyPI, so this function does not
work from `pip install` alone.

## How we check it

We wrote the arithmetic a second time, using exact fractions, and compare the two
integer by integer. The two must be equal. For sf4 to sf10 we check
every possible pair of numbers on every change to the code. For sf16 there are
about 4 billion pairs, so that check runs every night.

## More

- [Documentation](https://docs.superfloat.si)
- [Every function](https://github.com/superfloat/superfloat.python/blob/main/docs/API.md)
- [Source code](https://github.com/superfloat/superfloat.python)
- [How it is tested](https://github.com/superfloat/superfloat.python/blob/main/docs/TESTING.md)

To work on the library itself:

```
git clone https://github.com/superfloat/superfloat.python
cd superfloat.python
pip install -e ".[test]"
pytest -m "not slow"
```

## License

You can use it for free to write and run software for Atreides, and for research
on the number format, on any computer. You cannot use it in a product that runs
on other hardware, or to design other hardware. The
[license](https://github.com/superfloat/superfloat.python/blob/main/LICENSE) has
the full terms. Copyright (c) 2026 Superfloat Private Limited
([superfloat.si](https://superfloat.si)).
