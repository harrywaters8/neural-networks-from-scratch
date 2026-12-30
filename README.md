# Neural networks from scratch

I'm learning how neural networks work by building them in Python, starting
with a single neuron and working up to a network that teaches itself.

## The files

| File | What it does |
|---|---|
| `single_neuron.py` | One neuron (a perceptron) that learns AND from examples |
| `xor_by_hand.py` | Three neurons that solve XOR, using weights set by hand |
| `xor_scalar.py` | A network that learns XOR itself, one number at a time |
| `xor_matrix.py` | The same idea using NumPy matrices, a whole layer at a time |
| `digit_recogniser.py` | Learns to read handwritten digits from the MNIST dataset |

## How it works

Each neuron multiplies its inputs by weights, adds them up along with a bias,
and turns the total into an output. The networks that learn then repeat four
steps:

1. **Guess** using the current weights
2. **Check** how wrong the guess was
3. **Blame** each neuron for its share of the error (backpropagation)
4. **Nudge** the weights to be slightly less wrong

The rule for XOR is never written in the code. The network finds weights that
work from four examples.

## What I learned

- A single neuron can only draw one straight line through the inputs. That is
  enough for AND and OR, but no straight line can separate XOR.
- Adding a hidden layer fixes this, because each hidden neuron can spot
  something different and the output neuron combines them.
- Weights have to start random. If the hidden neurons started the same, they
  would get the same nudges and never become different.
- Training can get stuck on an unlucky start. With two hidden neurons it
  failed about 1 time in 5, and with three it hardly ever did.
- Matrices don't change the maths, but they make a network much easier to
  grow. Adding neurons means changing a few numbers, not writing new lines.

## How to run

You need Python 3. `xor_matrix.py` also needs NumPy:

```
pip install numpy
```

Then run any file, for example `python xor_scalar.py`. If an XOR network
doesn't get all four answers right, run it again for new random weights.

## The digit recogniser

`digit_recogniser.py` uses the same four steps on 28 x 28 pictures of
handwritten digits. It has 784 inputs, 16 hidden neurons and 10 outputs, one
for each digit, and gets about 94% right. It needs NumPy and Matplotlib
(`pip install numpy matplotlib`).

## Next

I'm now working on a handwriting recognition tool, starting with getting the
network to read digits I've written myself.
