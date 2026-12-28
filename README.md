# Learning Neuron

A single neuron (a perceptron) that learns the AND logic gate purely from
examples. The AND rule is never written in code - the neuron works it out for
itself by adjusting its own weights.

## How it works

The neuron takes two inputs, multiplies each by a weight, adds them up along
with a bias, and fires (outputs 1) if the total is above zero, otherwise it
outputs 0.

It starts with all weights at zero, so it guesses blindly. Then it trains: for
each example it makes a guess, measures the error (the correct answer minus its
guess), and nudges each weight slightly to be less wrong. Repeating this over
the examples many times, gradually moves the
weights until the neuron reproduces the AND truth table.

## What I learned

- The neuron discovers the rule from data instead of being told it. Change the
  answers in the `data` table to the OR truth table and the exact same code
  learns OR instead - no logic rewritten.
- It needs several passes to learn. Each epoch only nudges the weights a little,
  so after one or two passes it is still wrong on some inputs. It takes a handful
  of epochs before the weights settle into the right values.
- A single neuron can only draw one straight line through the inputs. AND works
  because one line can separate the single (1,1) case from the rest. This is also
  why a single neuron cannot learn XOR - no straight line can separate it, which
  is the reason real networks need a hidden layer.

## How to run

Run `neuron.py` with Python 3. Change the `data` table to teach it a different
logic gate.
