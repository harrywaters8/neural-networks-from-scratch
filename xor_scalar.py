import random
import math

learning_rate = 0.5
data = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
    ]

def neuron(inputs, weights):
    total = weights[-1]
    for x, w in zip(inputs, weights):
        total += x * w
    return 1 / (1 + math.exp(-total))

neurons = [
    [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)],
    ]

for epoch in range(100000):
    loss = 0

    for x1, x2, answer in data:
        a_out = neuron([x1, x2], neurons[0])
        b_out = neuron([x1, x2], neurons[1])
        c_out = neuron([x1, x2], neurons[2])
        guess = neuron([a_out, b_out, c_out], neurons[3])
        error = answer - guess
        loss += error ** 2

        out_blame = error * (guess * (1 - guess))
        a_blame = out_blame * neurons[3][0] * (a_out * (1 - a_out))
        b_blame = out_blame * neurons[3][1] * (b_out * (1 - b_out))
        c_blame = out_blame * neurons[3][2] * (c_out * (1 - c_out))

        neurons[0][0] += learning_rate * a_blame * x1
        neurons[0][1] += learning_rate * a_blame * x2
        neurons[0][2] += learning_rate * a_blame

        neurons[1][0] += learning_rate * b_blame * x1
        neurons[1][1] += learning_rate * b_blame * x2
        neurons[1][2] += learning_rate * b_blame

        neurons[2][0] += learning_rate * c_blame * x1
        neurons[2][1] += learning_rate * c_blame * x2
        neurons[2][2] += learning_rate * c_blame

        neurons[3][0] += learning_rate * out_blame * a_out
        neurons[3][1] += learning_rate * out_blame * b_out
        neurons[3][2] += learning_rate * out_blame * c_out
        neurons[3][3] += learning_rate * out_blame

    if epoch % 1000 == 0:
        print(epoch, loss)

print("After training:")

for x1, x2, answer in data:
    a_out = neuron([x1, x2], neurons[0])
    b_out = neuron([x1, x2], neurons[1])
    c_out = neuron([x1, x2], neurons[2])
    guess = neuron([a_out, b_out, c_out], neurons[3])
    print(x1, x2, "answer:", answer, "guess:", round(guess, 2))