def neuron(x1, x2, w1, w2, bias):
    total = x1 * w1 + x2 * w2 + bias
    return 1 if total > 0 else 0

for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    or_out = neuron(x1, x2, 1, 1, -0.5)
    and_out = neuron(x1, x2, 1, 1, -1.5)
    xor_out = neuron(or_out, and_out, 1, -1, -0.5)
    print(x1, x2, "OR:", or_out, "AND:", and_out, "XOR:", xor_out)