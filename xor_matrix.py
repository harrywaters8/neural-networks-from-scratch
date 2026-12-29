import numpy as np

learning_rate = 0.5

inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
answers = np.array([0, 1, 1, 0])

hidden_weights = np.random.uniform(-1, 1, (3, 2))
hidden_biases = np.random.uniform(-1, 1, (3))
output_weights = np.random.uniform(-1, 1, (1, 3))
output_biases = np.random.uniform(-1, 1, (1))

def sigmoid(total):
    return 1 / (1 + (np.exp(-total)))

for epoch in range(100000):
    loss = 0
    for x, answer in zip(inputs, answers):
        hidden = sigmoid(hidden_weights @ x + hidden_biases)
        guess = sigmoid(output_weights @ hidden + output_biases)
        
        error = answer - guess
        loss += error**2
        
        output_blame = error * (guess * (1-guess))
        hidden_blame = (output_weights.T @ output_blame) * (hidden * (1 - hidden))
        hidden_weights += learning_rate * np.outer(hidden_blame, x)
        hidden_biases += learning_rate * hidden_blame
        
        output_weights += learning_rate * np.outer(output_blame, hidden)
        output_biases += learning_rate * output_blame
    
    if epoch % 1000 == 0:
        print(epoch, loss[0])
        
print("After training:")
for x, answer in zip(inputs, answers):
    hidden = sigmoid(hidden_weights @ x + hidden_biases)
    guess = sigmoid(output_weights @ hidden + output_biases)
    print(x, "answer:", answer, "guess:", guess.round(2)) 