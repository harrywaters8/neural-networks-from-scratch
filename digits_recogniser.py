import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

#downloading
url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

if not os.path.exists("mnist.npz"):
    print("Downloading...")
    urllib.request.urlretrieve(url, "mnist.npz")
    
data = np.load("mnist.npz")
train_images = data["x_train"]
train_answers = data["y_train"]
test_images = data["x_test"]
test_answers = data["y_test"]

#plt.imshow(train_images[0], cmap="gray")
#plt.show()

learning_rate = 0.1

def sigmoid(total):
    return 1 / (1 + np.exp(-total))

train_inputs = train_images.reshape(60000, 784) / 255
test_inputs = test_images.reshape(10000, 784) / 255

hidden_weights = np.random.uniform(-0.1, 0.1, (16, 784))
hidden_biases = np.random.uniform(-0.1, 0.1, 16)
output_weights = np.random.uniform(-0.1, 0.1, (10, 16))
output_biases = np.random.uniform(-0.1, 0.1, 10)

for epoch in range(3):
    correct = 0
    for x, answer in zip(train_inputs, train_answers):
        hidden = sigmoid(hidden_weights @ x + hidden_biases)
        guess = sigmoid(output_weights @ hidden + output_biases)
        
        target = np.zeros(10)
        target[answer] = 1
        
        error = target - guess
        
        output_blame = error * (guess * (1-guess))
        hidden_blame = (output_weights.T @ output_blame) * (hidden * (1 - hidden))
        
        hidden_weights += learning_rate * np.outer(hidden_blame, x)
        hidden_biases += learning_rate * hidden_blame    
        output_weights += learning_rate * np.outer(output_blame, hidden)
        output_biases += learning_rate * output_blame
        
        if guess.argmax() == answer:
            correct += 1
            
    print("Epoch", epoch, "correct:", correct / 60000)
    
correct = 0

for x, answer in zip(test_inputs, test_answers):
    hidden = sigmoid(hidden_weights @ x + hidden_biases)
    guess = sigmoid(output_weights @ hidden + output_biases)
    if guess.argmax() == answer:
        correct += 1

print("Test score:", correct / 10000)