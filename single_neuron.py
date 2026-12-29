data = [
    [0 ,0 ,0],
    [0,1, 0],
    [1, 0, 0],
    [1, 1, 1],
    ]

weight_a = 0.0
weight_b = 0.0
bias = 0.0
learning_rate = 0.1

def predict(a, b):
    total = a * weight_a + b * weight_b + bias
    if total >= 0:
        return 1
    else:
        return 0
    
for epoch in range(20):
    for row in data:
        a = row[0]
        b = row[1]
        correct = row[2]
        
        guess = predict(a, b)
        error = correct - guess
        
        weight_a = weight_a + learning_rate * error * a
        weight_b = weight_b + learning_rate * error * b
        bias = bias + learning_rate * error
    
print(predict(0, 0), predict(0, 1), predict(1, 0), predict(1, 1))