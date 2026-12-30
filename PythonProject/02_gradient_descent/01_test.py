import numpy as np
import matplotlib.pyplot as plt
x_data =[1.0,2.0,3.0]
y_data =[2.0,4.0,6.0]
def forward(x):
    return x*w
def loss(x,y):
    y_pred = forward(x)
    return (y_pred - y)**2/len(x_data)
def cost(x,y):
    return (forward(x)-y)**2/len(x_data)
def gradient(x,y):
    return 2*x*(forward(x)-y)/len(x_data)
w=1.0
print('Predicted (before training',4,forward(4))
for epoch in range(100):
    cost_val = 0.0
    gradient_val = 0.0
    for x_val,y_val in zip(x_data,y_data):
        cost_val+=cost(x_val,y_val)
        gradient_val += gradient(x_val,y_val)
    w=w-0.01*gradient_val
    print('Epoch：',epoch,'w=',w,'gradient_val',gradient_val,'cost=',cost_val)
print('Predicted (after training', 4, forward(4))
