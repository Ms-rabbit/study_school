import numpy as np
import matplotlib.pyplot as plt
x_data =[1.0,2.0,3.0]
y_data =[2.0,4.0,6.0]
def forward(x):
    return x*w
def loss(x,y):
    y_pred = forward(x)
    return (y_pred - y)**2
def cost(x,y):
    return (forward(x)-y)**2
def gradient(x,y):
    return 2*x*(forward(x)-y)
w=1.0
print('Predicted (before training',4,forward(4))
for epoch in range(100):
    cost_val = 0.0
    gradient_val = 0.0
    for x_val,y_val in zip(x_data,y_data):
        gradient_val = gradient(x_val,y_val)
        w=w-0.01*gradient_val
        print('\tgradient_val:',x_val,y_val,gradient_val)
        l=loss(x_val,y_val)
    print('progress',epoch,'w=',w,'loss=',l)
print('Predicted (after training', 4, forward(4))
