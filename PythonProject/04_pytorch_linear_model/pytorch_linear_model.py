import torch
x_data=torch.tensor([[1.0],[2.0],[3.0]])
y_data=torch.tensor([[2.0],[4.0],[6.0]])
#定义自己模型的名字
class LinearModel(torch.nn.Module):
    def __init__(self):
        #让自己的模型继承torch.nn.Liner
        super(LinearModel,self).__init__()
        #神经网络的每一层
        self.linear = torch.nn.Linear(1,1)
    def forward(self, x):
        #最终结果
        y_pred = self.linear(x)
        return y_pred
model = LinearModel()
# 修复警告：替换size_average
#定义均值方差损失函数
criterion = torch.nn.MSELoss(reduction='mean')
#定义随机梯度优化器
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)
for epoch in range(1000):
    y_pred = model(x_data)          # 1. 前向传播：计算预测值
    loss = criterion(y_pred, y_data) # 2. 计算损失：比对预测值与实际值
    print(epoch, loss.item())
    optimizer.zero_grad()           # 3. 梯度清零
    loss.backward()                  # 4. 反向传播：计算梯度
    optimizer.step()                 # 5. 更新参数
#输出结果与测试预测
print('w=',model.linear.weight.item())
print('b=',model.linear.bias.item())
x_test=torch.tensor([[4.0]])
y_test=model(x_test)
print('y_pred=',y_test.data)