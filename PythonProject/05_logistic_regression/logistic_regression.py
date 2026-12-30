import torch
import torch.nn.functional as F
x_data=torch.tensor([[1.0],[2.0],[3.0]])
y_data=torch.tensor([[0.0],[0.0],[1.0]])
class LogisticRegressionModel(torch.nn.Module):
    def __init__(self):
        super(LogisticRegressionModel, self).__init__()
        #sigmoid函数里面没有可供训练的参数，不需要用构造函数去初始化它，所以还是一层，直接调用
        self.linear = torch.nn.Linear(1, 1)
    def forward(self, x):
        y_pred=F.sigmoid(self.linear(x))
        return y_pred
model = LogisticRegressionModel()
criterion = torch.nn.BCELoss(reduction='sum')
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)
for epoch in range(1000):
    y_pred=model(x_data)
    loss=criterion(y_pred,y_data)
    print(epoch,loss.item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
# 打印权重 (weight) 和偏置 (bias)
print("最终学到的 w (weight):", model.linear.weight.item())
print("最终学到的 b (bias):", model.linear.bias.item())
# 1. 看看模型对原训练数据(1.0, 2.0, 3.0)的预测概率
y_pred_final = model(x_data)
print("对训练数据的预测概率:\n", y_pred_final.data)
# 预期结果：第一、第二个值应该接近0，第三个值应该接近1

# 2. 预测未知的新数据 (例如 x=4.0)
x_test = torch.tensor([[4.0]])
y_test_pred = model(x_test)
print("当 x=4.0 时，模型预测输出为1的概率是:", y_test_pred.item())