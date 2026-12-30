import torch
import numpy as np
#文件可以是一个csv的包，也可以是一个csv组成的一个gz压缩包；
#delimiter设置分隔符
#dtype指定数据类型，一般用float，因为一般显卡只能处理32位浮点数
xy=np.loadtxt('./diabetes.csv',delimiter=',',dtype=np.float32,skiprows=1)
#从第一列开始，最后一列不要（, 前的 :：表示选取所有行（即全部 N 个样本）。）
#torch.from_numpy(...)（数据格式转换）
x_data=torch.from_numpy(xy[:,:-1])
#使用列表 [-1] 进行索引强制触发数据拷贝（Copy），生成一块全新的独立内存。
y_data=torch.from_numpy(xy[:,[-1]])
class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        #sigmoid函数里面没有可供训练的参数，不需要用构造函数去初始化它
        self.linear1= torch.nn.Linear(8, 6)
        self.linear2= torch.nn.Linear(6, 4)
        self.linear3= torch.nn.Linear(4, 1)
        self.sigmoid= torch.nn.Sigmoid()
    def forward(self, x):
        # o1
        x=self.sigmoid(self.linear1(x))
        # o2
        x=self.sigmoid(self.linear2(x))
        # Y_hat
        x=self.sigmoid(self.linear3(x))
        return x
model = Model()
criterion = torch.nn.BCELoss(reduction='mean')
optimizer = torch.optim.SGD(model.parameters(),lr=0.1)
for epoch in range(100):
    #这里依旧是所有的数据直接丢进去，没有做minibatch（小批量处理数据集）
    y_pred=model(x_data)
    loss=criterion(y_pred,y_data)
    print(epoch,loss.item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()