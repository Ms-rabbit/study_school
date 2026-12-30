import torch
#Dataset是一个抽象类，不能实例化，只能被其他的子类去继承
from torch.utils.data import Dataset
#DataLoader可以实例化，这里是用来帮助加载数据的
from torch.utils.data import DataLoader
import numpy as np
#继承至Dataset这个父类的基本功能用来实现几个相应方法
# class DiabetesDataset(Dataset):
#     #初始化加载
#     #方法1.加载所有数据
#     # 法2.输入数据：定义一个列表，对应数据集的每一条数据的文件名；
#     # 标签（输出）：都读到内存里（比较简单的分类问题）；当标签不简单：同输入数据一样
#     def __init__(self):
#         pass
#     #将DiabetesDataset这个类实例化之后，这个对象能支持下标的方法
#     def __getitem__(self, index):
#         pass
#     #用len（）将来写数据对象/数据集的时候能直接把数据集的数据条数返回
#     def __len__(self):
#         pass
# #实例化
# dataset = DiabetesDataset()
# #一般要定义四个参数：传递数据集；bitchsize；是否要打乱；读数据时是否要进行并行，要的话怎么要几条并行）
# train_loader = DataLoader(dataset=dataset,batch_size=32,shuffle=True,num_workers=2)
#
class DiabetesDataset(Dataset):
    def __init__(self,filepath):
        xy = np.loadtxt(filepath, delimiter=',', dtype=np.float32, skiprows=1)
        #xy.shape[0] = 行数 = 样本总数
        self.len = xy.shape[0]
        self.x_data = torch.from_numpy(xy[:, :-1])
        self.y_data = torch.from_numpy(xy[:, [-1]])
    #如果是大图、超大数据集，不能这么写：__init__只存文件路径列表，__getitem__里面才去读单张图片，否则内存爆炸
    def __getitem__(self, index):
        return self.x_data[index],self.y_data[index]
    def __len__(self):
        return self.len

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
if __name__ == '__main__':
    dataset = DiabetesDataset('./diabetes.csv')
    train_loader = DataLoader(dataset=dataset, batch_size=2, shuffle=True, num_workers=2)
    model = Model()
    criterion = torch.nn.BCELoss(reduction='mean')
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for epoch in range(100):
        for i, data in enumerate(train_loader, 0):
            # 1.Prepare data
            inputs, labels = data
            # 2.Forward
            y_pred = model(inputs)
            loss = criterion(y_pred, labels)
            print(epoch, i, loss.item())
            # Backward
            optimizer.zero_grad()
            loss.backward()
            # 4.Updata
            optimizer.step()
  