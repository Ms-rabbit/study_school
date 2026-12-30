'''
import numpy as np
y=np.array([1,0,0])
z=np.array([0.2,0.1,-0.1])
y_pred=np.exp(z)/np.exp(z).sum()
loss=(-y*np.log(y_pred)).sum()
print(loss)
'''
'''
import torch
y=torch.LongTensor([0])
z=torch.Tensor([0.2,0.1,-0.1])
criterion=torch.nn.CrossEntropyLoss()
loss=criterion(z,y)
print(loss)
'''
'''
import torch
criterion=torch.nn.CrossEntropyLoss()
##LongTensor代表的是预测的列表的第几位为结果，比如pred1，就是0.9（2），1.1（0），2.1（1）
##计算出来的交叉熵小
Y=torch.LongTensor([2,0,1])
Y_pred1=torch.Tensor([[0.1,0.2,0.9],
                      [1.1,0.1,0.2],
                      [0.2,2.1,0.1]])
Y_pred2=torch.Tensor([[0.8,0.2,0.3],
                      [0.2,0.3,0.5],
                      [0.2,0.2,0.5]])
l1=criterion(Y_pred1,Y)
l2=criterion(Y_pred2,Y)
print("Batch Loss1=",l1.data,"\nBatch Loss2=",l2.data)
'''
import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
# 替换国内/稳定可用的 MNIST 镜像源，解决默认源 SSL 断开和 502 报错
datasets.MNIST.mirrors = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
] + datasets.MNIST.mirrors

batch_size=64
##transforms.Compose是将一个图的每一行串起来的函数
##transforms.ToTensor()①将每一个像素点除以255，变成 0.0 ~ 1.0 的小数②转成张量，形状从 (28, 28) 变成 (1, 28, 28)
##transforms.Normalize逐像素标准化，处理完后，整张图的数值有正有负、以 0 为中心对称分布
##张量的存在是为了提取出里面的特征，比如在这里是1，在彩色图里面就是3
transform=transforms.Compose([
    transforms.ToTensor(),
    #均值，标准差（注意单元素元组需要加逗号）
    transforms.Normalize((0.1307,),(0.3081,))
])
train_dataset=datasets.MNIST(root='./data',train=True,transform=transform,download=True)
train_loader=DataLoader(train_dataset,shuffle=True,batch_size=batch_size)
test_dataset=datasets.MNIST(root='./data',train=False,download=True,transform=transform)
test_loader=DataLoader(test_dataset,shuffle=False,batch_size=batch_size)
'''
x=x.view(-1,784)
self.l1=torch.nn.Linear(784,512)
x=F.reli(self.l1(x))
self.l2=torch.nn.Linear(512,256)
x=F.reli(self.l2(x))
self.l3=torch.nn.Linear(256,128)
x=F.reli(self.l3(x))
self.l4=torch.nn.Linear(128,64)
x=F.reli(self.l4(x))
self.l5=torch.nn.Linear(64,10)
'''
##定义模型
class Net(torch.nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.l1=torch.nn.Linear(784,512)
        self.l2=torch.nn.Linear(512,256)
        self.l3=torch.nn.Linear(256,128)
        self.l4=torch.nn.Linear(128,64)
        self.l5=torch.nn.Linear(64,10)
    def forward(self,x):
        # x 的形状是 (64, 1, 28, 28)，x代表一组里面的图片，在这里由于batch_size=64,所以是64
        # x = x.view(-1, 784)，拍扁：1 × 28 × 28 = 784
        #-1 是一个特殊的“自动算账占位符”，意思是：“这一维该是多少我懒得算，请 PyTorch 用总数字个数除以 784，自动帮我算出来填上
        #所以这里实际就变成了x.view(64, 784)
        #不直接写x.view(64, 784)原因：怕最后的一组排不满64，造成程序崩溃
        x=x.view(-1,784)
        x=F.relu(self.l1(x))
        x=F.relu(self.l2(x))
        x=F.relu(self.l3(x))
        x=F.relu(self.l4(x))
        return self.l5(x)
##初始化模型，损失函数，优化器
model=Net()
criterion=torch.nn.CrossEntropyLoss()
optimizer=optim.SGD(model.parameters(),lr=0.01,momentum=0.5)
##定义测试函数
def train(epoch):
    running_loss=0.0
    # train_loader 里只有一批批的 data；enumerate 负责从 0 开始给每批数据自动配上下标 batch_idx
    ##enumenate(对象，从什么开始）
    for batch_idx, data in enumerate(train_loader, 0):
        # 完全等价于下面两句：
        # inputs = data[0]   # 拿到题目（图片）
        # labels = data[1]   # 拿到答案（标签）
        inputs, labels = data
        optimizer.zero_grad()
        outputs=model(inputs)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss+=loss.item()
        if batch_idx%300==299:
            print('[%d, %5d] loss: %.3f' %(epoch+1,batch_idx+1,running_loss/300))
            running_loss=0.0
def test(epoch):
    correct=0
    total=0
    #with torch.no_grad():作用：关闭梯度计算开关，防止在测试的时候更改模型参数
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            outputs=model(images)
            #outputs.data：取出 outputs 纯粹的数据张量（其实因为在 with torch.no_grad(): 里面，
            #直接写 torch.max(outputs, dim=1) 效果完全一样，写 .data 是早期 PyTorch 教程留下来的老写法）
            #dim代表维度，张量的维度，比如之前的张量（1，1，28，28），在这里dim=1，就代表是通道
            #_, predicted，是因为第一个参数是分数是不关注的东西，但是在乎第二个参数（答案/标签）是什么，所以划_是为了直接舍弃参数
            _,predicted=torch.max(outputs.data,dim=1)
            #表示的是一共测试了多少个数据，.size(0) 就是问“沿着 0 号方向数一共有几个元素”
            total+=labels.size(0)
            #拿模型选的答案跟标准答案比对
            #predicted==labels挨个对答案
            #.sum()把 True 当 1 分、False 当 0 分加起来 → 得到张量 tensor
            #.item()：把外面的 tensor() 包装盒拆掉，拿出纯数字
            # correct+计算出总的正确量
            correct+=(predicted==labels).sum().item()
    #输出正确率
    print('Accuracy  on test set: %d %%' % (100 * correct / total))
if __name__=='__main__':
    for epoch in range(5):
        train(epoch)
        test(epoch)
yix