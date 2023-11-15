import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import threading
import math
from torch.utils.data import DataLoader, TensorDataset
from queue import Queue
from pywin.Demos import toolbar

stopTrain = True

# 创建数据集
x = np.linspace(0, 2, 256)
y = np.sin(math.pi*x)
title = '正弦曲线'

# 创建一个 Tkinter 窗口
root = tk.Tk()
root.configure(background='white')
root.title('深度神经网络模型拟合函数曲线')

# 创建一个 matplotlib 窗口
fig = Figure(figsize=(5, 4), dpi=100)
ax = fig.add_subplot(111)

xticks = np.arange(0, 2.1, 0.25)
yticks = np.arange(-1, 1.1, 0.25)

batch_size = 128

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
t = None

# 创建数据集和数据加载器
dataset = TensorDataset(torch.from_numpy(x).float().to(device), torch.from_numpy(y).float().to(device))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 画对比曲线
def draw_plt(ignore_predict=False):
    global ax, x, y, net, device, loss, epoch, canvas, xticks, yticks, is_show_src
    ax.cla() #清空画布上的所有内容
    try:
        if(is_show_src.get()):
            ax.plot(x, y, 'g-')
        if False == ignore_predict and stopTrain == False:
            ax.plot(x, net(torch.from_numpy(x).float().unsqueeze(1).to(device)).cpu().data.numpy(), 'b-')
        # 设置 x 轴和 y 轴的刻度位置
        ax.set_xticks(xticks)  # 设置 x 轴刻度位置
        ax.set_yticks(yticks)  # 设置 y 轴刻度位置
        ax.axis([-0.2, 2.2, -1.2, 1.2])
        plt.show()
        if False == ignore_predict  and stopTrain == False:
            ax.set_title(f'loss={loss.item():.1e} epoch={epoch} neural_nums={sum(p.numel() for p in net.parameters())}', loc='left')
    except Exception as e:
        print(e)
    canvas.draw()

# 将 matplotlib 图形嵌入到 Tkinter 窗口中
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.draw()
fram_plt = canvas.get_tk_widget()

# 创建一个 Frame 小部件并将其添加到 Tkinter 窗口顶部
frame = tk.Frame(root, width=root.winfo_width(), height=60)
frame.config(width=root.winfo_width(), height=60)
frame.pack(side=tk.TOP, fill=tk.X, padx=3, pady=3, anchor='nw')

toolbar = tk.Frame(frame, bg='yellow', width=800, height=60)
toolbar.pack(side=tk.LEFT, fill=tk.X, expand=2, padx=3, pady=3)

# 创建第一行小部件 Literal["raised", "sunken", "flat", "ridge", "solid", "groove"]
toolbar1 = tk.Frame(toolbar, height=30, relief='flat', borderwidth=1)
toolbar1.pack(side=tk.TOP, fill=tk.X, expand=1)

# 创建第二行小部件
toolbar2 = tk.Frame(toolbar, height=30, relief='flat', borderwidth=1)
toolbar2.pack(side=tk.TOP, fill=tk.X, expand=1)

fram_plt.pack(side=tk.TOP, fill=tk.BOTH, expand=1)


# 创建一个 OptionMenu 下拉框并将其添加到 Frame 小部件中
options = ['', '正弦曲线', '抛物线', '指数函数', '对数函数']
selected = tk.StringVar(value=options[1])
dropdown = ttk.OptionMenu(toolbar1, selected, *options)
dropdown.config(width=8)
dropdown.pack(side=tk.LEFT, padx=5)

# 定义一个回调函数来处理下拉框选项的更改
def on_select(a,b,c):
    global stopTrain,t,queue
    print(selected.get())
    # print('on_select', dir(a), dir(b), c)
    global title, y, dataset, dataloader
    label = selected.get()
    if label == '正弦曲线':
        y = np.sin(math.pi*x)
    elif label == '抛物线':
        y = 2*(x-1)*(x-1) - 1
    elif label == '指数函数':
        y = 2*np.exp(x)/np.exp(2) - 1
    elif label == '对数函数':
        y = 2*np.log(x+0.000001)/(0-math.log(0.000001)) + 1
    title = label
    start_train()


# 将回调函数与下拉框对象连接
selected.trace('w', on_select)

# 将窗口居中显示在屏幕上
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
window_width = 600
window_height = 450
x_pos = (screen_width - window_width) // 2
y_pos = (screen_height - window_height) // 2
root.geometry('{}x{}+{}+{}'.format(window_width, window_height, x_pos, y_pos))

# 定义模型
class Net(nn.Module):
    def __init__(self, activate = 'RELU', neural_num=2, levels = 2):
        super(Net, self).__init__()
        print(f'parameters:{sum(p.numel() for p in self.parameters())}')
        self.fc1 = nn.Linear(1, neural_num)
        self.fc2 = nn.ModuleDict()
        self.levels = levels
        print(f'parameters:{sum(p.numel() for p in self.parameters())}')
        for num in range(self.levels - 1):
            self.fc2[f'fc2{num}'] = nn.Linear(neural_num, neural_num)
        print(f'parameters:{sum(p.numel() for p in self.parameters())}')
        self.fc3 = nn.Linear(neural_num, 1)
        if activate == 'RELU':
            self.activate = torch.relu
        elif activate == 'SIGMOID':
            self.activate = torch.sigmoid
        elif activate == 'TANH':
            self.activate = torch.tanh
        else :
            self.activate = torch.relu
        print(f'parameters:{sum(p.numel() for p in self.parameters())}')
        # 查看对象的字典属性
        print(vars(self))
            
    def forward(self, i):
        # print('forward')
        i = self.activate(self.fc1(i))
        for num in range(self.levels - 1):
            # i = self.activate(self.fc2(i))
            i = self.activate(self.fc2[f'fc2{num}'](i))
        i = self.fc3(i)
        return i

activate_type = 'RELU'
net = Net(activate_type).to(device)

# 定义损失函数和优化器
criterion = nn.MSELoss()
# Adam算法
optimizer = optim.Adam(net.parameters())

# 创建一个 OptionMenu 下拉框并将其添加到 Frame 小部件中
options_a = ['', 'RELU', 'SIGMOID', 'TANH']
selected_a = tk.StringVar(value=options_a[1])
dropdown_a = ttk.OptionMenu(toolbar1, selected_a, *options_a)
dropdown_a.config(width=8)
dropdown_a.pack(side=tk.LEFT, padx=5)

# 定义一个回调函数来处理下拉框选项的更改
def on_selectActivate(_,__,___):
    global activate_type
    activate_type = selected_a.get()
    start_train()
# 将回调函数与下拉框对象连接
selected_a.trace('w', on_selectActivate)

# 创建一个Entry数字框单层神经元数，并将它们添加到 Frame 小部件中
l_neural_num = tk.Label(toolbar1, text='单层神经元:')
l_neural_num.pack(side=tk.LEFT, padx=5, pady=5)
tb_neural_num = tk.Entry(toolbar1, width=4)
tb_neural_num.insert(0, '80')
tb_neural_num.pack(side=tk.LEFT, padx=5, pady=5)

# 创建一个Entry数字框隐含层数，并将它们添加到 Frame 小部件中
l_levels = tk.Label(toolbar1, text='隐含层数:')
l_levels.pack(side=tk.LEFT, padx=5, pady=5)
tb_levels = tk.Entry(toolbar1, width=4)
tb_levels.insert(0, '2')
tb_levels.pack(side=tk.LEFT, padx=5, pady=5)

button = tk.Button(toolbar1, text='训练', command=lambda: start_train(), width=80)
button.pack(side=tk.LEFT, padx=50, pady=0)

# 创建一个状态变量:是否显示原始图
is_show_src = tk.BooleanVar(value=True)
# 创建一个 Checkbutton 复选框，并将其添加到 Frame 小部件中
cb_train = tk.Checkbutton(toolbar2, text='原始图', variable=is_show_src,command=lambda: draw_plt())
cb_train.pack(side=tk.LEFT, padx=5, pady=5)

def start_train():
    print("train")
    global stopTrain,t,queue,net,device,dataset,dataloader, optimizer, criterion, batch_size
    draw_plt()
    # 创建数据集和数据加载器
    dataset = TensorDataset(torch.from_numpy(x).float().to(device), torch.from_numpy(y).float().to(device))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    try:
        neural_num = int(tb_neural_num.get())
        if neural_num < 2 or neural_num > 1000:
            raise ValueError('neural_num')
    except ValueError:
        neural_num = 2
        tb_neural_num.delete(0, tk.END)
        tb_neural_num.insert(0, '2')
    try:
        levels = int(tb_levels.get())
        if levels < 1 or levels > 100:
            raise ValueError('levels')
    except ValueError:
        levels = 2
        tb_levels.delete(0, tk.END)
        tb_levels.insert(0, '2')
    net = Net(activate_type, neural_num, levels).to(device)
    optimizer = optim.Adam(net.parameters())

    if t != None:
        stopTrain = True
        t.join()
    stopTrain = False
    t = threading.Thread(target=train, args=(queue,))
    t.start()


def train(queue):
    global stopTrain, dataloader, net, criterion, optimizer, device, loss, epoch
    queue.put('update')
    first_time = True
    for epoch in range(80000):
        for inputs, labels in dataloader:
            if stopTrain:
                return
            inputs = inputs.unsqueeze(1)
            labels = labels.unsqueeze(1)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels).to(device)
            loss.backward()
            optimizer.step()
            loss_val = loss.item()
            if first_time:
                queue.put('update')
                first_time = False
            if(loss_val < 0.0000005*batch_size/8):
                queue.put('update')
                return
        if epoch % 20 == 0:
            queue.put('update')
            

# 定义消息处理函数
def handle_queue():
    while not queue.empty():
        msg = queue.get()
        if msg == 'update':
            draw_plt()

# 创建一个队列对象
queue = Queue()

draw_plt(True)

# 在主线程中定期处理队列中的消息
def process_queue():
    handle_queue()
    root.after(10, process_queue)

# 在主线程中定期处理队列中的消息
root.after(10, process_queue)

# 显示 Tkinter 窗口
root.mainloop()
stopTrain = True
