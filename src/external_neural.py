"""Independent architectures and losses for the external wind forecasting benchmarks.

Gong et al. (2023), doi:10.1063/5.0166061: recursive SCINet/RevIN and
teacher-bounded regression. Tian and Gai (2025), doi:10.1016/j.aei.2025.103582:
gated MLP/CNN/BiLSTM/BiGRU teacher and a small power-history MLP student.
No network or loss from our privileged-distillation implementation is imported.
"""
import torch
from torch import nn
from torch.nn import functional as F


def conv_transform(d, kernel, out=None):
    # Padding includes the second convolution's kernel of three.
    return nn.Sequential(nn.ReplicationPad1d((kernel//2+1, kernel//2+1)),
        nn.Conv1d(d, d, kernel), nn.LeakyReLU(.01), nn.Dropout(.5),
        nn.Conv1d(d, d if out is None else out, 3), nn.Tanh())


class SCITree(nn.Module):
    def __init__(self, d, levels):
        super().__init__()
        self.phi = conv_transform(d,5)
        self.psi = conv_transform(d,5)
        self.update = conv_transform(d,5)
        self.predict = conv_transform(d,5)
        self.children_even = SCITree(d,levels-1) if levels > 1 else None
        self.children_odd = SCITree(d,levels-1) if levels > 1 else None

    def forward(self, x):
        even, odd = x[...,::2], x[...,1::2]
        d = odd*torch.exp(self.phi(even))
        c = even*torch.exp(self.psi(odd))
        even, odd = c+self.update(d), d-self.predict(c)
        if self.children_even is not None:
            even, odd = self.children_even(even), self.children_odd(odd)
        return torch.stack((even,odd),dim=-1).flatten(-2)


class SCINetRevIN(nn.Module):
    def __init__(self, features, levels, lookback=96, horizon=288):
        super().__init__()
        assert lookback % (2**levels) == 0
        self.affine_scale = nn.Parameter(torch.ones(1,features,1))
        self.affine_bias = nn.Parameter(torch.zeros(1,features,1))
        self.tree = SCITree(features,levels)
        self.projection = nn.Linear(lookback,horizon,bias=False)

    def forward(self, x):
        x = x.transpose(1,2)
        mu = x.mean(-1,keepdim=True).detach()
        std = torch.sqrt(x.var(-1,unbiased=False,keepdim=True)+1e-5).detach()
        z = (x-mu)/std*self.affine_scale+self.affine_bias
        z = self.projection(z+self.tree(z))
        # Power is the last input channel; predict all channels internally as SCINet does.
        z = (z-self.affine_bias)/(self.affine_scale+1e-6)*std+mu
        return z[:,-1]


class TianTeacher(nn.Module):
    def __init__(self, features, lookback=96, horizon=288):
        super().__init__()
        self.mlp = nn.Sequential(nn.Flatten(),nn.Linear(lookback*features,128),
            nn.ReLU(),nn.Linear(128,128))
        self.cnn = nn.Sequential(nn.Conv1d(features,64,3,padding=1),nn.ReLU(),
            nn.Conv1d(64,128,3,padding=1),nn.MaxPool1d(2),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.lstm = nn.LSTM(features,128,batch_first=True,bidirectional=True)
        self.gru = nn.GRU(features,128,batch_first=True,bidirectional=True)
        self.lstm_projection = nn.Linear(256,128)
        self.gru_projection = nn.Linear(256,128)
        self.gate = nn.Sequential(nn.Flatten(),nn.Linear(lookback*features,1024),
            nn.ReLU(),nn.Linear(1024,4),nn.Softmax(dim=-1))
        self.output = nn.Linear(4*128,horizon)

    def forward(self, x):
        _,(h,_) = self.lstm(x)
        _,g = self.gru(x)
        h = self.lstm_projection(torch.cat((h[-2],h[-1]),-1))
        g = self.gru_projection(torch.cat((g[-2],g[-1]),-1))
        representations = torch.stack((self.mlp(x),self.cnn(x.transpose(1,2)),h,g),1)
        return self.output((representations*self.gate(x).unsqueeze(-1)).flatten(1))


class TianStudent(nn.Module):
    def __init__(self, lookback=96,horizon=288):
        super().__init__()
        self.model = nn.Sequential(nn.Flatten(),nn.Linear(lookback,16),nn.ReLU(),nn.Linear(16,horizon))

    def forward(self,x):
        return self.model(x)


class SharedMLP(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(features,128),nn.ReLU(),nn.Linear(128,128),
            nn.ReLU(),nn.Linear(128,1))

    def forward(self,x):
        return self.model(x).squeeze(-1)


class SharedGRU(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.gru = nn.GRU(features,64,num_layers=2,batch_first=True)
        self.output = nn.Linear(64,1)

    def forward(self,x):
        return self.output(self.gru(x)[0]).squeeze(-1)


def masked_mean(value,mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


def bounded_loss(student, teacher, target, mask, margin=0., weight=1.):
    squared = (student-target).square()
    selected = (squared+margin > (teacher-target).square()).detach()
    return masked_mean(F.smooth_l1_loss(student,target,reduction='none'),mask) + weight*masked_mean(squared*selected,mask)


def time_frequency_loss(student,teacher,target,mask):
    time = masked_mean(abs(student-teacher),mask)
    hard = masked_mean(abs(student-target),mask)
    complete = mask.bool().all(-1)
    if complete.any():
        # Direct multistep adaptation: FFT follows the chronological forecast axis.
        frequency = abs(torch.fft.rfft(student[complete],dim=-1)-torch.fft.rfft(teacher[complete],dim=-1)).mean()
    else:
        frequency = student.sum()*0
    return .7*time+.2*frequency+.1*hard
