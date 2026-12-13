import torch
from torch import nn

class LSTM(nn.Module):
    def __init__(self, channels, output, length=125):
        super().__init__()
        self.rnn=nn.LSTM(channels,32,num_layers=2,batch_first=True,dropout=.1)
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,output))
    def forward(self,x):
        z,_=self.rnn(x)
        return self.head(z[:,-1])

class MixerBlock(nn.Module):
    def __init__(self,length,channels):
        super().__init__()
        self.tnorm=nn.LayerNorm((length,channels))
        self.time=nn.Sequential(nn.Linear(length,length),nn.ReLU(),nn.Dropout(.1))
        self.fnorm=nn.LayerNorm((length,channels))
        self.feature=nn.Sequential(nn.Linear(channels,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,channels),nn.Dropout(.1))
    def forward(self,x):
        x=x+self.time(self.tnorm(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.fnorm(x))

class TSMixer(nn.Module):
    def __init__(self,channels,output,length=125):
        super().__init__()
        self.blocks=nn.Sequential(MixerBlock(length,channels),MixerBlock(length,channels))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(length*channels,output))
    def forward(self,x): return self.head(self.blocks(x))

def make(name,channels,output,length=125):
    return {'lstm':LSTM,'tsmixer':TSMixer}[name](channels,output,length)

class RelationMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(104,64),nn.GELU(),nn.Linear(64,26))
    def forward(self,x): return self.net(x)
