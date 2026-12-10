import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights
class ReID(nn.Module):
    def __init__(self, kind, classes, pretrained=True):
        super().__init__(); self.kind=kind
        self.encoder=resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.encoder.fc=nn.Identity()
        self.identity=nn.Sequential(nn.Linear(2048,512),nn.BatchNorm1d(512))
        self.classifier=nn.Linear(512,classes)
        if kind in 'BCD': self.predictor=nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Linear(512,512))
        if kind=='D':
            self.appearance=nn.Linear(2048,128); self.app_classifier=nn.Linear(128,2)
    def embed(self,x): return self.identity(self.encoder(x))
    def forward(self,x):
        h=self.encoder(x); z=self.identity(h); out={'z':z,'logits':self.classifier(z)}
        if self.kind in 'BCD': out['pred']=self.predictor(z)
        if self.kind=='D':
            out['app']=self.appearance(h); out['app_logits']=self.app_classifier(out['app'])
        return out
