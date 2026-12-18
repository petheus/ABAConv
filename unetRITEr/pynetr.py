import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class Convde(nn.Module):
    def __init__(self, filtersin, filters, kernel_size=[3, 3], stride=1, padding='same', dilation=(1, 1), groups=1, bias=True, fea_out=False):
        super(Convde, self).__init__()
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.bias = bias
        if self.bias:
            self.bias0 = nn.Parameter(torch.randn(1,filters,1,1))
        
        ker0 = np.zeros([filters, filtersin], dtype=np.float32)

        w1 = torch.empty(filters, filtersin//groups, 3, 3)
        nn.init.kaiming_uniform_(w1, a=math.sqrt(5))
        self.weight1 = nn.Parameter(w1)
        #self.bias1 = nn.Parameter(torch.randn(1,filters,1,1))
        ker1 = np.ones([filters, filtersin//groups, 3, 3], dtype=np.float32)
        
        ker1[:, :,1,1] = ker0
        ker1[:, :,1,2] = ker0
        ker1[:, :,2,1] = ker0
        ker1[:, :,0,1] = ker0
        ker1[:, :,1,0] = ker0
        self.ker1 = torch.tensor(ker1, dtype=torch.float32, device=torch.device('cuda:0'))
        
        self.dilation = dilation
        self.fea_out = fea_out

    def forward(self, inputs):
        w1 = torch.where(self.ker1>0.5, self.weight1, 0)
        mean = torch.sum(w1, dim=(2,3), keepdim=True)/4
        x1 = self.weight1-mean
        x0 = F.conv2d(inputs, torch.where(self.ker1>0.5, x1*2., x1), stride = self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
        if self.fea_out:
            x00 = F.conv2d(inputs, torch.where(self.ker1>0.5, 0, x1), stride = self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
            x000 = F.conv2d(inputs, torch.where(self.ker1>0.5, x1*2.25, 0), stride = self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
            if self.bias:
                return x0 + self.bias0, [inputs, x00, x000]
            else:
                return x0, [inputs, x00, x000]
        if self.bias:
            return x0 + self.bias0
        else:
            return x0

        

class Conv_block42(nn.Module):
    def __init__(self, filtersin, filters, imsize=None, block_nums=2, kernel_size=[3, 3], fea_out=False):
        super(Conv_block42, self).__init__()
        self.filt = filters
        self.fea_out=fea_out
        self.conv0 = Convde(filtersin, filters, kernel_size=[3, 3], padding='same', dilation=(1, 1))
        self.conv0_ = Convde(filters, filters, kernel_size=[3, 3], padding='same', dilation=(1, 1), fea_out=fea_out)
        self.batch0 = torch.nn.InstanceNorm2d(filters, track_running_stats=False, affine=False)
        self.batch0_ = torch.nn.InstanceNorm2d(filters, track_running_stats=False, affine=False)

    def forward(self, inputs):
        x0 = inputs
        #x0 = F.pad(x0, (0, 1, 0, 1))
        x0 = self.conv0(x0)
        x0 = self.batch0(x0)
        x0 = torch.nn.functional.relu(x0)
        #x0 = F.interpolate(x0, size=[inputs.shape[-2], inputs.shape[-1]], mode='bilinear')
        #x0 = F.pad(x0, (1, 0, 1, 0))
        if self.fea_out:
            x0, xout = self.conv0_(x0)
        else:
            x0 = self.conv0_(x0)
        x0 = self.batch0_(x0)
        x0 = torch.nn.functional.relu(x0)
        #x0 = F.interpolate(x0, size=[inputs.shape[-2], inputs.shape[-1]], mode='bilinear')

        #x0 = F.pad(x0, (0, 2, 0, 2))
        if self.fea_out:
            return x0, xout
        return x0

class Unet_Encode(nn.Module):
    def __init__(self, filters):
        super(Unet_Encode, self).__init__()
        self.conv0 = Conv_block42(3, filters, imsize=512, block_nums=2)
        self.pool0 = nn.MaxPool2d(kernel_size=[2, 2], stride=2, padding=(0,0))
        self.conv1 = Conv_block42(filters, filters * 2, imsize=256, block_nums=2)
        self.pool1 = nn.MaxPool2d(kernel_size=[2, 2], stride=2, padding=(0,0))
        self.conv2 = Conv_block42(filters * 2, filters * 4, imsize=128, block_nums=2)
        self.pool2 = nn.MaxPool2d(kernel_size=[2, 2], stride=2, padding=(0,0))
        self.conv3 = Conv_block42(filters * 4, filters * 8, imsize=64, block_nums=2)

    def forward(self, inputs):
        x0 = inputs
        x0 = self.conv0(x0)
        
        x1 = 1 * x0
        x0 = self.pool0(x0)
        x0 = self.conv1(x0)
        x2 = 1 * x0
        x0 = self.pool1(x0)
        x0 = self.conv2(x0)
        x3 = 1 * x0
        x0 = self.pool2(x0)
        x0 = self.conv3(x0)
        x4 = 1*x0 
        return x1, x2, x3, x4


class Unet_Decode(nn.Module):
    def __init__(self, filters):
        super(Unet_Decode, self).__init__()
        self.convu1 = Conv_block42(filters * 4+filters * 8, filters * 4,imsize=128, block_nums=2)
        
        self.convu2 = Conv_block42(filters * 2+filters * 4, filters * 2,imsize=256, block_nums=2)
        '''self.convu2 = Conv_block42(filters * 4, filters * 2,imsize=256, block_nums=2)
        self.conv2 = nn.Conv2d(filters * 2, filters * 4, kernel_size=[1, 1], padding='same', dilation=(1, 1))'''
        #self.batch2 = torch.nn.InstanceNorm2d(filters * 4, track_running_stats=False)
        
        
        self.convu3 = Conv_block42(filters * 1+filters * 2, filters,imsize=512, block_nums=2, fea_out=True)
        '''self.convu3 = Conv_block42(filters * 2, filters,imsize=512, block_nums=2)
        self.conv3 = nn.Conv2d(filters * 1, filters * 2, kernel_size=[1, 1], padding='same', dilation=(1, 1))'''

    def forward(self, inputs):
        x1, x2, x3, x4 = inputs
        x0 = F.interpolate(x4, size=[x4.shape[-2]*2, x4.shape[-1]*2], mode='bilinear')
        x0 = torch.cat([x0, x3], dim=1)
        x3 = self.convu1(x0)
        x0 = F.interpolate(x3, size=[x3.shape[-2]*2, x3.shape[-1]*2], mode='bilinear')
        
        x0 = torch.cat([x0, x2], dim=1)
        '''x2 = self.conv2(x2)
        x0 = x0*(F.sigmoid(x2))'''
        x22 = self.convu2(x0)
        x0 = F.interpolate(x22, size=[x22.shape[-2]*2, x22.shape[-1]*2], mode='bilinear')
        x0 = torch.cat([x0, x1], dim=1)
        '''x1 = self.conv3(x1)
        x0 = x0*(F.sigmoid(x1))'''
        outputs, xout = self.convu3(x0)

        return outputs, xout

class ConnectUnet(nn.Module):
    def __init__(self):
        super(ConnectUnet, self).__init__()
        filters = 64
        self.unet_decode0 = Unet_Decode(filters)
        self.unet_encode0 = Unet_Encode(filters)
        self.conv_out0 = nn.Conv2d(filters, 3, kernel_size=[1, 1], padding='same')

    def forward(self, inputs):
        inputs = inputs
        
        x0 = self.unet_encode0(inputs)
        x0, xout = self.unet_decode0(x0)
        output_seg0 = self.conv_out0(x0)
        
        output_seg0 = F.sigmoid(output_seg0)
        return [output_seg0], xout