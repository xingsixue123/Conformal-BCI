#!/usr/bin/env python
# coding: utf-8
"""
All network architectures: FBCNet, EEGNet, DeepConvNet
@author: Ravikiran Mane
"""
import torch
import torch.nn as nn
import sys
import os
current_module = sys.modules[__name__]

debug = False


import torch
import torch.nn as nn

import torch.nn.functional as F
import numpy as np

from mne.decoding import CSP  # You can also implement CSP manually

# Optional local braindecode path for official ATCNet wrapper.
_bd_repo_path = os.path.join(os.path.dirname(__file__), 'network_adding', 'braindecode')
if _bd_repo_path not in sys.path and os.path.isdir(_bd_repo_path):
    sys.path.insert(0, _bd_repo_path)

_ATCNET_IMPORT_ERROR = None
try:
    from braindecode.models.atcnet import ATCNet as _ATCNetBase
except Exception as _e:
    _ATCNetBase = None
    _ATCNET_IMPORT_ERROR = _e

_EEGCONFORMER_IMPORT_ERROR = None
try:
    from braindecode.models.eegconformer import EEGConformer as _EEGConformerBase
except Exception as _e:
    _EEGConformerBase = None
    _EEGCONFORMER_IMPORT_ERROR = _e

_EEGTCNET_IMPORT_ERROR = None
try:
    from braindecode.models.eegtcnet import EEGTCNet as _EEGTCNetBase
except Exception as _e:
    _EEGTCNetBase = None
    _EEGTCNET_IMPORT_ERROR = _e


class FBCSP(nn.Module):
    def __init__(self, nChan, nTime, nClass=2, nBands=9, csp_components=4, *args, **kwargs):
        super(FBCSP, self).__init__()
        self.nBands = nBands
        self.csp_components = csp_components
        
        # Initialize CSP for each frequency band
        self.csp = [CSP(n_components=self.csp_components) for _ in range(self.nBands)]
        
        # Linear layer for classification
        self.classifier = nn.Linear(self.csp_components * self.nBands, nClass)
        
        pass
    
    def forward(self, x):
        # x shape: (batch, channel, time, bands)
        # Apply CSP on each band separately
        features = []
        for band in range(self.nBands):
            band_data = x[:, :, :, band].permute(0, 2, 1)  # Reshape to (batch, time, channel)
            csp_out = self.csp[band].fit_transform(band_data, y=None)  # CSP feature extraction
            features.append(csp_out)
        
        # Concatenate features from all bands
        features = torch.cat(features, dim=1)
        
        # Pass through the classifier
        out = self.classifier(features)
        return F.log_softmax(out, dim=1)
    





class shallowConvNet(nn.Module):
    def __init__(self, nChan, nTime, nClass=2, dropoutP=0.25, *args, **kwargs):
        super().__init__()
        nFilt_FirstLayer = 40

        # First block
        self.firstBlock = nn.Sequential(
            Conv2dWithConstraint(1, nFilt_FirstLayer, (1, 25), padding=0, bias=False, max_norm=2),
            Conv2dWithConstraint(nFilt_FirstLayer, nFilt_FirstLayer, (nChan, 1), padding=0, bias=False, max_norm=2),
            nn.BatchNorm2d(nFilt_FirstLayer),
            nn.Dropout(p=dropoutP),
        )

        # Final block
        self.lastLayer = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Reduce last dimension to 1 automatically
            nn.Conv2d(nFilt_FirstLayer, nClass, 1, bias=True),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.firstBlock(x)
        x = x ** 2
        x = nn.functional.avg_pool2d(x, (1, 75), stride=(1, 15))
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)
        x = torch.squeeze(x, 2)
        return x

class shallowConvNetNew(nn.Module):
    def __init__(self, nChan, nTime, nClass=2, dropoutP=0.25, *args, **kwargs):
        super().__init__()
        nFilt_FirstLayer = 40

        # First block
        self.firstBlock = nn.Sequential(
            Conv2dWithConstraint(1, nFilt_FirstLayer, (1, 25), padding=0, bias=False, max_norm=2),
            Conv2dWithConstraint(nFilt_FirstLayer, nFilt_FirstLayer, (nChan, 1), padding=0, bias=False, max_norm=2),
            nn.BatchNorm2d(nFilt_FirstLayer),
            
        )

        # Final block
        self.lastLayer = nn.Sequential(
            nn.Dropout(p=dropoutP),
            nn.AdaptiveAvgPool2d((1, 1)),  # Reduce last dimension to 1 automatically
            nn.Conv2d(nFilt_FirstLayer, nClass, 1, bias=True),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.firstBlock(x)
        x = x ** 2
        x = nn.functional.avg_pool2d(x, (1, 75), stride=(1, 15))
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)
        x = torch.squeeze(x, 2)
        return x




#%% Deep convnet - Baseline 1
class deepConvNet(nn.Module):
    def convBlock(self, inF, outF, dropoutP, kernalSize,  *args, **kwargs):
        return nn.Sequential(
            nn.Dropout(p=dropoutP),
            Conv2dWithConstraint(inF, outF, kernalSize, bias= False, max_norm = 2, *args, **kwargs),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d((1,3), stride = (1,3))
            )

    def firstBlock(self, outF, dropoutP, kernalSize, nChan, *args, **kwargs):
        return nn.Sequential(
                Conv2dWithConstraint(1,outF, kernalSize, padding = 0, max_norm = 2, *args, **kwargs),
                Conv2dWithConstraint(25, 25, (nChan, 1), padding = 0, bias= False, max_norm = 2),
                nn.BatchNorm2d(outF),
                nn.ELU(),
                nn.MaxPool2d((1,3), stride = (1,3))
                )

    def lastBlock(self, inF, outF, kernalSize, *args, **kwargs):
        return nn.Sequential(
                Conv2dWithConstraint(inF, outF, kernalSize, max_norm = 0.5,*args, **kwargs),
                nn.LogSoftmax(dim = 1))

    def calculateOutSize(self, model, nChan, nTime):
        '''
        Calculate the output based on input size.
        model is from nn.Module and inputSize is a array.
        '''
        data = torch.rand(1,1,nChan, nTime)
        model.eval()
        out = model(data).shape
        return out[2:]

    def __init__(self, nChan, nTime, nClass = 2, dropoutP = 0.25, *args, **kwargs):
        super(deepConvNet, self).__init__()

        kernalSize = (1,10)
        nFilt_FirstLayer = 25
        nFiltLaterLayer = [25, 50, 100, 200]

        firstLayer = self.firstBlock(nFilt_FirstLayer, dropoutP, kernalSize, nChan)
        middleLayers = nn.Sequential(*[self.convBlock(inF, outF, dropoutP, kernalSize)
            for inF, outF in zip(nFiltLaterLayer, nFiltLaterLayer[1:])])

        self.allButLastLayers = nn.Sequential(firstLayer, middleLayers)

        self.fSize = self.calculateOutSize(self.allButLastLayers, nChan, nTime)
        self.lastLayer = self.lastBlock(nFiltLaterLayer[-1], nClass, (1, self.fSize[1]))

    def forward(self, x):

        x = self.allButLastLayers(x)
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)
        x = torch.squeeze(x, 2)

        return x

#%% EEGNet Baseline 2
class eegNet(nn.Module):
    def initialBlocks(self, dropoutP, *args, **kwargs):
        block1 = nn.Sequential(
                nn.Conv2d(1, self.F1, (1, self.C1),
                          padding = (0, self.C1 // 2 ), bias =False),
                nn.BatchNorm2d(self.F1),
                Conv2dWithConstraint(self.F1, self.F1 * self.D, (self.nChan, 1),
                                     padding = 0, bias = False, max_norm = 1,
                                     groups=self.F1),
                nn.BatchNorm2d(self.F1 * self.D),
                nn.ELU(),
                nn.AvgPool2d((1,4), stride = 4),
                nn.Dropout(p = dropoutP))
        block2 = nn.Sequential(
                nn.Conv2d(self.F1 * self.D, self.F1 * self.D,  (1, 22),
                                     padding = (0, 22//2) , bias = False,
                                     groups=self.F1* self.D),
                nn.Conv2d(self.F1 * self.D, self.F2, (1,1),
                          stride =1, bias = False, padding = 0),
                nn.BatchNorm2d(self.F2),
                nn.ELU(),
                nn.AvgPool2d((1,8), stride = 8),
                nn.Dropout(p = dropoutP)
                )
        return nn.Sequential(block1, block2)

    def lastBlock(self, inF, outF, kernalSize, *args, **kwargs):
        return nn.Sequential(
                nn.Conv2d(inF, outF, kernalSize, *args, **kwargs),
                nn.LogSoftmax(dim = 1))

    def calculateOutSize(self, model, nChan, nTime):
        '''
        Calculate the output based on input size.
        model is from nn.Module and inputSize is a array.
        '''
        data = torch.rand(1,1,nChan, nTime)
        model.eval()
        out = model(data).shape
        return out[2:]

    def __init__(self, nChan, nTime, nClass = 2,
                 dropoutP = 0.25, F1=8, D = 2,
                 C1 = 125, *args, **kwargs):
        super(eegNet, self).__init__()
        self.F2 = D*F1
        self.F1 = F1
        self.D = D
        self.nTime = nTime
        self.nClass = nClass
        self.nChan = nChan
        self.C1 = C1

        self.firstBlocks = self.initialBlocks(dropoutP)
        self.fSize = self.calculateOutSize(self.firstBlocks, nChan, nTime)
        self.lastLayer = self.lastBlock(self.F2, nClass, (1, self.fSize[1]))

    def forward(self, x):
        x = self.firstBlocks(x)
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)
        x = torch.squeeze(x, 2)

        return x

class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, doWeightNorm = True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm: 
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)
    
class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, doWeightNorm = True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm: 
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)

#%% Support classes for FBNet Implementation
class VarLayer(nn.Module):
    '''
    The variance layer: calculates the variance of the data along given 'dim'
    '''
    def __init__(self, dim):
        super(VarLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return x.var(dim = self.dim, keepdim= True)

class StdLayer(nn.Module):
    '''
    The standard deviation layer: calculates the std of the data along given 'dim'
    '''
    def __init__(self, dim):
        super(StdLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return x.std(dim = self.dim, keepdim=True)

class LogVarLayer(nn.Module):
    '''
    The log variance layer: calculates the log variance of the data along given 'dim'
    (natural logarithm)
    '''
    def __init__(self, dim):
        super(LogVarLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.log(torch.clamp(x.var(dim = self.dim, keepdim= True), 1e-6, 1e6))

class MeanLayer(nn.Module):
    '''
    The mean layer: calculates the mean of the data along given 'dim'
    '''
    def __init__(self, dim):
        super(MeanLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return x.mean(dim = self.dim, keepdim=True)

class MaxLayer(nn.Module):
    '''
    The max layer: calculates the max of the data along given 'dim'
    '''
    def __init__(self, dim):
        super(MaxLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        ma ,ima = x.max(dim = self.dim, keepdim=True)
        return ma

class swish(nn.Module):
    '''
    The swish layer: implements the swish activation function
    '''
    def __init__(self):
        super(swish, self).__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)

class FBCNet(nn.Module):
    # just a FBCSP like structure : chan conv and then variance along the time axis
    '''
        FBNet with seperate variance for every 1s. 
        The data input is in a form of batch x 1 x chan x time x filterBand
    '''
    def SCB(self, m, nChan, nBands, doWeightNorm=True, *args, **kwargs):
        '''
        The spatial convolution block
        m : number of sptatial filters.
        nBands: number of bands in the data
        '''
        return nn.Sequential(
                Conv2dWithConstraint(nBands, m*nBands, (nChan, 1), groups= nBands,
                                     max_norm = 2 , doWeightNorm = doWeightNorm,padding = 0),
                nn.BatchNorm2d(m*nBands),
                swish()
                )

    def LastBlock(self, inF, outF, doWeightNorm=True, *args, **kwargs):
        return nn.Sequential(
                LinearWithConstraint(inF, outF, max_norm = 0.5, doWeightNorm = doWeightNorm, *args, **kwargs),
                nn.LogSoftmax(dim = 1))

    def __init__(self, nChan, nTime, nClass = 2, nBands = 9, m = 32,
                 temporalLayer = 'LogVarLayer', strideFactor= 4, doWeightNorm = True, *args, **kwargs):
        super(FBCNet, self).__init__()

        self.nBands = nBands
        self.m = m
        self.strideFactor = strideFactor

        # create all the parrallel SCBc
        self.scb = self.SCB(m, nChan, self.nBands, doWeightNorm = doWeightNorm)
        
        # Formulate the temporal agreegator
        self.temporalLayer = current_module.__dict__[temporalLayer](dim = 3)

        # The final fully connected layer
        self.lastLayer = self.LastBlock(self.m*self.nBands*self.strideFactor, nClass, doWeightNorm = doWeightNorm)

    def forward(self, x):
        x = torch.squeeze(x.permute((0,4,2,3,1)), dim = 4)
        x = self.scb(x)
        x = x.reshape([*x.shape[0:2], self.strideFactor, int(x.shape[3]/self.strideFactor)])
        x = self.temporalLayer(x)
        x = torch.flatten(x, start_dim= 1)
        x = self.lastLayer(x)
        return x
    
    
#%% The FBCNet
class FBCNet_old(nn.Module):
    '''
        Just a FBCSP like structure : Channel-wise convolution and then variance along the time axis
        The data input is in a form of batch x 1 x chan x time x filterBand
    '''
    def SCB(self, m, nChan, nBands, doWeightNorm=True, *args, **kwargs):
        '''
        The spatial convolution block
        m : number of spatial filters.
        nBands: number of bands in the data
        '''
        return nn.Sequential(
                Conv2dWithConstraint(nBands, m*nBands, (nChan, 1), groups= nBands,
                                     max_norm = 2 , doWeightNorm = doWeightNorm,padding = 0),
                nn.BatchNorm2d(m*nBands),
                nn.ELU()
                )

    def LastBlock(self, inF, outF, doWeightNorm=True, *args, **kwargs):
        return nn.Sequential(
                LinearWithConstraint(inF, outF, max_norm = 0.5, doWeightNorm = doWeightNorm, *args, **kwargs),
                nn.LogSoftmax(dim = 1))

    def __init__(self, nChan, nTime, nClass = 2, nBands = 9, m = 4,
                 temporalLayer = 'VarLayer', doWeightNorm = True, *args, **kwargs):
        super(FBCNet_old, self).__init__()

        self.nBands = nBands
        self.m = m

        # create all the parallel SCBc
        self.scb = self.SCB(m, nChan, self.nBands, doWeightNorm = doWeightNorm)
        
        # Formulate the temporal aggregator
        self.temporalLayer = current_module.__dict__[temporalLayer](dim = 3)

        # The final fully connected layer
        self.lastLayer = self.LastBlock(self.m*self.nBands, nClass, doWeightNorm = doWeightNorm)

    def forward(self, x):
        x = torch.squeeze(x.permute((0,4,2,3,1)), dim = 4)
        x = self.scb(x)
        x = self.temporalLayer(x)
        x = torch.flatten(x, start_dim= 1)
        x = self.lastLayer(x)
        return x


class _TCNResidualBlock(nn.Module):
    """Temporal residual block with causal dilated convolutions."""
    def __init__(self, in_ch, out_ch, kernel_size=4, dilation=1, drop_prob=0.3):
        super(_TCNResidualBlock, self).__init__()

        pad = (kernel_size - 1) * dilation
        self.pad = pad

        self.conv1 = nn.Conv1d(
            in_ch, out_ch, kernel_size=kernel_size,
            dilation=dilation, padding=pad, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.drop1 = nn.Dropout(drop_prob)

        self.conv2 = nn.Conv1d(
            out_ch, out_ch, kernel_size=kernel_size,
            dilation=dilation, padding=pad, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop2 = nn.Dropout(drop_prob)

        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) \
            if in_ch != out_ch else nn.Identity()

    def _causal_crop(self, x):
        if self.pad > 0:
            return x[:, :, :-self.pad]
        return x

    def forward(self, x):
        out = self.conv1(x)
        out = self._causal_crop(out)
        out = self.bn1(out)
        out = F.elu(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self._causal_crop(out)
        out = self.bn2(out)
        out = F.elu(out)
        out = self.drop2(out)

        res = self.residual(x)
        if res.size(-1) != out.size(-1):
            res = res[:, :, -out.size(-1):]

        return F.elu(out + res)


class _ATCWindowBlock(nn.Module):
    """Attention + TCN block for a single temporal window."""
    def __init__(
        self,
        in_features,
        att_num_heads=2,
        att_drop_prob=0.5,
        tcn_depth=2,
        tcn_kernel_size=4,
        tcn_n_filters=32,
        tcn_drop_prob=0.3,
    ):
        super(_ATCWindowBlock, self).__init__()

        # Multi-head attention requires embed_dim % num_heads == 0
        if in_features % att_num_heads != 0:
            att_num_heads = 1

        self.att = nn.MultiheadAttention(
            embed_dim=in_features,
            num_heads=att_num_heads,
            dropout=att_drop_prob,
            batch_first=True,
        )
        self.att_norm = nn.LayerNorm(in_features)

        blocks = []
        ch_in = in_features
        for i in range(tcn_depth):
            dilation = 2 ** i
            blocks.append(
                _TCNResidualBlock(
                    in_ch=ch_in,
                    out_ch=tcn_n_filters,
                    kernel_size=tcn_kernel_size,
                    dilation=dilation,
                    drop_prob=tcn_drop_prob,
                )
            )
            ch_in = tcn_n_filters

        self.tcn = nn.Sequential(*blocks)
        self.out_dim = tcn_n_filters

    def forward(self, x):
        # x: [B, L, F]
        att_out, _ = self.att(x, x, x, need_weights=False)
        x = self.att_norm(x + att_out)

        # TCN: [B, L, F] -> [B, F, L]
        x = x.transpose(1, 2)
        x = self.tcn(x)

        # Last temporal step
        return x[:, :, -1]


class ATCNet(nn.Module):
    """ATCNet adapter for this pipeline.

    Priority:
    1) official braindecode ATCNet (if importable in current environment)
    2) local ATCNet-compatible fallback (for Python/env compatibility)

    Pipeline input  : [B, 1, nChan, nTime]
    Pipeline output : log-probabilities [B, nClass] for NLLLoss.
    """
    def __init__(
        self,
        nChan,
        nTime,
        nClass=2,
        dropoutP=0.5,
        conv_block_n_filters=16,
        conv_block_kernel_length_1=64,
        conv_block_kernel_length_2=16,
        conv_block_pool_size_1=8,
        conv_block_pool_size_2=7,
        conv_block_depth_mult=2,
        conv_block_dropout=None,
        n_windows=5,
        att_head_dim=8,
        att_num_heads=2,
        att_drop_prob=0.5,
        tcn_depth=2,
        tcn_kernel_size=4,
        tcn_n_filters=32,
        tcn_drop_prob=None,
        concat=False,
        max_norm_const=0.25,
        *args,
        **kwargs
    ):
        super(ATCNet, self).__init__()

        # Keep compatibility with existing config style.
        if conv_block_dropout is None:
            conv_block_dropout = dropoutP
        if tcn_drop_prob is None:
            tcn_drop_prob = dropoutP

        self._use_official = _ATCNetBase is not None

        if self._use_official:
            # tcn_n_filters is accepted for backward compatibility with prior
            # wrapper signatures; official braindecode ATCNet derives this
            # internally.
            _ = tcn_n_filters

            self.backbone = _ATCNetBase(
                n_chans=nChan,
                n_outputs=nClass,
                n_times=nTime,
                conv_block_n_filters=conv_block_n_filters,
                conv_block_kernel_length_1=conv_block_kernel_length_1,
                conv_block_kernel_length_2=conv_block_kernel_length_2,
                conv_block_pool_size_1=conv_block_pool_size_1,
                conv_block_pool_size_2=conv_block_pool_size_2,
                conv_block_depth_mult=conv_block_depth_mult,
                conv_block_dropout=conv_block_dropout,
                n_windows=n_windows,
                head_dim=att_head_dim,
                num_heads=att_num_heads,
                att_drop_prob=att_drop_prob,
                tcn_depth=tcn_depth,
                tcn_kernel_size=tcn_kernel_size,
                tcn_drop_prob=tcn_drop_prob,
                concat=concat,
                max_norm_const=max_norm_const,
            )
            self.logsoftmax = nn.LogSoftmax(dim=1)
            return

        # ---------------- Fallback implementation ----------------
        self.n_windows = max(1, int(n_windows))
        self.concat = concat

        f1 = conv_block_n_filters
        f2 = conv_block_n_filters * conv_block_depth_mult

        # EEGNet-like convolutional encoder
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, f1, (1, conv_block_kernel_length_1),
                      padding=(0, conv_block_kernel_length_1 // 2), bias=False),
            nn.BatchNorm2d(f1),

            nn.Conv2d(
                f1,
                f2,
                (nChan, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, conv_block_pool_size_1), stride=(1, conv_block_pool_size_1)),
            nn.Dropout(conv_block_dropout),

            nn.Conv2d(
                f2,
                f2,
                (1, conv_block_kernel_length_2),
                padding=(0, conv_block_kernel_length_2 // 2),
                groups=f2,
                bias=False,
            ),
            nn.Conv2d(f2, f2, (1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, conv_block_pool_size_2), stride=(1, conv_block_pool_size_2)),
            nn.Dropout(conv_block_dropout),
        )

        self.window_blocks = nn.ModuleList([
            _ATCWindowBlock(
                in_features=f2,
                att_num_heads=att_num_heads,
                att_drop_prob=att_drop_prob,
                tcn_depth=tcn_depth,
                tcn_kernel_size=tcn_kernel_size,
                tcn_n_filters=tcn_n_filters,
                tcn_drop_prob=tcn_drop_prob,
            )
            for _ in range(self.n_windows)
        ])

        out_dim = tcn_n_filters * self.n_windows if self.concat else tcn_n_filters
        self.classifier = nn.Linear(out_dim, nClass)

    def _build_windows(self, x):
        """
        Build overlapping windows from temporal feature sequence.
        x: [B, T, F]
        """
        seq_len = x.size(1)
        n_win = min(self.n_windows, seq_len)
        win_len = max(1, seq_len - n_win + 1)

        windows = []
        for i in range(n_win):
            start = i
            end = start + win_len
            if end > seq_len:
                end = seq_len
                start = max(0, end - win_len)
            windows.append(x[:, start:end, :])

        while len(windows) < self.n_windows:
            windows.append(windows[-1])

        return windows

        # tcn_n_filters is accepted for backward compatibility with prior wrapper
        # signatures; official braindecode ATCNet derives this internally.
        _ = tcn_n_filters

        self.backbone = _ATCNetBase(
            n_chans=nChan,
            n_outputs=nClass,
            n_times=nTime,
            conv_block_n_filters=conv_block_n_filters,
            conv_block_kernel_length_1=conv_block_kernel_length_1,
            conv_block_kernel_length_2=conv_block_kernel_length_2,
            conv_block_pool_size_1=conv_block_pool_size_1,
            conv_block_pool_size_2=conv_block_pool_size_2,
            conv_block_depth_mult=conv_block_depth_mult,
            conv_block_dropout=conv_block_dropout,
            n_windows=n_windows,
            head_dim=att_head_dim,
            num_heads=att_num_heads,
            att_drop_prob=att_drop_prob,
            tcn_depth=tcn_depth,
            tcn_kernel_size=tcn_kernel_size,
            tcn_drop_prob=tcn_drop_prob,
            concat=concat,
            max_norm_const=max_norm_const,
        )
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        if self._use_official:
            # (B, 1, C, T) -> (B, C, T)
            if x.dim() == 4 and x.shape[1] == 1:
                x = x.squeeze(1)
            x = self.backbone(x)
            return self.logsoftmax(x)

        # Fallback path expects [B, 1, C, T]
        x = self.conv_block(x)

        # [B, F, 1, T'] -> [B, T', F]
        x = x.squeeze(2).transpose(1, 2)

        windows = self._build_windows(x)
        window_features = []
        for i, w in enumerate(windows):
            window_features.append(self.window_blocks[i](w))

        if self.concat:
            x = torch.cat(window_features, dim=1)
        else:
            x = torch.stack(window_features, dim=1).mean(dim=1)

        x = self.classifier(x)
        return F.log_softmax(x, dim=1)


class _ConformerPatchEmbedding(nn.Module):
    """Patch embedding block from official EEG-Conformer design."""
    def __init__(
        self,
        n_chan,
        n_filters_time=40,
        filter_time_length=25,
        pool_time_length=75,
        pool_time_stride=15,
        drop_prob=0.5,
    ):
        super(_ConformerPatchEmbedding, self).__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, n_filters_time, (1, filter_time_length), (1, 1)),
            nn.Conv2d(n_filters_time, n_filters_time, (n_chan, 1), (1, 1)),
            nn.BatchNorm2d(n_filters_time),
            nn.ELU(),
            nn.AvgPool2d((1, pool_time_length), (1, pool_time_stride)),
            nn.Dropout(drop_prob),
        )
        self.projection = nn.Conv2d(n_filters_time, n_filters_time, (1, 1), (1, 1))

    def forward(self, x):
        # x: [B, 1, C, T]
        x = self.shallownet(x)
        x = self.projection(x)
        # [B, E, 1, S] -> [B, S, E]
        return x.squeeze(2).transpose(1, 2)


class _ConformerFFN(nn.Module):
    def __init__(self, emb_size, expansion=4, drop_p=0.5):
        super(_ConformerFFN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

    def forward(self, x):
        return self.net(x)


class _ConformerEncoderBlock(nn.Module):
    def __init__(self, emb_size, num_heads=10, drop_p=0.5, expansion=4):
        super(_ConformerEncoderBlock, self).__init__()
        if emb_size % num_heads != 0:
            num_heads = 1

        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=emb_size,
            num_heads=num_heads,
            dropout=drop_p,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(drop_p)

        self.norm2 = nn.LayerNorm(emb_size)
        self.ffn = _ConformerFFN(emb_size=emb_size, expansion=expansion, drop_p=drop_p)
        self.drop2 = nn.Dropout(drop_p)

    def forward(self, x):
        y = self.norm1(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop1(y)

        y = self.norm2(x)
        y = self.ffn(y)
        x = x + self.drop2(y)
        return x


class _ConformerEncoder(nn.Module):
    def __init__(self, depth, emb_size, num_heads=10, drop_p=0.5):
        super(_ConformerEncoder, self).__init__()
        self.blocks = nn.ModuleList([
            _ConformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                drop_p=drop_p,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _ConformerClassificationHead(nn.Module):
    def __init__(self, in_features, n_class, drop_prob_1=0.5, drop_prob_2=0.3):
        super(_ConformerClassificationHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ELU(),
            nn.Dropout(drop_prob_1),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(drop_prob_2),
            nn.Linear(32, n_class),
        )

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return self.fc(x)


class EEGConformer(nn.Module):
    """EEGConformer adapter for this pipeline.

    Priority:
    1) official braindecode EEGConformer (if importable in current environment)
    2) local EEG-Conformer-compatible fallback (for Python/env compatibility)

    Pipeline input  : [B, 1, nChan, nTime]
    Pipeline output : log-probabilities [B, nClass] for NLLLoss.
    """
    def __init__(
        self,
        nChan,
        nTime,
        nClass=2,
        # EEGConformer defaults (Song et al.)
        n_filters_time=40,
        filter_time_length=25,
        pool_time_length=75,
        pool_time_stride=15,
        drop_prob=0.5,
        n_transformer_layers=6,
        n_attention_heads=10,
        att_drop_prob=0.5,
        final_fc_length='auto',
        *args,
        **kwargs
    ):
        super(EEGConformer, self).__init__()

        self._use_official = _EEGConformerBase is not None
        self._official_import_error = _EEGCONFORMER_IMPORT_ERROR

        if self._use_official:
            try:
                self.backbone = _EEGConformerBase(
                    n_chans=nChan,
                    n_outputs=nClass,
                    n_times=nTime,
                    n_filters_time=n_filters_time,
                    filter_time_length=filter_time_length,
                    pool_time_length=pool_time_length,
                    pool_time_stride=pool_time_stride,
                    drop_prob=drop_prob,
                    num_layers=n_transformer_layers,
                    num_heads=n_attention_heads,
                    att_drop_prob=att_drop_prob,
                    final_fc_length=final_fc_length,
                )
            except TypeError:
                # Fallback for older API naming
                self.backbone = _EEGConformerBase(
                    n_chans=nChan,
                    n_outputs=nClass,
                    n_times=nTime,
                    n_filters_time=n_filters_time,
                    filter_time_length=filter_time_length,
                    pool_time_length=pool_time_length,
                    pool_time_stride=pool_time_stride,
                    drop_prob=drop_prob,
                    att_depth=n_transformer_layers,
                    att_heads=n_attention_heads,
                    att_drop_prob=att_drop_prob,
                    final_fc_length=final_fc_length,
                    add_log_softmax=False,
                )
            self.logsoftmax = nn.LogSoftmax(dim=1)
            return

        # ---------------- Fallback implementation ----------------
        # Safety scaling for short windows.
        conv_out_time = max(1, nTime - filter_time_length + 1)
        pool_time_length = max(1, min(pool_time_length, conv_out_time))
        pool_time_stride = max(1, min(pool_time_stride, pool_time_length))

        self.patch_embedding = _ConformerPatchEmbedding(
            n_chan=nChan,
            n_filters_time=n_filters_time,
            filter_time_length=filter_time_length,
            pool_time_length=pool_time_length,
            pool_time_stride=pool_time_stride,
            drop_prob=drop_prob,
        )

        self.transformer = _ConformerEncoder(
            depth=n_transformer_layers,
            emb_size=n_filters_time,
            num_heads=n_attention_heads,
            drop_p=att_drop_prob,
        )

        # Infer flattened FC size using a dummy pass.
        with torch.no_grad():
            dummy = torch.ones(1, 1, nChan, nTime)
            tok = self.patch_embedding(dummy)
            fc_in = tok.shape[1] * tok.shape[2]

        self.classifier = _ConformerClassificationHead(in_features=fc_in, n_class=nClass)

    def forward(self, x):
        if self._use_official:
            # Braindecode EEGConformer expects [B, C, T]
            if x.dim() == 4 and x.shape[1] == 1:
                x = x.squeeze(1)
            x = self.backbone(x)
            return self.logsoftmax(x)

        # Fallback expects [B, 1, C, T]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.patch_embedding(x)
        x = self.transformer(x)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)


class _EEGTCNetChomp1d(nn.Module):
    """Remove right-side padding for causal Conv1d."""
    def __init__(self, chomp_size):
        super(_EEGTCNetChomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class _EEGTCNetEEGNetTC(nn.Module):
    """EEGNet front-end block used by EEGTCNet (faithful to original design)."""
    def __init__(
        self,
        n_chans,
        filter_1=8,
        kern_length=64,
        depth_multiplier=2,
        drop_prob=0.5,
    ):
        super(_EEGTCNetEEGNetTC, self).__init__()

        self.filter_1 = filter_1
        self.filter_2 = self.filter_1 * depth_multiplier

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=self.filter_1,
            kernel_size=(kern_length, 1),
            padding=(kern_length // 2, 0),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(self.filter_1)

        self.depthwise_conv = nn.Conv2d(
            in_channels=self.filter_1,
            out_channels=self.filter_2,
            kernel_size=(1, n_chans),
            groups=self.filter_1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(self.filter_2)
        self.pool1 = nn.AvgPool2d(kernel_size=(8, 1))
        self.drop1 = nn.Dropout(p=drop_prob)

        self.separable_conv_depthwise = nn.Conv2d(
            in_channels=self.filter_2,
            out_channels=self.filter_2,
            kernel_size=(self.filter_2, 1),
            groups=self.filter_2,
            padding=(self.filter_2 // 2, 0),
            bias=False,
        )
        self.separable_conv_pointwise = nn.Conv2d(
            in_channels=self.filter_2,
            out_channels=self.filter_2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(self.filter_2)
        self.pool2 = nn.AvgPool2d(kernel_size=(self.filter_1, 1))
        self.drop2 = nn.Dropout(p=drop_prob)
        self.act = nn.ELU()

    def forward(self, x):
        # x: [B, 1, T, C]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)

        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.separable_conv_depthwise(x)
        x = self.separable_conv_pointwise(x)
        x = self.bn3(x)
        x = self.act(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x


class _EEGTCNetTCNBlock(nn.Module):
    """Dilated causal residual TCN block from EEGTCNet."""
    def __init__(
        self,
        input_dimension,
        depth=2,
        kernel_size=4,
        filters=12,
        drop_prob=0.5,
    ):
        super(_EEGTCNetTCNBlock, self).__init__()

        self.depth = depth
        self.filters = filters
        self.downsample = (
            nn.Conv1d(input_dimension, filters, kernel_size=1, bias=False)
            if input_dimension != filters
            else None
        )

        self.layers = nn.ModuleList()
        for i in range(depth):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            block = nn.Sequential(
                nn.Conv1d(
                    in_channels=input_dimension if i == 0 else filters,
                    out_channels=filters,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding,
                    bias=False,
                ),
                _EEGTCNetChomp1d(padding),
                nn.ELU(),
                nn.Dropout(drop_prob),
                nn.Conv1d(
                    in_channels=filters,
                    out_channels=filters,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding,
                    bias=False,
                ),
                _EEGTCNetChomp1d(padding),
                nn.ELU(),
                nn.Dropout(drop_prob),
            )
            self.layers.append(block)

        self.act = nn.ELU()

    def forward(self, x):
        # x: [B, T, F]
        x = x.transpose(1, 2)  # [B, F, T]

        res = x if self.downsample is None else self.downsample(x)
        out = x
        for layer in self.layers:
            out = layer(out)
            out = self.act(out + res)
            res = out

        return out.transpose(1, 2)  # [B, T, F]


class EEGTCNet(nn.Module):
    """EEGTCNet adapter for this pipeline.

    Priority:
    1) official braindecode EEGTCNet (if importable in current environment)
    2) local EEGTCNet-compatible fallback (for Python/env compatibility)

    Pipeline input  : [B, 1, nChan, nTime]
    Pipeline output : log-probabilities [B, nClass] for NLLLoss.
    """
    def __init__(
        self,
        nChan,
        nTime,
        nClass=2,
        depth_multiplier=2,
        filter_1=8,
        kern_length=64,
        drop_prob=0.5,
        tcn_depth=2,
        tcn_kernel_size=4,
        tcn_filters=12,
        max_norm_const=0.25,
        *args,
        **kwargs
    ):
        super(EEGTCNet, self).__init__()

        self._use_official = _EEGTCNetBase is not None
        self._official_import_error = _EEGTCNET_IMPORT_ERROR

        if self._use_official:
            self.backbone = _EEGTCNetBase(
                n_chans=nChan,
                n_outputs=nClass,
                n_times=nTime,
                depth_multiplier=depth_multiplier,
                filter_1=filter_1,
                kern_length=kern_length,
                drop_prob=drop_prob,
                depth=tcn_depth,
                kernel_size=tcn_kernel_size,
                filters=tcn_filters,
                max_norm_const=max_norm_const,
            )
            self.logsoftmax = nn.LogSoftmax(dim=1)
            return

        # ---------------- Fallback implementation ----------------
        self.arrange_dim_input = lambda x: x.unsqueeze(1).transpose(2, 3)
        self.eegnet_tc = _EEGTCNetEEGNetTC(
            n_chans=nChan,
            filter_1=filter_1,
            kern_length=kern_length,
            depth_multiplier=depth_multiplier,
            drop_prob=drop_prob,
        )
        self.filter_2 = filter_1 * depth_multiplier
        self.tcn_block = _EEGTCNetTCNBlock(
            input_dimension=self.filter_2,
            depth=tcn_depth,
            kernel_size=tcn_kernel_size,
            filters=tcn_filters,
            drop_prob=drop_prob,
        )
        self.final_layer = LinearWithConstraint(
            tcn_filters,
            nClass,
            max_norm=max_norm_const,
            doWeightNorm=True,
        )

    def forward(self, x):
        if self._use_official:
            # Braindecode EEGTCNet expects [B, C, T]
            if x.dim() == 4 and x.shape[1] == 1:
                x = x.squeeze(1)
            x = self.backbone(x)
            return self.logsoftmax(x)

        # Fallback expects [B, C, T]
        if x.dim() == 4 and x.shape[1] == 1:
            x = x.squeeze(1)

        # [B, C, T] -> [B, 1, T, C]
        x = self.arrange_dim_input(x)
        x = self.eegnet_tc(x)           # [B, F2, T', 1]
        x = x.squeeze(3).transpose(1, 2)  # [B, T', F2]
        x = self.tcn_block(x)           # [B, T', Ft]
        x = x[:, -1, :]                 # [B, Ft]
        x = self.final_layer(x)         # [B, nClass]
        return F.log_softmax(x, dim=1)


