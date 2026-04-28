import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import numpy as np


class GatedFusionModule(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, inter_channels=None):
        super(GatedFusionModule, self).__init__()
        
        if inter_channels is None:
            inter_channels = min(encoder_channels, decoder_channels)
        
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.inter_channels = inter_channels
        
        self.conv_encoder = nn.Sequential(
            nn.Conv2d(encoder_channels, inter_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv_decoder = nn.Sequential(
            nn.Conv2d(decoder_channels, inter_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )
        
        self.gate_encoder = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.Sigmoid()
        )
        
        self.gate_decoder = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.Sigmoid()
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, encoder_feat, decoder_feat):
        batch_size, _, h_enc, w_enc = encoder_feat.size()
        _, _, h_dec, w_dec = decoder_feat.size()
        
        if (h_enc, w_enc) != (h_dec, w_dec):
            decoder_feat = F.interpolate(
                decoder_feat, size=(h_enc, w_enc), 
                mode='bilinear', align_corners=False
            )
        
        enc_proj = self.conv_encoder(encoder_feat)
        dec_proj = self.conv_decoder(decoder_feat)
        
        concat = torch.cat([enc_proj, dec_proj], dim=1)
        
        gate_enc = self.gate_encoder(concat)
        gate_dec = self.gate_decoder(concat)
        
        gated_enc = enc_proj * gate_enc
        gated_dec = dec_proj * gate_dec
        
        fused = torch.cat([gated_enc, gated_dec], dim=1)
        output = self.fusion(fused)
        
        return output, (gate_enc, gate_dec)


class BidirectionalGatedFusion(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, inter_channels=None):
        super(BidirectionalGatedFusion, self).__init__()
        
        if inter_channels is None:
            inter_channels = min(encoder_channels, decoder_channels)
        
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.inter_channels = inter_channels
        
        self.enc_to_dec = GatedFusionModule(encoder_channels, decoder_channels, inter_channels)
        
        self.dec_to_enc = nn.Sequential(
            nn.Conv2d(decoder_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.Sigmoid()
        )
        
        self.enc_refine = nn.Sequential(
            nn.Conv2d(encoder_channels + inter_channels, encoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(encoder_channels),
            nn.ReLU(inplace=True)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, encoder_feat, decoder_feat):
        dec_to_encoder_feat, (gate_enc, gate_dec) = self.enc_to_dec(encoder_feat, decoder_feat)
        
        batch_size, _, h_enc, w_enc = encoder_feat.size()
        _, _, h_dec, w_dec = decoder_feat.size()
        
        if (h_enc, w_enc) != (h_dec, w_dec):
            decoder_feat_up = F.interpolate(
                decoder_feat, size=(h_enc, w_enc),
                mode='bilinear', align_corners=False
            )
        else:
            decoder_feat_up = decoder_feat
        
        sem_gate = self.dec_to_enc(decoder_feat_up)
        gated_semantics = sem_gate * decoder_feat_up[:, :self.inter_channels, :, :] if decoder_feat_up.size(1) >= self.inter_channels else sem_gate
        
        if gated_semantics.size(1) != self.inter_channels:
            gated_semantics = F.interpolate(
                gated_semantics.unsqueeze(1) if gated_semantics.dim() == 3 else gated_semantics,
                size=(h_enc, w_enc), mode='bilinear', align_corners=False
            )
        
        encoder_with_semantics = torch.cat([encoder_feat, sem_gate], dim=1)
        refined_encoder = self.enc_refine(encoder_with_semantics)
        
        return dec_to_encoder_feat, refined_encoder, (gate_enc, gate_dec, sem_gate)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class UpWithBidirectionalFusion(nn.Module):
    def __init__(self, in_channels, out_channels, use_bidirectional=True):
        super(UpWithBidirectionalFusion, self).__init__()
        self.use_bidirectional = use_bidirectional
        
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        if use_bidirectional:
            self.fusion = BidirectionalGatedFusion(
                encoder_channels=in_channels // 2,
                decoder_channels=in_channels // 2,
                inter_channels=out_channels
            )
            self.conv = DoubleConv(out_channels, out_channels)
        else:
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        if self.use_bidirectional:
            fused, refined_x2, gates = self.fusion(x2, x1)
            x = self.conv(fused)
            return x, refined_x2, gates
        else:
            x = torch.cat([x2, x1], dim=1)
            x = self.conv(x)
            return x, x2, None


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


class UNetBidirectionalGated(nn.Module):
    def __init__(self, n_channels=1, n_classes=2):
        super(UNetBidirectionalGated, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        
        self.up1 = UpWithBidirectionalFusion(1024, 512, use_bidirectional=True)
        self.up2 = UpWithBidirectionalFusion(512, 256, use_bidirectional=True)
        self.up3 = UpWithBidirectionalFusion(256, 128, use_bidirectional=True)
        self.up4 = UpWithBidirectionalFusion(128, 64, use_bidirectional=True)
        
        self.outc = OutConv(64, n_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        gates_dict = {}
        
        x, refined_x4, gates = self.up1(x5, x4)
        if gates:
            gates_dict['up1'] = gates
        
        x, refined_x3, gates = self.up2(x, x3)
        if gates:
            gates_dict['up2'] = gates
        
        x, refined_x2, gates = self.up3(x, x2)
        if gates:
            gates_dict['up3'] = gates
        
        x, refined_x1, gates = self.up4(x, x1)
        if gates:
            gates_dict['up4'] = gates
        
        logits = self.outc(x)
        
        return logits, gates_dict
    
    def predict(self, x, threshold=0.5):
        logits, _ = self.forward(x)
        if self.n_classes == 1:
            probs = torch.sigmoid(logits)
            return (probs > threshold).float(), probs
        else:
            probs = F.softmax(logits, dim=1)
            return torch.argmax(probs, dim=1, keepdim=True).float(), probs


def get_advanced_model(model_type='unet_bidirectional', n_channels=1, n_classes=2):
    if model_type == 'unet_bidirectional':
        return UNetBidirectionalGated(n_channels, n_classes)
    else:
        raise ValueError(f"Unknown advanced model type: {model_type}")
