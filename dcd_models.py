import math
import copy
import torch
import torch.nn.functional as F
import torch.nn as nn
from dgl.nn.pytorch.conv import GraphConv
from torch.nn import Linear
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

class deep_gcn(nn.Module):
    def __init__(self, input_dim, hidden, classes, num_layer, dropout, activation):
        super(deep_gcn, self).__init__()
        self.num_layer = num_layer
        self.layer = nn.ModuleList()
        self.drop = dropout
        self.acti = activation

        for i in range(num_layer):
            in_feat = input_dim if i == 0 else hidden
            out_feat = hidden if i < num_layer-1 else classes
            self.layer.append(GraphConv(in_feats=in_feat, out_feats=out_feat, allow_zero_in_degree=True, bias=False))

    def forward(self, g_list, features):
        g = g_list
        x = features
        h = F.dropout(x, self.drop[0], self.training)

        for j in range(self.num_layer):
            h = self.layer[j](g, h)
            if j < self.num_layer - 1:
                if self.acti:
                    h = F.relu(h)
                h = F.dropout(h, self.drop[1], self.training)

        return h


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim, num_layers, dropout, activation, bn):
        super(MLP, self).__init__()
        self.nl = num_layers
        self.drop = dropout
        self.acti = activation
        self.bn = bn

        self.bnlayer = nn.ModuleList()
        if bn:
            for i in range(num_layers):
                if i == 0:
                    self.bnlayer.append(nn.BatchNorm1d(input_dim))
                if 0 < i < num_layers:
                    self.bnlayer.append(nn.BatchNorm1d(hidden_dim))

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.layers.append(nn.Linear(input_dim, hidden_dim))
            if 0 < i < num_layers - 1:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            if i == num_layers - 1:
                self.layers.append(nn.Linear(hidden_dim, out_dim))

        self.init_parameter()

    def init_parameter(self):
        for i in range(self.nl):
            stdv = 1. / math.sqrt(self.layers[i].weight.size(1))
            self.layers[i].weight.data.normal_(-stdv, stdv)

    def forward(self, x):
        if self.bn:
            x = self.bnlayer[0](x)
        h = F.dropout(x, self.drop[0], self.training)
        for i in range(self.nl):
            h = self.layers[i](h)
            if i < self.nl - 1:
                if self.acti:
                    h = F.relu(h)
                    # h = F.leaky_relu(h)
                if self.bn and i+1 < self.nl:
                    h = self.bnlayer[i+1](h)
                h = F.dropout(h, self.drop[1], self.training)

        return h

class DualAttentionLayer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.in_dim = in_dim
        self.query = nn.Linear(in_dim, in_dim)
        self.key = nn.Linear(in_dim, in_dim)

    def forward(self, h, adj):
        # h: [N, in_dim]
        # Step1：自注意力重建邻接
        q = self.query(h)
        k = self.key(h)
        attention_scores = torch.mm(q, k.t())  # [N, N]
        reconstructed_adj = torch.softmax(attention_scores, dim=-1)

        # Step2：保证邻接为 dense，并确保同形状
        if adj.is_sparse:
            adj_dense = adj.to_dense()
        else:
            adj_dense = adj

        N = h.shape[0]
        adj_dense = adj_dense[:N, :N]
        reconstructed_adj = reconstructed_adj[:N, :N]

        # Step3：融合邻接
        blended_adj = 0.7 * adj_dense + 0.3 * reconstructed_adj

        # Step4：邻接传播，维度保持为 [N, in_dim]
        h_new = torch.mm(blended_adj, h)
        return h_new

# DCD-GNN
class DCD_GNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim,
                 num_layers, num_layers2,
                 dropout, activation, hop, combine, dataset):
        super(DCD_GNN, self).__init__()

        self.nl = num_layers2
        self.drop = dropout
        self.acti = activation
        self.hop = hop
        self.combine = combine
        self.num_layer = num_layers
        self.dataset = dataset
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # --- 原始 adaptive 参数 ---
        self.adaptive = nn.Parameter(torch.ones(num_layers) * 0.5)
        self.adaptive_lp = nn.Parameter(torch.ones(num_layers) * 0.5)
        self.adaptive_o = nn.Parameter(torch.ones(1))
        self.adaptive_o1 = nn.Parameter(torch.ones(1))

        # --- 双注意力 ---
        self.use_dual_attention = True
        if self.use_dual_attention:
            self.dual_attention_layers_lp = nn.ModuleList()
            self.dual_attention_layers_hp = nn.ModuleList()

            for i in range(num_layers):
                self.dual_attention_layers_lp.append(DualAttentionLayer(input_dim))
                self.dual_attention_layers_hp.append(DualAttentionLayer(input_dim))

        # --- hop 输出融合系数 ---
        if self.combine in ['sum', 'con']:
            self.ense_coe = nn.Parameter(torch.ones(num_layers))
            self.ense_coe1 = nn.Parameter(torch.ones(num_layers))


        # ----------- 主分路与 SGC 分路 融合权重 -----------
        self.fuse_alpha_param = nn.Parameter(torch.tensor(0.5))

        # --- MLP 部分 ---
        self.layers = nn.ModuleList()
        for i in range(num_layers2):
            if i == 0:
                if combine == 'con':
                    # 正确处理 concat： [hidden_dim || hidden_dim]
                    self.layers.append(nn.Linear(2*input_dim, hidden_dim))
                else:
                    self.layers.append(nn.Linear(input_dim, hidden_dim))
            elif i == num_layers2 - 1:
                self.layers.append(nn.Linear(hidden_dim, out_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))

        self.init_parameter()

    def init_parameter(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                stdv = 1.0 / math.sqrt(layer.weight.size(1))
                layer.weight.data.normal_(-stdv, stdv)

    def forward(self, adj_hp, adj_lp, h0):

        h0 = F.dropout(h0, self.drop[0], self.training)
        h = h0
        h_sg = h0
        h_list = []
        h_list_1 = []

        for i in range(self.num_layer):

            # --- dual attention ---
            if self.use_dual_attention:
                h_lp = self.dual_attention_layers_lp[i](h, adj_lp)
                h_hp = self.dual_attention_layers_hp[i](h, adj_hp)
                h_combined = self.adaptive_lp[i] * h_lp + self.adaptive[i] * h_hp
            else:
                h_combined = self.adaptive_lp[i] * torch.mm(adj_lp, h) + \
                             self.adaptive[i] * torch.mm(adj_hp, h)

            h = F.relu(h_combined)

            h_list.append(h)

        h1 = self.adaptive_o * h0
        h_sg = self.adaptive_o1 * h0

        # --- 注意力分路融合 hops ---
        for i in range(self.num_layer):
            h1 = h1 + h_list[i] * self.ense_coe[i]

        # 并行 SGC 分路
        h_g = h0
        for i in range(self.num_layer):
            h_g = torch.mm(adj_lp, h_g)
            h_list_1.append(h_g)

        # --- SGC 分路的hops融合 ---
        for i in range(0, self.num_layer):
            h_sg = h_sg + h_list_1[i] * self.ense_coe1[i]

        # 两分路融合
        alpha = torch.sigmoid(self.fuse_alpha_param)
        h_fused = alpha * h1 + (1 - alpha) * h_sg # shape [N, hidden_dim]
        # h_fused = 0 * h1 + 1 * h_sg
        h = h_fused

        # --- MLP ---
        for i in range(self.nl):
            h = self.layers[i](h)
            if i < self.nl - 1:
                if self.acti:
                    h = F.relu(h)
                h = F.dropout(h, self.drop[1], self.training)

        return h
