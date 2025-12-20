import dgl
import dgl.function as fn
import dgl.nn.pytorch as dglnn
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from utils import to_etype_name
from gwnn_conv import GWNNConv

class DGLLayer(nn.Module):
    def __init__(
        self,
        rating_vals,       # 离散等级列表（possible_rating_values）
        gene_in_units,     # 基因节点输入特征维度
        cell_in_units,     # 细胞节点输入特征维度
        msg_units,         # 每种关系消息聚合后的维度总和
        out_units,         # 输出特征维度
        dropout_rate=0.0,
        device=None,
    ):
        super(DGLLayer, self).__init__()
        self.rating_vals = rating_vals
        self.ufc = nn.Linear(msg_units, out_units)
        self.ifc = nn.Linear(msg_units, out_units)
        assert msg_units % len(rating_vals) == 0
        per_relation_units = msg_units // len(rating_vals)
        self.dropout = nn.Dropout(dropout_rate)

        # 使用 GWNNConv 替换原有的 HGATLinkConv
        subConv = {}
        for rating in rating_vals:
            etype = to_etype_name(rating)
            rev_etype = f"rev-{etype}"
            # gene -> cell
            subConv[etype] = GWNNConv(
                in_feats=gene_in_units,
                out_feats=per_relation_units,
                scales=[1,2,3],
                dropout=dropout_rate
            )
            # cell -> gene
            subConv[rev_etype] = GWNNConv(
                in_feats=cell_in_units,
                out_feats=per_relation_units,
                scales=[1,2,3],
                dropout=dropout_rate
            )

        # 构造多关系异构图卷积
        self.conv = dglnn.HeteroGraphConv(subConv, aggregate='stack')
        self.agg_act = nn.ReLU()
        self.out_act = lambda x: x
        self.device = device
        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, graph, ufeat=None, ifeat=None):
        in_feats = {"gene": ufeat, "cell": ifeat}
        # 执行所有子Conv并堆叠输出
        out_feats = self.conv(graph, in_feats)

        # 分离基因和细胞特征
        ufeat = out_feats["gene"].view(-1, len(self.rating_vals) * out_feats["gene"].shape[-1])
        ifeat = out_feats["cell"].view(-1, len(self.rating_vals) * out_feats["cell"].shape[-1])

        # 全局聚合及映射
        ufeat = self.agg_act(ufeat)
        ifeat = self.agg_act(ifeat)
        ufeat = self.dropout(ufeat)
        ifeat = self.dropout(ifeat)
        ufeat = self.ufc(ufeat)
        ifeat = self.ifc(ifeat)

        return self.out_act(ufeat), self.out_act(ifeat)

# Decoder 和其他模块保持不变，可直接从原 HGATLink.py 拷贝

class Decoder(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super(Decoder, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, graph, ufeat, ifeat):
        with graph.local_scope():
            ufeat = self.dropout(ufeat)
            ifeat = self.dropout(ifeat)
            graph.nodes['cell'].data['h'] = ifeat
            graph.nodes['gene'].data['h'] = ufeat
            graph.apply_edges(fn.u_dot_v('h', 'h', 'score'))
            return graph.edata['score']
