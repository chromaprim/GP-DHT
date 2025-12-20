import dgl
import dgl.function as fn
import dgl.nn.pytorch as dglnn
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch
from utils import to_etype_name
import math
from torch_geometric.utils import softmax
import matplotlib.pyplot as plt
class HGATLinkConv(nn.Module):
    def __init__(
            self, in_feats,k_feats, out_feats,heads,d_k,weight=True,weight_k=True,relation_att=True, device=None, dropout_rate=0.0
    ):
        super(HGATLinkConv, self).__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._k_feats = k_feats
        self.device = device
        self.dropout = nn.Dropout(dropout_rate)
        self.n_heads = heads
        self.d_k = d_k
        if weight:
            self.weight = nn.Parameter(th.Tensor(in_feats, out_feats))
        else:
            self.register_parameter("weight", None)
        if weight_k:
            self.weight_k = nn.Parameter(th.Tensor(k_feats, out_feats))
        else:
            self.register_parameter("weight_k", None)

        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize parameters."""
        if self.weight is not None:
            nn.init.xavier_uniform_(self.weight)
            nn.init.xavier_uniform_(self.weight_k)

    def forward(self, graph, feat,weight=None,weight_k=None):


        with graph.local_scope():
            if isinstance(feat, tuple):
                feat, _ = feat

            cj = graph.srcdata["cj"]
            ci = graph.dstdata["ci"]

            if self.device is not None:
                cj = cj.to(self.device)
                ci = ci.to(self.device)
            if weight is not None:
                if self.weight is not None:
                    raise dgl.DGLError(
                        "External weight is provided while at the same time the"
                        " module has defined its own weight parameter. Please"
                        " create the module with flag weight=False."
                    )
            else:
                weight = self.weight
                weight_k = self.weight_k

            res = feat
            if weight is not None:
                feat = dot_or_identity(feat, weight, self.device)
                weight_k = dot_or_identity(res, weight_k, self.device)
            #Attention mechanisms
            q_mat = (weight_k * ci).view(-1, self.n_heads, self.d_k)

            k_mat = q_mat
            q_mat_norm = F.normalize(q_mat, p=2., dim=-1)
            k_mat_norm = F.normalize(k_mat, p=2., dim=-1)
            alpha = torch.abs(k_mat_norm * q_mat_norm).view(k_mat_norm.size(0), -1)
            Tau = 0.25

            feat = F.relu(feat * self.dropout(cj))

            graph.srcdata["h"] = feat

            graph.update_all(
                fn.copy_u(u="h", out="m"), fn.max(msg="m", out="h")
            )

            rst = graph.dstdata["h"]
            attn = F.softmax(alpha/Tau, dim=1)
            #The target genetic profile adjusts itself to update
            out = rst*attn

        return out



class DGLLayer(nn.Module):
    def __init__(
            self,
            rating_vals,      # 离散等级列表（possible_rating_values）
            gene_in_units,    # 基因节点输入特征维度
            cell_in_units,    # 细胞节点输入特征维度
            msg_units,        # 每种关系消息聚合后的维度总和
            out_units,        # 输出特征维度
            dropout_rate=0.0,

            device=None,
    ):
        super(DGLLayer, self).__init__()
        self.rating_vals = rating_vals

        # 用于最后的节点特征映射：msg_units → out_units
        self.ufc = nn.Linear(msg_units, out_units)
        self.ifc = nn.Linear(msg_units, out_units)


        assert msg_units % len(rating_vals) == 0

        msg_units = msg_units // len(rating_vals)

        self.dropout = nn.Dropout(dropout_rate)
        self.W_r = nn.ParameterDict()
        self.W_k = nn.ParameterDict()
        # 准备为每条关系创建一个 HGATLinkConv 子模块
        subConv = {}
        for rating in rating_vals:


            rating = to_etype_name(rating)
            rev_rating = "rev-%s" % rating
            heads = 4
            d_k =64
            self.W_r = None
            self.W_k = None
            subConv[rating] = HGATLinkConv(
                gene_in_units,
                cell_in_units,
                msg_units,
                heads,
                d_k,
                weight=True,
                weight_k=True,
                relation_att=True,
                device=device,
                dropout_rate=dropout_rate,
            )
            subConv[rev_rating] = HGATLinkConv(
                cell_in_units,
                gene_in_units,
                msg_units,
                heads,
                d_k,
                weight=True,
                weight_k=True,
                relation_att=True,
                device=device,
                dropout_rate=dropout_rate,
            )
        # 一次性构造多关系异构图卷积
        self.conv = dglnn.HeteroGraphConv(subConv, aggregate='stack')
        self.agg_act = nn.ReLU()
        self.out_act = lambda x: x
        self.device = device
        self.reset_parameters()

    def partial_to(self, device):

        assert device == self.device
        if device is not None:
            self.ufc.cuda(device)
            if self.share_gene_item_param is False:
                self.ifc.cuda(device)
            self.dropout.cuda(device)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, graph, ufeat=None, ifeat=None):

        in_feats = {"gene": ufeat, "cell": ifeat}

        mod_args = {}
        for i, rating in enumerate(self.rating_vals):
            rating = to_etype_name(rating)
            rev_rating = "rev-%s" % rating
            mod_args[rating] = (
                self.W_r[rating] if self.W_r is not None else None,
            )
            mod_args[rev_rating] = (
                self.W_r[rev_rating] if self.W_r is not None else None,
            )

        #1071*15*256  704*15*256
        # self.conv 内部会对每个 etype（即每个等级的子图）并行调用对应的 HGATLinkConv，
        # HGATLinkConv 做 attention‐based message passing + max‐pooling（reduce='max'）
        out_feats = self.conv(graph, in_feats, mod_args=mod_args)

        ufeat = out_feats["gene"]
        ifeat = out_feats["cell"]

        ufeat = ufeat.view(ufeat.shape[0], -1)

        ifeat = ifeat.view(ifeat.shape[0], -1)

        # fc and non-linear
        ufeat = self.agg_act(ufeat)
        ifeat = self.agg_act(ifeat)
        ufeat = self.dropout(ufeat)
        ifeat = self.dropout(ifeat)
        ufeat = self.ufc(ufeat)
        ifeat = self.ifc(ifeat)
        return self.out_act(ufeat), self.out_act(ifeat)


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
            graph.nodes["cell"].data["h"] = ifeat
            graph.nodes["gene"].data["h"] = ufeat
            graph.apply_edges(fn.u_dot_v("h", "h", "sr"))

            return graph.edata['sr']


def dot_or_identity(A, B, device=None):
    # if A is None, treat as identity matrix
    if A is None:
        return B
    elif len(A.shape) == 1:
        if device is None:
            return B[A]
        else:
            return B[A].to(device)
    else:
        return A @ B


class LinearNet(nn.Module):
    def __init__(self, emb_dim=256):
        super(LinearNet, self).__init__()
        self.ac = nn.GELU()

        d_model=emb_dim
        num_head=4
        num_layers=2

        self.dropout1=torch.nn.Dropout(0.5)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_head, batch_first=True)
        self.decoder_layer =  nn.TransformerDecoderLayer(d_model=d_model, nhead=4, dim_feedforward=emb_dim,dropout=0.5)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.transformer_decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=1)
        self.position_embedding = nn.Embedding(2, emb_dim)

        self.flatten = nn.Flatten()
        self.linear256 = nn.Linear(512, 256)
        self.layernorm256 = nn.LayerNorm(256)
        self.batchnorm256 = nn.BatchNorm1d(256)

        self.linear2 = nn.Linear(256, 1)


        self.linear512 = nn.Linear(1024, 512)
        self.layernorm512  = nn.LayerNorm(512)
        self.batchnorm512  = nn.BatchNorm1d(512)
        self.linear3 = nn.Linear(512, 1)


        self.actf = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        #self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):

        x = self.dropout1(x)

        out = self.transformer_encoder(x)
        out = self.transformer_decoder(x,out)

        out = self.flatten(out)

        out = self.linear256(out)

        out = self.dropout(out)
        out = self.batchnorm256(out)
        out = self.ac(out)
        x = self.linear2(out)

        return x



class TransformerNet2(nn.Module):
    def __init__(self, dim=256, heads=4, ff_hidden=512, dropout=0.3):
        super(TransformerNet2, self).__init__()

        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))  # [1, 2, D]
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # Encoder
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=ff_hidden,
                                                        dropout=dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

        # Decoder
        self.decoder_layer = nn.TransformerDecoderLayer(d_model=dim, nhead=heads, dim_feedforward=ff_hidden,
                                                        dropout=dropout, batch_first=True, activation='gelu')
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=1)

        # Projection layers
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2 * dim, 256)
        self.norm1 = nn.LayerNorm(256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(dropout)

        self.linear2 = nn.Linear(256, 1)
        self.act = nn.GELU()

    def forward(self, x):  # x: [B, 2, D], assume token[0]=TF, token[1]=target
        B = x.size(0)
        x = x + self.pos_embedding  # Add position info

        memory = self.encoder(x)    # Encoder outputs [B, 2, D]

        # Split TF (source) and target (query)
        query = x[:, 1:].clone()    # target: [B, 1, D]
        source = memory             # TF+target full context

        out = self.decoder(tgt=query, memory=source)  # [B, 1, D]
        out = out.view(B, -1)       # Flatten from [B, 1, D] → [B, D]

        # concat with encoder TF embedding for full context (optional)
        tf_encoded = memory[:, 0, :]  # [B, D]
        combined = torch.cat([out, tf_encoded], dim=1)  # [B, 2*D]

        out = self.linear1(combined)
        out = self.dropout1(out)
        out = self.bn1(out)
        out = self.norm1(out)
        out = self.act(out)
        score = self.linear2(out).squeeze(-1)  # [B]

        return score  # Optionally: return score, attn_weights

class TransformerNet(nn.Module):
    def __init__(self, dim=256, heads=4, ff_hidden=512, dropout=0.3):
        super(TransformerNet, self).__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))  # [1, 2, D]
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_hidden),
            nn.GELU(),
            nn.Linear(ff_hidden, dim)
        )
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        self.out_proj = nn.Sequential(
            nn.Linear(2 * dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x):  # x: [B, 2, D]
        x = x + self.pos_embedding  # Add positional encoding
        attn_out, attn_weights  = self.attn(x, x, x)           # self-attention: [B, 2, D]
        x = self.norm1(x + self.dropout(attn_out)) # residual + norm

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))  # another residual + norm

        x = x.flatten(start_dim=1)  # [B, 2*D]
        out = self.out_proj(x)      # [B, 1]
        return out

class TransformerNetLite(nn.Module):
    def __init__(self, dim=256, dropout=0.3):
        super(TransformerNetLite, self).__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=1, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)

        self.out_proj = nn.Sequential(
            nn.Linear(dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):  # x: [B, 2, 256]
        x = x + self.pos_embedding  # 加上位置编码
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        x = x.flatten(start_dim=1)  # [B, 2*256]
        out = self.out_proj(x).squeeze(-1)  # [B]
        return out, attn_weights  # 如果不需要 attention heatmap，可返回 out 即可

class SCTransformer(nn.Module):
    def __init__(self, dim=256, depth=4, heads=8, ff_hidden=1024, dropout=0.1):
        super(SCTransformer, self).__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))  # learnable positional encoding
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=ff_hidden,
                dropout=dropout,
                batch_first=True,
                activation='gelu'
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        self.out_proj = nn.Sequential(
            nn.Linear(2 * dim, 256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):  # x: [B, 2, D]
        x = x + self.pos_embedding  # Add position
        for layer in self.layers:
            x = layer(x)  # shape stays [B, 2, D]
        x = self.norm(x)

        # Flatten and project
        x = x.flatten(start_dim=1)  # [B, 2*D]
        out = self.out_proj(x).squeeze(-1)  # [B]
        return out

class TransformerNet3(nn.Module):
    def __init__(self, dim=256, heads=4, ff_hidden=512, dropout=0.3):
        super(TransformerNet3, self).__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))  # [1, 2, D]
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=ff_hidden,
                                                        dropout=dropout, batch_first=True, activation='gelu')
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2 * dim, 256)
        self.norm1 = nn.LayerNorm(256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(dropout)

        self.linear2 = nn.Linear(256, 1)  # Output layer

        self.act = nn.GELU()

    def forward(self, x):  # x: [B, 2, D]
        x = x + self.pos_embedding  # 加位置编码

        out = self.transformer_encoder(x)  # 多层多头注意力
        out = self.flatten(out)            # [B, 2*D]
        out = self.linear1(out)            # [B, 256]
        out = self.dropout1(out)
        out = self.bn1(out)
        out = self.norm1(out)
        out = self.act(out)
        out = self.linear2(out).squeeze(-1)  # [B]
        return out

class TransformerNet4(nn.Module):
    def __init__(self, dim=256, heads=4, ff_hidden=None, dropout=0.3,
                 num_layers_encoder=3, num_layers_decoder=1):
        super(TransformerNet4, self).__init__()

        if ff_hidden is None:
            ff_hidden = 4 * dim  # default to 1024

        # learnable position encoding
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2, dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # encoder: multi-layer Transformer
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff_hidden,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers_encoder)

        # decoder: for TF → target attention
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff_hidden,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=num_layers_decoder)

        # projection head
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(2 * dim, 256)
        self.norm1 = nn.LayerNorm(256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(256, 1)

    def forward(self, x):  # x: [B, 2, D]
        B = x.size(0)
        x = x + self.pos_embedding  # position encoding

        memory = self.encoder(x)  # [B, 2, D]
        query = x[:, 1:].clone()  # [B, 1, D]
        source = memory           # [B, 2, D]

        out = self.decoder(tgt=query, memory=source)  # [B, 1, D]
        attn_out = out.view(B, -1)                    # [B, D]

        tf_encoded = memory[:, 0, :]                  # [B, D]
        combined = torch.cat([attn_out, tf_encoded], dim=1)  # [B, 2*D]

        out = self.linear1(combined)
        out = self.dropout1(out)
        out = self.bn1(out)
        out = self.norm1(out)
        out = self.act(out)
        score = self.linear2(out).squeeze(-1)  # [B]

        return score

class LinearNet2(nn.Module):
    def __init__(self, emb_dim=256):
        super(LinearNet2, self).__init__()
        self.ac = nn.GELU()
        d_model=emb_dim
        num_head=4
        num_layers=2

        self.dropout1=torch.nn.Dropout(0.5)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=4, batch_first=True, activation='gelu', norm_first=True)

        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=emb_dim, nhead=4, batch_first=True, activation='gelu', norm_first=True)

        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.transformer_decoder =   nn.TransformerDecoder(self.decoder_layer, num_layers=1)
        self.position_embedding = nn.Embedding(2, emb_dim)

        self.flatten = nn.Flatten()
        self.linear256 = nn.Linear(512, 256)
        self.layernorm256 = nn.LayerNorm(256)
        self.batchnorm256 = nn.BatchNorm1d(256)

        self.linear2 = nn.Linear(256, 1)


        self.linear512 = nn.Linear(1024, 512)
        self.layernorm512  = nn.LayerNorm(512)
        self.batchnorm512  = nn.BatchNorm1d(512)
        self.linear3 = nn.Linear(512, 1)


        self.actf = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        #self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):

        x = self.dropout1(x)

        pos_ids = torch.arange(x.size(1), device=x.device).unsqueeze(0).expand(x.size(0), -1)
        x = x + self.position_embedding(pos_ids)
        out = self.transformer_encoder(x)
        out = self.transformer_decoder(x,out)

        out = self.flatten(out)

        out = self.linear256(out)

        out = self.dropout(out)
        out = self.batchnorm256(out)
        out = self.ac(out)
        x = self.linear2(out)

        return x


class ModifiedLinearNet(nn.Module):
    def __init__(self, emb_dim=256):
        super(ModifiedLinearNet, self).__init__()
        self.ac = nn.GELU()
        self.d_model = emb_dim
        num_head = 4
        num_layers = 2

        self.dropout1 = torch.nn.Dropout(0.5)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=num_head, batch_first=True)
        self.decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model, nhead=4, dim_feedforward=emb_dim,
                                                        dropout=0.5)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.transformer_decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=1)
        self.position_embedding = nn.Embedding(2, emb_dim)

        # 特征提取层（中间层）
        self.feature_extractor = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.3)
        )

        # 分类头
        self.classifier = nn.Linear(256, 1)

    def forward(self, x):
        # 获取特征
        features = self.extract_features(x)

        # 分类输出
        output = self.classifier(features)

        return features, output.squeeze(-1)

    def extract_features(self, x):
        """提取中间特征，用于对比学习"""
        x = self.dropout1(x)
        out = self.transformer_encoder(x)
        out = self.transformer_decoder(x, out)
        out = torch.flatten(out, start_dim=1)

        # 特征提取层（不包含分类头）
        return self.feature_extractor(out)


class CustomMultiheadAttention(nn.MultiheadAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attn_weights = None  # 用于存储注意力权重

    def forward(self, query, key, value, **kwargs):
        # 调用父类forward，获取输出和注意力权重
        output, attn_weights = super().forward(query, key, value, **kwargs)
        self.attn_weights = attn_weights  # 保存权重
        return output


# 自定义TransformerEncoderLayer，使用我们的注意力层
class CustomTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, batch_first=True):
        super().__init__(d_model, nhead, dim_feedforward, dropout, batch_first=batch_first)
        # 替换原有的自注意力层为我们的自定义版本
        self.self_attn = CustomMultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)

    # 添加ffn方法，对应前馈网络部分
    def ffn(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class DualHeadTransformer1(nn.Module):
    def __init__(self, emb_dim=256, proj_dim=64, nhead=8, num_layers=3, dropout=0.5):
        super().__init__()
        # 组件
        self.dropout1 = nn.Dropout(dropout)

        # 使用自定义的编码器层；要求 batch_first=True
        self.encoder_layer = CustomTransformerEncoderLayer(
            d_model=emb_dim,
            nhead=nhead,
            dim_feedforward=1024,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)

        # 注意力缓存（最后一层，shape: [B, num_heads, 2, 2]）
        self.attention_weights = None
        # 如果你想保留每一层，可启用下面这个
        self.all_layer_attn = None  # list length=num_layers, each [B, H, 2, 2]

        # 基因特征转换层
        self.feature_transformer = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256)
        )

        # 分类头（基因对级别预测）
        self.class_head = nn.Sequential(
            nn.Linear(512, 256),  # 2 * 256
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

        # 对比学习头（基因级别特征）
        self.contrast_head = nn.Sequential(
            nn.Linear(256, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim)
        )

    @staticmethod
    def _apply_ffn(layer, x):
        """
        兼容不同实现的 FFN：
        - 若自定义层提供 layer.ffn(x)，直接用
        - 否则，使用标准 TransformerEncoderLayer 的线性/激活/丢弃
        """
        if hasattr(layer, "ffn"):
            return layer.ffn(x)
        # 典型 PyTorch TransformerEncoderLayer 路径
        if all(hasattr(layer, n) for n in ["linear1", "linear2", "activation"]):
            if hasattr(layer, "dropout"):
                return layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
            # 某些实现把 dropout 拆分为 dropout1/dropout2
            if hasattr(layer, "dropout1") and hasattr(layer, "dropout2"):
                return layer.linear2(layer.dropout2(layer.activation(layer.linear1(x))))
            # 兜底：无 dropout
            return layer.linear2(layer.activation(layer.linear1(x)))
        raise AttributeError(
            "CustomTransformerEncoderLayer 需要提供 ffn(x)，或者包含 linear1/activation/(dropout)/linear2 这几个组件。"
        )

    def forward(self, x, return_attention=False, return_all_layers=False):
        """
        x: [B, 2, emb_dim]  —— 一个样本是一个基因对（seq_len=2）
        返回：
          class_logits: [B]
          contrast_features: [B, 2, proj_dim]
          （可选）attention:
              - 若 return_all_layers=True: list，长度=num_layers，元素形状 [B, H, 2, 2]
              - 否则：最后一层注意力，形状 [B, H, 2, 2]
        """
        # 基本检查
        assert x.dim() == 3 and x.size(1) == 2, f"x 应为 [B,2,emb_dim]，当前形状 {tuple(x.shape)}"
        x = self.dropout1(x)  # [B, 2, emb_dim]
        out = x

        # 手动跑每一层，边跑边记录注意力（保证前向只执行一次）
        all_attn_weights = []
        for layer in self.transformer.layers:
            # MultiheadAttention：返回 (attn_output, attn_output_weights)
            # 需要指定 average_attn_weights=False 才能得到每个 head
            result = layer.self_attn(
                out, out, out,
                need_weights=True,
                average_attn_weights=False
            )
            attn_out, attn_w, *_ = result  # 忽略第三个返回值（通常是 attention_mask）

            # 残差 + Norm
            out = layer.norm1(out + self.dropout1(attn_out))

            # FFN 段 + 残差 + Norm
            ffn_out = self._apply_ffn(layer, out)  # [B, 2, emb_dim]
            out = layer.norm2(out + ffn_out)

            all_attn_weights.append(attn_w)

        # 缓存注意力（最后一层）
        self.attention_weights = all_attn_weights[-1]  # [B, H, 2, 2]
        self.all_layer_attn = all_attn_weights         # list of length L

        features = out  # [B, 2, emb_dim]

        # 拆出 TF 与 target 两个 token 的特征
        tf_features = features[:, 0, :]      # [B, emb_dim]
        target_features = features[:, 1, :]  # [B, emb_dim]

        # 特征转换
        tf_transformed = self.feature_transformer(tf_features)         # [B, 256]
        target_transformed = self.feature_transformer(target_features)  # [B, 256]

        # 1) 基因对分类
        pair_features = torch.cat([tf_transformed, target_transformed], dim=-1)  # [B, 512]
        class_logits = self.class_head(pair_features).squeeze(-1)                # [B]

        # 2) 对比学习投影（基因级）
        tf_contrast = self.contrast_head(tf_transformed)           # [B, proj_dim]
        target_contrast = self.contrast_head(target_transformed)   # [B, proj_dim]
        contrast_features = torch.stack([tf_contrast, target_contrast], dim=1)  # [B, 2, proj_dim]

        if return_attention:
            if return_all_layers:
                return class_logits, contrast_features, all_attn_weights  # list of [B,H,2,2]
            return class_logits, contrast_features, self.attention_weights  # [B,H,2,2]
        return class_logits, contrast_features

    # —— 辅助：直接拿到画图所需的 2x2 矩阵（避免维度错误） ——
    def get_attention_for_plot(self, batch_idx=0, head_idx=0, from_layer="last", average_heads=False):
        """
        返回一个 2x2 的注意力矩阵（torch.Tensor，CPU，无梯度），用于可视化。
        from_layer: "last" 或 整数层索引（0-based）
        average_heads=True 时返回按 head 求平均的 2x2。
        """
        if from_layer == "last":
            attn = self.attention_weights  # [B, H, 2, 2]
        else:
            # 指定某一层
            if isinstance(from_layer, int):
                if not self.all_layer_attn:
                    raise ValueError("尚未缓存多层注意力，请先前向一次并设置 return_attention=True。")
                if from_layer < 0 or from_layer >= len(self.all_layer_attn):
                    raise IndexError(f"from_layer={from_layer} 越界（共有 {len(self.all_layer_attn)} 层）。")
                attn = self.all_layer_attn[from_layer]  # [B, H, 2, 2]
            else:
                raise ValueError('from_layer 只能为 "last" 或 int')

        if attn is None:
            raise ValueError("attention_weights 为空，请先运行一次 forward(..., return_attention=True)。")

        if attn.dim() == 3:  # [B, 2, 2]（万一外部改动导致平均过 heads）
            return attn[batch_idx].detach().cpu()

        if attn.dim() != 4:
            raise ValueError(f"期望注意力形状为 [B,H,2,2]，当前为 {tuple(attn.shape)}")

        # [B, H, 2, 2]
        if average_heads:
            mat = attn[batch_idx].mean(dim=0)  # [H,2,2] -> [2,2]
            return mat.detach().cpu()
        else:
            return attn[batch_idx, head_idx].detach().cpu()  # [2,2]



class DualHeadTransformer(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        # Transformer 特征提取主干
        self.dropout1 = nn.Dropout(0.6)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=1,  # 增加注意力头数以更好捕获基因对关系
            dim_feedforward=512,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=1)

        # 基因特征转换层
        self.feature_transformer = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256)
        )

        # 分类头（基因对级别预测）
        self.class_head = nn.Sequential(
            nn.Linear(512, 256),  # 拼接后维度为2 * 256
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )


        self.flatten_transformer = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.flat_class_head = nn.Linear(256, 1)

    def forward(self, x):
        # x: [B, 2, emb_dim]
        x = self.dropout1(x)
        features = self.transformer(x)  # [B, 2, emb_dim]

        # -----------------------------
        # 路线一：和你原来一样，两个 token 分别处理再 concat
        tf_feat = features[:, 0, :]  # [B, 256]
        target_feat = features[:, 1, :]
        tf_trans = self.feature_transformer(tf_feat)
        target_trans = self.feature_transformer(target_feat)
        pair_feat = torch.cat([tf_trans, target_trans], dim=-1)  # [B, 512]
        class_logits = self.class_head(pair_feat).squeeze(-1)  # [B]

        # -----------------------------
        # 路线二：flatten 后直接分类，仿照 LinearNet
        flat_feat = features.reshape(features.shape[0], -1)  # [B, 512]
        flat_feat = self.flatten_transformer(flat_feat)  # 重用 feature_transformer
        flat_logits = self.flat_class_head(flat_feat).squeeze(-1)

        # -----------------------------
        # 你可以选择 return 二选一：
        # return flat_logits           # 测试 flatten 效果
        # return class_logits          # 测试原始方式
        # 或者融合：
        return 0.1 * class_logits + 0.9 * flat_logits

class DualHeadTransformerfake(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        # 线性层替换注意力模块
        self.linear_feature_extractor = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.GELU(),
            nn.Dropout(0.6),
            nn.LayerNorm(512),
            nn.Linear(512, emb_dim)  # 保持输出维度不变
        )

        # 基因特征转换层（保持不变）
        self.feature_transformer = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256)
        )

        # 分类头（基因对级别预测）
        self.class_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

        # 展平路径处理层
        self.flatten_transformer = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.flat_class_head = nn.Linear(256, 1)

    def forward(self, x):
        # 直接使用线性层处理特征，移除自注意力
        transformed_features = []
        for i in range(x.size(1)):
            # 独立处理每个基因的特征 [B, emb_dim]
            gene_feat = self.linear_feature_extractor(x[:, i, :])
            transformed_features.append(gene_feat)

        # 重组为特征张量 [B, 2, emb_dim]
        features = torch.stack(transformed_features, dim=1)

        # -----------------------------
        # 路径一：分别处理两个基因特征
        tf_feat = features[:, 0, :]  # [B, emb_dim]
        target_feat = features[:, 1, :]
        tf_trans = self.feature_transformer(tf_feat)  # [B, 256]
        target_trans = self.feature_transformer(target_feat)
        pair_feat = torch.cat([tf_trans, target_trans], dim=-1)  # [B, 512]
        class_logits = self.class_head(pair_feat).squeeze(-1)  # [B]

        # -----------------------------
        # 路径二：特征展平处理
        flat_feat = features.reshape(features.shape[0], -1)  # [B, 512]
        flat_feat = self.flatten_transformer(flat_feat)
        flat_logits = self.flat_class_head(flat_feat).squeeze(-1)

        # 维持原融合逻辑
        return 0.5 * class_logits + 0.5 * flat_logits

