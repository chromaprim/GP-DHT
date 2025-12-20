# HCGA.py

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


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        """
        Contrastive loss function
        :param output1: embeddings of the first input
        :param output2: embeddings of the second input
        :param label: 1 for similar, 0 for dissimilar
        :return: loss value
        """
        euclidean_distance = F.pairwise_distance(output1, output2, p=2)
        loss = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +
            (label) * torch.pow(F.relu(self.margin - euclidean_distance), 2)
        )
        return loss


class HGATLinkConv(nn.Module):
    def __init__(
            self,
            in_feats,
            k_feats,
            out_feats,
            heads,
            d_k,
            weight=True,
            weight_k=True,
            relation_att=True,
            device=None,
            dropout_rate=0.0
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
        if self.weight_k is not None:
            nn.init.xavier_uniform_(self.weight_k)

    def forward(self, graph, feat, weight=None, weight_k=None):
        """
        :param graph: a DGLHeteroGraph
        :param feat: node features for src type of this convolution
        :param weight: optional external weight for feat → out_feats
        :param weight_k: optional external weight for k_feats → out_feats
        """
        with graph.local_scope():
            if isinstance(feat, tuple):
                feat, _ = feat

            cj = graph.srcdata["cj"]  # shape: (num_src_nodes, out_feats) or mask
            ci = graph.dstdata["ci"]  # shape: (num_dst_nodes, out_feats) or mask

            if self.device is not None:
                cj = cj.to(self.device)
                ci = ci.to(self.device)

            if weight is not None:
                if self.weight is not None:
                    raise dgl.DGLError(
                        "External weight provided but module has its own weight. "
                        "Please create module with weight=False."
                    )
            else:
                weight = self.weight
                weight_k = self.weight_k

            res = feat
            if weight is not None:
                # feat: (N_src, in_feats) @ (in_feats, out_feats) → (N_src, out_feats)
                feat = dot_or_identity(feat, weight, self.device)
                # weight_k: (N_src, in_feats) @ (in_feats, out_feats) → (N_src, out_feats)
                weight_k = dot_or_identity(res, weight_k, self.device)

            # Attention mechanism
            # weight_k * ci  → elementwise, then reshape into (num_dst_nodes, n_heads, d_k)
            q_mat = (weight_k * ci).view(-1, self.n_heads, self.d_k)
            k_mat = q_mat
            q_mat_norm = F.normalize(q_mat, p=2.0, dim=-1)
            k_mat_norm = F.normalize(k_mat, p=2.0, dim=-1)
            alpha = torch.abs(k_mat_norm * q_mat_norm).view(k_mat_norm.size(0), -1)  # (num_dst_nodes, out_feats)
            Tau = 0.25

            # Message passing: feat * dropout(cj) then ReLU
            feat = F.relu(feat * self.dropout(cj))  # (num_src_nodes, out_feats)
            graph.srcdata["h"] = feat

            # Aggregation: max pooling
            graph.update_all(fn.copy_u(u="h", out="m"), fn.max(msg="m", out="h"))
            rst = graph.dstdata["h"]  # (num_dst_nodes, out_feats)

            attn = F.softmax(alpha / Tau, dim=1)  # (num_dst_nodes, out_feats)
            out = rst * attn  # elementwise

        return out


class DGLLayer(nn.Module):
    def __init__(
            self,
            rating_vals,      # list of discrete rating values (possible_rating_values)
            gene_in_units,    # gene node input feature dim
            cell_in_units,    # cell node input feature dim
            msg_units,        # total message dimension before splitting
            out_units,        # output feature dimension for each node
            dropout_rate=0.0,
            device=None,
    ):
        super(DGLLayer, self).__init__()
        self.rating_vals = rating_vals
        self.device = device

        # The final linear layers: from concatenated message dim (msg_units) → out_units
        self.ufc = nn.Linear(msg_units, out_units)
        self.ifc = nn.Linear(msg_units, out_units)

        # Ensure we can evenly split msg_units across all rating types
        assert msg_units % len(rating_vals) == 0
        inner_units = msg_units // len(rating_vals)

        self.dropout = nn.Dropout(dropout_rate)
        self.W_r = nn.ParameterDict()
        self.W_k = nn.ParameterDict()

        subConv = {}
        for rating in rating_vals:
            origin_rating = rating
            rating_name = to_etype_name(rating)
            rev_rating = "rev-%s" % rating_name
            heads = 4
            d_k = inner_units // heads

            # Create a forward HGATLinkConv for gene→cell edges of this rating
            subConv[rating_name] = HGATLinkConv(
                in_feats=gene_in_units,
                k_feats=cell_in_units,
                out_feats=inner_units,
                heads=heads,
                d_k=d_k,
                weight=True,
                weight_k=True,
                relation_att=True,
                device=device,
                dropout_rate=dropout_rate,
            )

            # Create a reverse HGATLinkConv for cell→gene edges of this rating
            subConv[rev_rating] = HGATLinkConv(
                in_feats=cell_in_units,
                k_feats=gene_in_units,
                out_feats=inner_units,
                heads=heads,
                d_k=d_k,
                weight=True,
                weight_k=True,
                relation_att=True,
                device=device,
                dropout_rate=dropout_rate,
            )

            # Initialize optional parameter placeholders in W_r, W_k if needed
            # (Currently not used, but placeholders kept for future extension)
            self.W_r[rating_name] = None
            self.W_r[rev_rating] = None
            self.W_k[rating_name] = None
            self.W_k[rev_rating] = None

        # HeteroGraphConv with 'stack' aggregation: concat each relation’s output along feature-dim
        self.conv = dglnn.HeteroGraphConv(subConv, aggregate='stack')

        self.agg_act = nn.ReLU()
        self.out_act = lambda x: x

        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, graph, ufeat=None, ifeat=None):
        """
        :param graph: DGL HeteroGraph containing node types "gene" and "cell", edge types for each rating and rev-rating
        :param ufeat: Tensor of shape (num_gene_nodes, gene_in_units)
        :param ifeat: Tensor of shape (num_cell_nodes, cell_in_units)
        :return: (ufeat_out, ifeat_out)
        """
        in_feats = {"gene": ufeat, "cell": ifeat}

        # Prepare mod_args if external weights are to be passed; here we pass None
        mod_args = {}
        for rating in self.rating_vals:
            rating_name = to_etype_name(rating)
            rev_rating = "rev-%s" % rating_name
            mod_args[rating_name] = (self.W_r[rating_name],)
            mod_args[rev_rating] = (self.W_r[rev_rating],)

        # Apply HeteroGraphConv: returns dict {"gene": Tensor, "cell": Tensor}
        out_feats = self.conv(graph, in_feats, mod_args=mod_args)
        ufeat_h = out_feats["gene"]  # shape: (num_gene_nodes, inner_units * len(rating_vals))
        ifeat_h = out_feats["cell"]  # shape: (num_cell_nodes, inner_units * len(rating_vals))

        # Reshape: out_feats["gene"] came from 'stack', so its shape is (N_gene, msg_units)
        ufeat = ufeat_h.view(ufeat_h.shape[0], -1)
        ifeat = ifeat_h.view(ifeat_h.shape[0], -1)

        # Activation, dropout, and final linear
        ufeat = self.agg_act(ufeat)
        ifeat = self.agg_act(ifeat)
        ufeat = self.dropout(ufeat)
        ifeat = self.dropout(ifeat)
        ufeat = self.ufc(ufeat)    # → (num_gene_nodes, out_units)
        ifeat = self.ifc(ifeat)    # → (num_cell_nodes, out_units)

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
        """
        :param graph: DGL HeteroGraph with node types "gene" and "cell"
        :param ufeat: Tensor of shape (num_gene_nodes, out_units)
        :param ifeat: Tensor of shape (num_cell_nodes, out_units)
        :return: edge scores Tensor of shape (num_edges_total,)
        """
        with graph.local_scope():
            ufeat = self.dropout(ufeat)
            ifeat = self.dropout(ifeat)
            graph.nodes["cell"].data["h"] = ifeat
            graph.nodes["gene"].data["h"] = ufeat
            graph.apply_edges(fn.u_dot_v("h", "h", "sr"))
            return graph.edata["sr"]


def dot_or_identity(A, B, device=None):
    """
    If A is None, return B.
    If A is a 1D index tensor, index into B.
    Otherwise, perform A @ B.
    """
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

        d_model = emb_dim
        num_head = 4
        num_layers = 2

        self.dropout1 = torch.nn.Dropout(0.5)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_head, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, num_layers=num_layers
        )
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=emb_dim, dropout=0.5
        )
        self.transformer_decoder = nn.TransformerDecoder(
            self.decoder_layer, num_layers=1
        )
        self.position_embedding = nn.Embedding(2, emb_dim)
        self.flatten = nn.Flatten()
        self.linear256 = nn.Linear(512, 256)
        self.layernorm256 = nn.LayerNorm(256)
        self.batchnorm256 = nn.BatchNorm1d(256)

        self.linear2 = nn.Linear(256, 1)

        self.linear512 = nn.Linear(1024, 512)
        self.layernorm512 = nn.LayerNorm(512)
        self.batchnorm512 = nn.BatchNorm1d(512)
        self.linear3 = nn.Linear(512, 1)

        self.actf = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        x = self.dropout1(x)
        out = self.transformer_encoder(x)
        out = self.transformer_decoder(x, out)
        out = self.flatten(out)
        out = self.linear256(out)
        out = self.dropout(out)
        out = self.batchnorm256(out)
        out = self.ac(out)
        x = self.linear2(out)
        return x
