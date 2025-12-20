import torch as th
import torch.nn as nn
import torch.nn.functional as F
import dgl

class GWNNConv(nn.Module):
    """
    Graph Wavelet Neural Network Convolution
    """
    def __init__(self, in_feats, out_feats, scales=[1,2,3], dropout=0.0):
        super(GWNNConv, self).__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.scales = scales
        self.dropout = nn.Dropout(dropout)
        # Weight matrix for each wavelet scale
        self.weights = nn.ParameterDict({
            str(s): nn.Parameter(th.Tensor(in_feats, out_feats))
            for s in scales
        })
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize weight parameters
        """
        for w in self.weights.values():
            nn.init.xavier_uniform_(w)

    def compute_wavelet_op(self, graph, scale):
        """
        Compute the graph wavelet operator exp(-scale * L)
        where L is the normalized Laplacian.
        """
        # Obtain dense adjacency matrix
        adj = graph.adj(scipy_fmt='csr').to_dense().to(graph.device)
        # Degree vector
        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        D_inv_sqrt = th.diag(deg_inv_sqrt)
        # Normalized Laplacian L = I - D^{-1/2} A D^{-1/2}
        I = th.eye(adj.size(0), device=adj.device)
        L = I - D_inv_sqrt @ adj @ D_inv_sqrt
        # Wavelet operator g_s(L) = exp(-scale * L)
        return th.matrix_exp(-scale * L)

    def forward(self, graph, feat):
        """
        Forward pass for GWNN
        :param graph: DGLGraph
        :param feat: Tensor of shape [N, in_feats]
        :return: Tensor of shape [N, out_feats]
        """
        outputs = []
        for s in self.scales:
            W = self.weights[str(s)]
            wavelet_op = self.compute_wavelet_op(graph, s)
            x = wavelet_op @ feat
            outputs.append(x @ W)
        h = sum(outputs)
        return self.dropout(F.relu(h))
