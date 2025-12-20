import argparse
import os
import random
import string
import time
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import ScRNASeqData
from HCGA import DGLLayer, Decoder
from utils import MetricLogger

class Net(nn.Module):
    def __init__(self, args):
        super(Net, self).__init__()
        self.encoder = DGLLayer(
            args.class_item,
            args.src_num,
            args.dst_num,
            args.gcn_all,
            args.d_gcn,
            args.gcn_dropout,
            device=args.device,
        )
        self.decoder = Decoder(dropout_rate=args.gcn_dropout)

    def forward(self, enc_graph, dec_graph, ufeat, ifeat, cont_mat=None):
        """
        Args:
            enc_graph: DGLGraph for encoder
            dec_graph: DGLGraph for decoder
            ufeat: gene features, shape=(N, src_num)
            ifeat: cell features, shape=(M, dst_num)
            cont_mat: torch.Tensor (N, M) continuous matrix for contrastive labeling; if None, skip contrastive loss
        Returns:
            If cont_mat is provided:
                pred_ratings: Tensor, shape=(#edges,)
                gene_out: Tensor, shape=(N, D)
                cell_out: Tensor, shape=(M, D)
                contrastive_loss: scalar Tensor
            Else:
                pred_ratings, gene_out, cell_out
        """
        gene_out, cell_out = self.encoder(enc_graph, ufeat, ifeat)
        pred_ratings = self.decoder(dec_graph, gene_out, cell_out).squeeze()
        # print("cont_mat:",cont_mat)
        if cont_mat is not None:
            contrastive_loss = self.compute_contrastive_loss(gene_out, cell_out, cont_mat)
            return pred_ratings, gene_out, cell_out, contrastive_loss
        else:
            return pred_ratings, gene_out, cell_out

    def build_contrastive_pairs_from_matrix(self, cont_mat, gene_out, cell_out, ratio=1.0):
        """
        Given a continuous matrix cont_mat (shape=(N, M)), gene_out (N, D), cell_out (M, D),
        produce pairs and binary labels for contrastive loss.

        Args:
            cont_mat: Tensor (N, M), cont_mat[i,j]==0 means ignore; nonzero means a similarity value
            gene_out: Tensor (N, D)
            cell_out: Tensor (M, D)
            ratio: float, threshold = mean(nonzero cont_mat) * ratio
        Returns:
            gene_pairs: Tensor (P, D)
            cell_pairs: Tensor (P, D)
            labels: Tensor (P,) with values 0.0 or 1.0
        """
        # 1. find all nonzero entries
        nonzero_idxs = torch.nonzero(cont_mat != 0, as_tuple=False)  # (P, 2)
        if nonzero_idxs.numel() == 0:
            raise ValueError("cont_mat has no nonzero entries; cannot build contrastive pairs.")

        # 2. gather those values
        values = cont_mat[nonzero_idxs[:, 0], nonzero_idxs[:, 1]]  # (P,)
        mean_nonzero = values.mean()
        thresh = mean_nonzero * ratio

        # 3. binary labels: 1 if value >= thresh, else 0
        labels = (values >= thresh).float()  # (P,)

        # 4. split indices
        i_idx = nonzero_idxs[:, 0]  # (P,)
        j_idx = nonzero_idxs[:, 1]  # (P,)

        # 5. optionally move to same device
        device = cont_mat.device
        i_idx = i_idx.to(device)
        j_idx = j_idx.to(device)
        labels = labels.to(device)

        # 6. index into embeddings
        gene_pairs = gene_out[i_idx]   # (P, D)
        cell_pairs = cell_out[j_idx]   # (P, D)

        return gene_pairs, cell_pairs, labels

    def compute_contrastive_loss(self, gene_out, cell_out, cont_mat):
        """
        Build pairs+labels, then compute contrastive loss:
        loss = mean((1-label)*dist^2 + label * relu(margin - dist)^2)
        """
        gene_pairs, cell_pairs, labels = self.build_contrastive_pairs_from_matrix(
            cont_mat, gene_out, cell_out, ratio=1.0
        )
        euclid = F.pairwise_distance(gene_pairs, cell_pairs, p=2)  # (P,)
        margin = 1.0
        loss = torch.mean(
            (1.0 - labels) * euclid.pow(2)
            + labels * torch.relu(margin - euclid).pow(2)
        )
        return loss


def train(args):
    print(args)

    # Load dataset
    dataset = ScRNASeqData(
        args.data_name,
        args.device,
        path=args.data_path,
        rank_all=args.class_rating,
    )
    print("Loading data finished ...\n")
    args.src_num = dataset.gene_feature_shape[1]
    args.dst_num = dataset.cell_feature_shape[1]
    args.class_item = dataset.possible_rating_values
    print("src_num: ", args.src_num)
    print("dst_num: ", args.dst_num)
    print("class_item: ", args.class_item)

    # Build network
    net = Net(args).to(args.device)

    # Optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=args.train_lr)

    # Prepare MSELoss
    mse_loss_fn = nn.MSELoss()

    # === 关键改动: 保证 train_gt_ratings 与 pred_ratings 对齐 ===
    # 从解码图获取边 (gene, cell)，并从连续矩阵里取对应真值
    u, v = dataset.train_dec_graph.edges(etype="rate")
    train_gt_ratings = dataset.new_data[u, v].float().to(args.device)

    # Continuous matrix for contrastive loss
    cont_mat = dataset.new_data.to(args.device)  # shape=(N, M)

    # Logger for loss
    train_loss_logger = MetricLogger(
        ["iter", "mse_loss", "contrastive_loss"],
        ["%d", "%.4f", "%.4f"],
        os.path.join(args.save_dir, f"train_loss{args.save_id}.csv"),
    )

    best_train_mse = float("inf")
    best_iter = -1

    # Move graphs to device
    dataset.train_enc_graph = dataset.train_enc_graph.int().to(args.device)
    dataset.train_dec_graph = dataset.train_dec_graph.int().to(args.device)

    print("Start training ...")
    dur = []
    start_time = time.time()

    # Use tqdm for a progress bar
    for iter_idx in tqdm(range(1, args.train_max_iter + 1), desc="Training", unit="iter"):
        if iter_idx > 3:
            t0 = time.time()
        net.train()

        # Forward pass: get predictions + contrastive loss
        pred_ratings, gene_out, cell_out, contrastive_loss = net(
            dataset.train_enc_graph,
            dataset.train_dec_graph,
            dataset.gene_feature,
            dataset.cell_feature,
            cont_mat,  # continuous matrix for contrastive labels
        )

        pred_ratings = pred_ratings.squeeze()  # shape = (#edges,)

        # === 关键检查: 确认长度对齐 ===
        assert pred_ratings.shape == train_gt_ratings.shape, \
            f"Mismatch: pred {pred_ratings.shape}, gt {train_gt_ratings.shape}"

        # Compute MSE loss
        mse = mse_loss_fn(pred_ratings, train_gt_ratings)

        # Total loss
        total_loss = mse + contrastive_loss * args.loss_ratio

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if iter_idx > 3:
            dur.append(time.time() - t0)

        # Logging every train_log_interval iterations
        if iter_idx == 1 or iter_idx % args.train_log_interval == 0:
            train_loss_logger.log(
                iter=iter_idx,
                mse_loss=mse.item(),
                contrastive_loss=contrastive_loss.item(),
            )
            avg_time = np.average(dur) if len(dur) > 0 else 0.0
            logging_str = (
                f"Iter={iter_idx}, mse_loss={mse.item():.4f}, "
                f"contrastive_loss={contrastive_loss.item():.4f}, time={avg_time:.4f}"
            )
            tqdm.write(logging_str)

            if mse.item() < best_train_mse:
                best_iter = iter_idx
                best_train_mse = mse.item()
                if args.is_save:
                    torch.save(net.state_dict(), args.emb_path + "best_train_model.pth")
                # Save gene embeddings for best iteration
                np.save(
                    args.emb_path + "gene_embedding.npy",
                    gene_out.cpu().detach().numpy(),
                )

    print(f"Best Iter Idx={best_iter}, Best MSE={best_train_mse:.4f}")
    print("Cost Time: ", time.time() - start_time)
    train_loss_logger.close()



def config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument(
        "--device",
        default="0",
        type=int,
        help="Running device. E.g `--device 0`, if using cpu, set `--device -1`",
    )
    parser.add_argument("--save_dir", type=str, help="The saving directory")
    parser.add_argument("--save_id", type=int, help="The saving log id")
    parser.add_argument(
        "--data_name",
        default="mHSC-E",
        type=str,
        help="The dataset name: mHSC_E, mHSC_GM, mHSC_L, timeData/hesc1...",
    )
    parser.add_argument(
        "--data_path",
        default="../dataset/mHSC-E/TFs+500/BL--ExpressionData.csv",
        type=str,
    )
    parser.add_argument("--is_save", default=False, action="store_true", help="Save the model")
    parser.add_argument(
        "--loss_ratio",
        type = float,
        default=0.5
    )
    parser.add_argument("--gcn_dropout", type=float, default=0.1)
    parser.add_argument("--gcn_all", type=int, default=3840)
    parser.add_argument("--d_gcn", type=int, default=256)

    parser.add_argument("--train_max_iter", type=int, default=20000)
    parser.add_argument("--train_log_interval", type=int, default=100)
    parser.add_argument("--train_lr", type=float, default=0.01)

    parser.add_argument("--class_rating", type=int, default=15)

    args = parser.parse_args()
    args.device = (
        "cuda:0"
    )

    if args.save_dir is None:
        args.save_dir = (
            args.data_name
            + "_"
            + "".join(random.choices(string.ascii_uppercase + string.digits, k=2))
        )
    if args.save_id is None:
        args.save_id = np.random.randint(20)
    args.save_dir = os.path.join("log", args.save_dir)
    if not os.path.isdir(args.save_dir):
        os.makedirs(args.save_dir)

    return args


if __name__ == "__main__":
    args = config()
    path = "./embeddingspool/" + args.data_name + "2/"
    args.emb_path = path
    if not os.path.exists(path):
        os.makedirs(path)

    logging.basicConfig(filename=path + "HGATLink_train.log", level=logging.INFO)
    for k, v in vars(args).items():
        logging.info(f"{k}: {v}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train(args)

'''
import argparse
import os
import random
import string
import time
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import ScRNASeqData
from HCGA import DGLLayer, Decoder
from utils import MetricLogger, effective_rank


class Net(nn.Module):
    def __init__(self, args):
        super(Net, self).__init__()
        self.encoder = DGLLayer(
            args.class_item,
            args.src_num,
            args.dst_num,
            args.gcn_all,
            args.d_gcn,
            args.gcn_dropout,
            device=args.device,
        )
        self.decoder = Decoder(dropout_rate=args.gcn_dropout)

    def forward(self, enc_graph, dec_graph, ufeat, ifeat, cont_mat=None):
        """
        Args:
            enc_graph: DGLGraph for encoder
            dec_graph: DGLGraph for decoder
            ufeat: gene features, shape=(N, src_num)
            ifeat: cell features, shape=(M, dst_num)
            cont_mat: torch.Tensor (N, M) continuous matrix for contrastive labeling; if None, skip contrastive loss
        Returns:
            If cont_mat is provided:
                pred_ratings: Tensor, shape=(#edges,)
                gene_out: Tensor, shape=(N, D)
                cell_out: Tensor, shape=(M, D)
                contrastive_loss: scalar Tensor
            Else:
                pred_ratings, gene_out, cell_out
        """

        gene_out, cell_out = self.encoder(enc_graph, ufeat, ifeat)
        pred_ratings = self.decoder(dec_graph, gene_out, cell_out).squeeze()

        if cont_mat is not None:
            # Ensure cont_mat is on the same device
            cont_mat = cont_mat.to(self.encoder.device)
            contrastive_loss = self.compute_contrastive_loss(gene_out, cell_out, cont_mat)
            return pred_ratings, gene_out, cell_out, contrastive_loss
        else:
            return pred_ratings, gene_out, cell_out

    def build_contrastive_pairs_from_matrix(self, cont_mat, gene_out, cell_out, ratio=0.1):
        """
        Given a continuous matrix cont_mat (shape=(N, M)), gene_out (N, D), cell_out (M, D),
        produce pairs and binary labels for contrastive loss.

        Args:
            cont_mat: Tensor (N, M), cont_mat[i,j]==0 means ignore; nonzero means a similarity value
            gene_out: Tensor (N, D)
            cell_out: Tensor (M, D)
            ratio: float, threshold = mean(nonzero cont_mat) * ratio
        Returns:
            gene_pairs: Tensor (P, D)
            cell_pairs: Tensor (P, D)
            labels: Tensor (P,) with values 0.0 or 1.0
        """
        # 1. find all nonzero entries
        nonzero_idxs = torch.nonzero(cont_mat != 0, as_tuple=False)  # (P, 2)
        if nonzero_idxs.numel() == 0:
            raise ValueError("cont_mat has no nonzero entries; cannot build contrastive pairs.")

        # 2. gather those values
        values = cont_mat[nonzero_idxs[:, 0], nonzero_idxs[:, 1]]  # (P,)
        mean_nonzero = values.mean()
        thresh = mean_nonzero * ratio

        # mHSC-E3. binary labels: 1 if value >= thresh, else 0
        labels = (values >= thresh).float()  # (P,)

        # 4. split indices
        i_idx = nonzero_idxs[:, 0]  # (P,)
        j_idx = nonzero_idxs[:, 1]  # (P,)

        # 5. optionally move to same device
        device = cont_mat.device
        i_idx = i_idx.to(device)
        j_idx = j_idx.to(device)
        labels = labels.to(device)
        assert i_idx.min() >= 0 and i_idx.max() < gene_out.shape[0], \
            f"Gene index out of range: min={i_idx.min()}, max={i_idx.max()}, gene_out shape={gene_out.shape}"

        assert j_idx.min() >= 0 and j_idx.max() < cell_out.shape[0], \
            f"Cell index out of range: min={j_idx.min()}, max={j_idx.max()}, cell_out shape={cell_out.shape}"
        # 6. index into embeddings
        gene_pairs = gene_out[i_idx]   # (P, D)
        cell_pairs = cell_out[j_idx]   # (P, D)

        return gene_pairs, cell_pairs, labels

    def uniformity_loss(self,z: torch.Tensor, t=2.0):
        z = F.normalize(z, p=2, dim=1)  # 单位球面上
        sq_pdist = torch.pdist(z, p=2).pow(2)  # 所有成对距离的平方
        return torch.mean(torch.exp(-t * sq_pdist)).log()

    def compute_contrastive_loss(self, gene_out, cell_out, cont_mat, lambda_u=1.0):
        # alignment part
        gene_pairs, cell_pairs, labels = self.build_contrastive_pairs_from_matrix(
            cont_mat, gene_out, cell_out, ratio=1.0
        )
        gene_pairs = gene_pairs.to(torch.float32)
        cell_pairs = cell_pairs.to(torch.float32)
        assert gene_out.device == cell_out.device == cont_mat.device, \
            f"设备不一致: gene_out={gene_out.device}, cell_out={cell_out.device}, cont_mat={cont_mat.device}"
        euclid = F.pairwise_distance(gene_pairs, cell_pairs, p=2)
        margin = 1.0
        alignment = torch.mean(
            (1.0 - labels) * euclid.pow(2)
            + labels * torch.relu(margin - euclid).pow(2)
        )

        # uniformity part
        z_all = torch.cat([gene_out, cell_out], dim=0)  # 所有节点的嵌入
        uniformity = self.uniformity_loss(z_all)

        return alignment + lambda_u * uniformity


def train(args):
    print(args)

    # Load dataset (features and graphs are created on CPU but then moved to GPU below)
    dataset = ScRNASeqData(
        args.data_name,
        args.device,
        path=args.data_path,
        rank_all=args.class_rating,
    )
    print("Loading data finished ...\n")

    args.src_num = dataset.gene_feature_shape[1]
    args.dst_num = dataset.cell_feature_shape[1]
    args.class_item = dataset.possible_rating_values
    print("src_num: ", args.src_num)
    print("dst_num: ", args.dst_num)
    print("class_item: ", args.class_item)

    # Build network and move it to GPU
    net = Net(args).to(args.device)

    # Optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=args.train_lr)

    # Prepare MSELoss
    mse_loss_fn = nn.MSELoss()

    # Convert train truths to tensor and move to GPU
    if isinstance(dataset.train_truths, torch.Tensor):
        train_gt_ratings = dataset.train_truths.clone().detach().float().to(args.device)
    else:
        train_gt_ratings = torch.tensor(
            dataset.train_truths, dtype=torch.float32, device=args.device
        )

    # Move continuous matrix to GPU
    cont_mat = torch.tensor(dataset.rpkm_train_rating_info.values, dtype=torch.float).to(args.device)


    # Logger for loss
    train_loss_logger = MetricLogger(
        ["iter", "mse_loss", "contrastive_loss"],
        ["%d", "%.4f", "%.4f"],
        os.path.join(args.save_dir, f"train_loss{args.save_id}.csv"),
    )

    best_train_mse = float("inf")
    best_iter = -1

    dataset.train_enc_graph = dataset.train_enc_graph.int().to(args.device)
    dataset.train_dec_graph = dataset.train_dec_graph.int().to(args.device)

    print("Start training ...")
    dur = []
    start_time = time.time()

    # Use tqdm for a progress bar
    for iter_idx in tqdm(range(1, args.train_max_iter + 1), desc="Training", unit="iter"):
        if iter_idx > 3:
            t0 = time.time()
        net.train()

        # Forward pass: get predictions + contrastive loss
        pred_ratings, gene_out, cell_out, contrastive_loss = net(
            dataset.train_enc_graph,
            dataset.train_dec_graph,
            dataset.gene_feature,
            dataset.cell_feature,
            cont_mat,  # use continuous matrix for contrastive labels
        )

        pred_ratings = pred_ratings.squeeze()  # shape = (#edges,)

        # Compute MSE loss
        mse = mse_loss_fn(pred_ratings, train_gt_ratings)

        # Total loss
        total_loss = mse + contrastive_loss*0.1

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        erank = effective_rank(gene_out)  # or torch.cat([z1, z2], dim=0)
        if iter_idx > 3:
            dur.append(time.time() - t0)

        # Logging every train_log_interval iterations
        if iter_idx == 1 or iter_idx % args.train_log_interval == 0:
            train_loss_logger.log(
                iter=iter_idx,
                mse_loss=mse.item(),
                contrastive_loss=contrastive_loss.item(),
            )
            avg_time = np.average(dur) if len(dur) > 0 else 0.0
            logging_str = (
                f"Iter={iter_idx}, mse_loss={mse.item():.4f}, "
                f"contrastive_loss={contrastive_loss.item():.4f}, time={avg_time:.4f}, "
                f"Effective Rank: {erank:.2f}"
            )
            tqdm.write(logging_str)

            if mse.item() < best_train_mse:
                best_iter = iter_idx
                best_train_mse = mse.item()
                if args.is_save:
                    torch.save(net.state_dict(), args.emb_path + "best_train_model.pth")
                # Save gene embeddings for best iteration
                np.save(
                    args.emb_path + "gene_embedding.npy",
                    gene_out.cpu().detach().numpy(),
                )

    print(f"Best Iter Idx={best_iter}, Best MSE={best_train_mse:.4f}")
    print("Cost Time: ", time.time() - start_time)
    train_loss_logger.close()


def config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument(
        "--device",
        default="0",
        type=int,
        help="Running device. E.g `--device 0`, if using GPU index 0; if using CPU, set `--device -1`",
    )
    parser.add_argument("--save_dir", type=str, help="The saving directory")
    parser.add_argument("--save_id", type=int, help="The saving log id")
    parser.add_argument(
        "--data_name",
        default="hESC",
        type=str,
        help="The dataset name: mHSC_E, mHSC_GM, mHSC_L, timeData/hESC1...",
    )
    parser.add_argument(
        "--data_path",
        default="../dataset/hESC/TFs+500/BL--ExpressionData.csv",
        type=str,
    )
    parser.add_argument("--is_save", action="store_true", help="Save the model")

    parser.add_argument("--gcn_dropout", type=float, default=0.1)
    parser.add_argument("--gcn_all", type=int, default=3840)
    parser.add_argument("--d_gcn", type=int, default=256)

    parser.add_argument("--train_max_iter", type=int, default=20000)
    parser.add_argument("--train_log_interval", type=int, default=100)
    parser.add_argument("--train_lr", type=float, default=0.01)

    parser.add_argument("--class_rating", type=int, default=15)

    args = parser.parse_args()
    # Automatically choose GPU or CPU based on user input
    if args.device >= 0 and torch.cuda.is_available():
        args.device = torch.device(f"cuda:{args.device}")
    else:
        args.device = torch.device("cpu")

    if args.save_dir is None:
        args.save_dir = (
            args.data_name
            + "_"
            + "".join(random.choices(string.ascii_uppercase + string.digits, k=2))
        )
    if args.save_id is None:
        args.save_id = np.random.randint(20)
    args.save_dir = os.path.join("log", args.save_dir)
    if not os.path.isdir(args.save_dir):
        os.makedirs(args.save_dir)

    return args


if __name__ == "__main__":
    args = config()
    path = "../Demo/embeddingspool/" + args.data_name + "5002/"
    args.emb_path = path
    if not os.path.exists(path):
        os.makedirs(path)

    logging.basicConfig(filename=path + "HGATLink_train.log", level=logging.INFO)
    for k, v in vars(args).items():
        logging.info(f"{k}: {v}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train(args)

'''