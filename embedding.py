import argparse
import os
import random
import string
import time

import numpy as np
import torch
from data import ScRNASeqData1
from HGATLink import *
from utils import (
    MetricLogger,
    torch_net_info,
    torch_total_param_num,
)
import logging


class Net(nn.Module):
    def __init__(self, args):
        super(Net, self).__init__()
        self._act = nn.ReLU()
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

    def forward(self, enc_graph, dec_graph, ufeat, ifeat):
        gene_out, cell_out = self.encoder(enc_graph, ufeat, ifeat)
        pred_ratings = self.decoder(dec_graph, gene_out, cell_out)
        return pred_ratings, gene_out, cell_out


def train(args):
    print(args)

    dataset = ScRNASeqData1(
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

    ### build the net
    net = Net(args=args)
    net = net.to(args.device)

    mse_loss = nn.MSELoss()
    learning_rate = args.train_lr
    optimizer = torch.optim.Adam(
        net.parameters(), lr=learning_rate
    )

    ### training data
    train_gt_labels = dataset.train_labels
    train_gt_ratings = dataset.train_truths
    print('train_gt_labels', len(train_gt_labels))
    print('train_gt_ratings', len(train_gt_ratings))

    ### logger
    train_loss_logger = MetricLogger(
        ["iter", "mse_loss"],
        ["%d", "%.4f"],
        os.path.join(args.save_dir, "train_loss%d.csv" % args.save_id),
    )

    best_train_mse = np.inf
    best_iter = -1
    count_loss = 0

    dataset.train_enc_graph = dataset.train_enc_graph.int().to(args.device)
    dataset.train_dec_graph = dataset.train_dec_graph.int().to(args.device)

    print("Start training ...")
    dur = []
    start_time = time.time()
    for iter_idx in range(1, args.train_max_iter + 1):
        if iter_idx > 3:
            t0 = time.time()
        net.train()
        pred_ratings, gene_out, cell_out = net(
            dataset.train_enc_graph,
            dataset.train_dec_graph,
            dataset.gene_feature,
            dataset.cell_feature,
        )
        pred_ratings = pred_ratings.squeeze()
        loss = mse_loss(pred_ratings, train_gt_ratings)
        count_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), args.train_grad_clip)
        optimizer.step()

        if iter_idx > 3:
            dur.append(time.time() - t0)

        if iter_idx == 1 or iter_idx % args.train_log_interval == 0:
            train_loss_logger.log(
                iter=iter_idx,
                mse_loss=count_loss / (iter_idx + 1),
            )

            logging_str = (
                "Iter={}, mse_loss={:.4f}, time={:.4f}".format(
                    iter_idx,
                    count_loss / iter_idx,
                    np.average(dur),
                )
            )
            if (count_loss / iter_idx) < best_train_mse:
                best_iter = iter_idx
                best_train_mse = (count_loss / iter_idx)
                if args.is_save:
                    torch.save(net.state_dict(), args.emb_path + 'best_train_model_v' + '.pth')
                np.save(args.emb_path + 'gene_embedding.npy', gene_out.cpu().detach().numpy())

        if iter_idx % args.train_log_interval == 0 or iter_idx == 1:
            print(logging_str)
    print(
        "Best Iter Idx={}, Best MSE={:.4f}".format(
            best_iter, best_train_mse
        )
    )
    logging.info("best_iter_idx: {}, best_MSE: {}".format(best_iter, best_train_mse))
    logging.info("Cost Time: {}".format((time.time() - start_time)))
    train_loss_logger.close()
    print('Cost Time: ', time.time() - start_time)


def config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--save_dir", type=str)
    parser.add_argument("--save_id", type=int)
    parser.add_argument("--is_save", default=True)
    parser.add_argument("--gcn_dropout", type=float, default=0.1)
    parser.add_argument("--gcn_all", type=int, default=3840)
    parser.add_argument("--d_gcn", type=int, default=256)
    parser.add_argument("--train_max_iter", type=int, default=20000)
    parser.add_argument("--train_log_interval", type=int, default=100)
    parser.add_argument("--train_grad_clip", type=float, default=0.1)
    parser.add_argument("--train_lr", type=float, default=0.01)
    parser.add_argument("--class_rating", type=int, default=15)
    parser.add_argument("--root_dir", type=str, default="../dataset", help="Dataset root directory")
    return parser.parse_args()


# ==========================================================
# 2. 自动扫描所有数据集路径
# ==========================================================
def get_all_dataset_paths(root_dir):
    """
    遍历 dataset 文件夹，返回 [(data_name, data_path), ...]
    支持两级结构：如 ../dataset/mESC/TFs+1000/BL--ExpressionData.csv
    """
    all_datasets = []
    for main_dir in sorted(os.listdir(root_dir)):
        main_path = os.path.join(root_dir, main_dir)
        if not os.path.isdir(main_path):
            continue

        sub_dirs = [d for d in os.listdir(main_path) if os.path.isdir(os.path.join(main_path, d))]
        if len(sub_dirs) == 0:
            # 无二级目录
            csv_path = os.path.join(main_path, "BL--ExpressionData.csv")
            if os.path.exists(csv_path):
                all_datasets.append((main_dir, csv_path))
        else:
            # 有二级目录，如 TFs+500, TFs+1000
            for sd in sub_dirs:
                sub_path = os.path.join(main_path, sd)
                csv_path = os.path.join(sub_path, "BL--ExpressionData.csv")
                if os.path.exists(csv_path):
                    # 提取数字后缀
                    digits = "".join(filter(str.isdigit, sd))
                    data_name = f"{main_dir}{digits}" if digits else f"{main_dir}_{sd}"
                    all_datasets.append((data_name, csv_path))
    return all_datasets


# ==========================================================
# 3. 批量训练主程序
# ==========================================================
if __name__ == "__main__":
    args = config()
    all_datasets = get_all_dataset_paths(args.root_dir)

    print(f"\n✅ 共检测到 {len(all_datasets)} 个可训练数据集：\n")
    for i, (name, path) in enumerate(all_datasets):
        print(f"  [{i+1}] {name} -> {path}")

    print("\n🚀 开始批量训练...\n")
    # ===== 设置设备 =====
    args.device = torch.device(f"cuda:{args.device}" if args.device >= 0 and torch.cuda.is_available() else "cpu")
    for data_name, data_path in all_datasets:
        print(f"\n==============================")
        print(f"开始训练数据集: {data_name}")
        print(f"路径: {data_path}")
        print(f"==============================\n")

        # ===== 设置当前数据集参数 =====
        args.data_name = data_name
        args.data_path = data_path
        args.save_id = np.random.randint(1000)
        args.save_dir = f"{args.data_name}_{args.save_id}"
        args.save_dir = os.path.join("log", args.save_dir)
        os.makedirs(args.save_dir, exist_ok=True)



        # ===== 输出路径与日志 =====
        emb_path = f"./embeddingspool/{args.data_name}/"
        args.emb_path = emb_path
        os.makedirs(emb_path, exist_ok=True)
        logging.basicConfig(filename=emb_path + "HGATLink_train.log", level=logging.INFO, force=True)

        # ===== 固定随机种子 =====
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        # ===== 执行训练 =====
        try:
            train(args)
        except Exception as e:
            print(f"❌ 数据集 {data_name} 训练失败: {e}")
            continue

        print(f"✅ {data_name} 训练完成\n")

    print("\n🎯 全部训练任务执行完毕。")

