# mainall.py
import os
import re
import time
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score

from data import GeneData
from utils import ContrastiveLoss, ImprovedSupCon
from HGATLink import DualHeadTransformer


def set_seed(seed_num=114514):
    torch.manual_seed(seed_num)
    torch.cuda.manual_seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    random.seed(seed_num)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed_num)


def safe_roc_auc(y_true, y_score):
    if len(np.unique(y_true)) == 1:
        return 0.5
    return roc_auc_score(y_true, y_score)


def get_all_dataset_paths(root_dir="../dataset"):
    """
    自动扫描 root_dir 下所有包含 BL--ExpressionData.csv 的目录
    产出: [(dataset_name, sub_path), ...]
    """
    all_datasets = []
    for main_dir in sorted(os.listdir(root_dir)):
        main_path = os.path.join(root_dir, main_dir)
        if not os.path.isdir(main_path):
            continue

        sub_dirs = [d for d in os.listdir(main_path) if os.path.isdir(os.path.join(main_path, d))]
        if len(sub_dirs) == 0:
            csv_path = os.path.join(main_path, "BL--ExpressionData.csv")
            if os.path.exists(csv_path):
                all_datasets.append((main_dir, main_path))
        else:
            for sd in sub_dirs:
                sub_path = os.path.join(main_path, sd)
                csv_path = os.path.join(sub_path, "BL--ExpressionData.csv")
                if os.path.exists(csv_path):
                    digits = "".join(filter(str.isdigit, sd))
                    dataset_name = f"{main_dir}{digits}" if digits else f"{main_dir}_{sd}"
                    all_datasets.append((dataset_name, sub_path))
    return all_datasets


def run_one_dataset(dataset_name, sub_path, device, TF_num_init=20, max_retry=3):
    """
    对一个数据集执行：自动 TF_num 重试 + 3fold
    返回: acc, auc, ap (mean over folds), used_TF_num
    """
    # 文件路径按你第二份脚本的规则拼
    expression_path = os.path.join(sub_path, "BL--ExpressionData.csv")
    label_path = os.path.join(sub_path, f"{dataset_name}shuffled_output.txt")
    divide_path = os.path.join(sub_path, f"{dataset_name}_divide.txt")
    gene_list_path = os.path.join(sub_path, f"{dataset_name}_MAP_NAME.txt")

    TF_num = TF_num_init
    last_err = None

    for _ in range(max_retry):
        try:
            # --------- 构造数据对象 ----------
            e = GeneData(
                expression_path,
                label_path,
                divide_path,
                TF_num=TF_num,
                gene_emb_path=f"./embeddingspool/{dataset_name}/gene_embedding.npy",
                gene_list_path=gene_list_path,
                data_name=dataset_name,
                TF_random=False,
            )

            # --------- 训练配置 ----------
            epochs = 200           # 保持你 main 的风格
            stop_num = 10
            batch_size = 512
            lr = 1e-3
            wd = 1e-6
            lambda_con = 0.1

            criterion = nn.BCEWithLogitsLoss()
            # 你想要“真正 dualhead”，这里推荐 SupCon；也可以改回 ContrastiveLoss
            # supcon = ImprovedSupCon(temperature=0.07)
            contrastive_loss_fn = ContrastiveLoss(margin=1.0)

            acc_memory, auc_memory, ap_memory = [], [], []

            # --------- 3-fold：按 TF 1/3 切 ----------
            for fold in range(1, 4):
                test_TF = [i for i in range(int(np.ceil((fold - 1) * (1/3) * TF_num)),
                                            int(np.ceil(fold * (1/3) * TF_num)))]
                train_TF = [j for j in range(TF_num) if j not in test_TF]

                train_x = np.concatenate([e.datas[j] for j in train_TF], axis=0)
                train_y = np.concatenate([e.labels[j] for j in train_TF], axis=0)
                test_x = np.concatenate([e.datas[j] for j in test_TF], axis=0)
                test_y = np.concatenate([e.labels[j] for j in test_TF], axis=0)

                train_x, val_x, train_y, val_y = train_test_split(
                    train_x, train_y, test_size=0.1, random_state=42
                )

                train_loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(torch.from_numpy(train_x).float(),
                                                   torch.from_numpy(train_y).float()),
                    batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
                )
                val_loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(torch.from_numpy(val_x).float(),
                                                   torch.from_numpy(val_y).float()),
                    batch_size=batch_size, shuffle=False, num_workers=0
                )
                test_loader = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(torch.from_numpy(test_x).float(),
                                                   torch.from_numpy(test_y).float()),
                    batch_size=batch_size, shuffle=False, num_workers=0
                )

                # --------- 模型：真正 dualhead ----------
                model = DualHeadTransformer().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

                best_state = None
                val_acc_best = 0.0
                early_stop = 0

                # --------- train ----------
                for epoch in range(epochs):
                    model.train()
                    train_loss_sum = 0.0
                    train_correct = 0

                    for emb_data, target in train_loader:
                        emb_data = emb_data.to(device)
                        target = target.to(device)

                        optimizer.zero_grad()

                        logits, z = model(emb_data)          # logits:(B,), z:(B,2,proj_dim)

                        loss_bce = criterion(logits, target)

                        # ---- 对比损失：真正用 Transformer 输出 z ----
                        # 这里用你已有的 ContrastiveLoss（tf-token vs target-token）
                        # 若你要 SupCon，把下面替换成 supcon(z, target.long())（看你 utils 的实现）
                        if z.size(0) < 2:
                            loss_con = torch.tensor(0.0, device=device)
                        else:
                            tf_z = z[:, 0, :]                 # (B,proj_dim)
                            tg_z = z[:, 1, :]                 # (B,proj_dim)
                            loss_con = contrastive_loss_fn(tf_z, tg_z, target)

                        loss = loss_bce + lambda_con * loss_con
                        loss.backward()

                        # ✅ 梯度裁剪必须在 backward 之后
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                        train_loss_sum += loss.item()

                        # ✅ BCEWithLogitsLoss 的 logits 阈值应该用 0
                        pred = (logits > 0).float()
                        train_correct += (pred == target).sum().item()

                    train_acc = train_correct / len(train_loader.dataset)

                    # --------- val ----------
                    model.eval()
                    val_correct = 0
                    pre, label = [], []
                    with torch.no_grad():
                        for emb_data, target in val_loader:
                            emb_data = emb_data.to(device)
                            target = target.to(device)

                            logits, z = model(emb_data)
                            pred = (logits > 0).float()
                            val_correct += (pred == target).sum().item()

                            pre.extend(logits.detach().cpu().numpy().tolist())
                            label.extend(target.detach().cpu().numpy().tolist())

                    val_acc = val_correct / len(val_loader.dataset)
                    val_auc = safe_roc_auc(label, pre)
                    val_ap = average_precision_score(label, pre)

                    if val_acc > val_acc_best:
                        val_acc_best = val_acc
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        early_stop = 0
                    else:
                        early_stop += 1

                    if early_stop > stop_num:
                        break

                # --------- test (use best) ----------
                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

                model.eval()
                pre, label = [], []
                with torch.no_grad():
                    for emb_data, target in test_loader:
                        emb_data = emb_data.to(device)
                        target = target.to(device)
                        logits, z = model(emb_data)
                        pre.extend(logits.detach().cpu().numpy().tolist())
                        label.extend(target.detach().cpu().numpy().tolist())

                test_acc = accuracy_score(label, (np.array(pre) > 0).astype(int))
                test_auc = safe_roc_auc(label, pre)
                test_ap = average_precision_score(label, pre)

                acc_memory.append(test_acc)
                auc_memory.append(test_auc)
                ap_memory.append(test_ap)

            return float(np.mean(acc_memory)), float(np.mean(auc_memory)), float(np.mean(ap_memory)), TF_num

        except Exception as e:
            last_err = str(e)
            # 你的第二份脚本：从报错里提取 TF_num 的思路（我保留）
            match = re.search(r"index (\d+) .* size (\d+)", last_err)
            if match:
                TF_num = int(match.group(2))
            else:
                break

    # 失败返回
    raise RuntimeError(f"{dataset_name} failed. last_err={last_err}")


def main():
    set_seed(114514)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    root_dir = "../dataset"
    all_datasets = get_all_dataset_paths(root_dir)

    results = []
    print(f"✅ detected {len(all_datasets)} datasets under {root_dir}")

    start = time.time()
    for dataset_name, sub_path in all_datasets:
        print("\n" + "=" * 60)
        print(f"Dataset: {dataset_name}")
        print(f"Path:    {sub_path}")
        print("=" * 60)

        try:
            acc, auc, ap, used_tf = run_one_dataset(
                dataset_name=dataset_name,
                sub_path=sub_path,
                device=device,
                TF_num_init=20,
                max_retry=3,
            )
            print(f"✅ done | TF_num={used_tf} | Acc={acc:.4f} AUC={auc:.4f} AP={ap:.4f}")
            results.append([dataset_name, used_tf, acc, auc, ap])

        except Exception as e:
            print(f"❌ fail | {dataset_name} | err={e}")
            results.append([dataset_name, None, None, None, None])

    df = pd.DataFrame(results, columns=["Dataset", "TF_num", "Accuracy", "AUC", "AP"])
    df.to_csv("all_results_dualhead.csv", index=False, encoding="utf-8-sig")
    print("\n🎯 all done.")
    print(df)
    print(f"Cost Time: {time.time() - start:.2f}s")


if __name__ == "__main__":
    main()
