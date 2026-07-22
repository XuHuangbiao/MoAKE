import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
import math


def compute_average(metric_list):
    """
    metric_list: list of六个元组，每个元组为 (rho1, rho2)
    对于数值一，先利用 Fisher Z 转换计算均值再反转换：
       z = 0.5 * (log(1 + r) - log(1 - r))
       z_mean = mean(z)
       r_avg = (exp(z_mean) - exp(-z_mean))/(exp(z_mean) + exp(-z_mean))
    对于数值二，直接算术平均。
    """
    r_values = [x[0] for x in metric_list]
    z_list = []
    for r in r_values:
        # 注意保证 r 在 (-1, 1) 内（通常指标已满足要求）
        z_list.append(0.5 * (math.log(1 + r) - math.log(1 - r)))
    zz = np.mean(z_list)
    num1_avg = (np.exp(zz) - np.exp(-zz)) / (np.exp(zz) + np.exp(-zz))
    num2_avg = np.mean([x[1] for x in metric_list])
    return num1_avg, num2_avg


def test_epoch(epoch, model, test_loader, logger, device, args):
    mse_loss = nn.MSELoss().to(device)
    model.eval()

    tol_loss, tol_sample = 0, 0
    name_list = ['Ball','Clubs','Hoop','Ribbon','TES','LOGO']
    metric_list = []
    with torch.no_grad():
        for i, loader in enumerate(test_loader):
            preds = np.array([])
            labels = np.array([])
            for j, (video_feat, label) in enumerate(loader):
                video_feat = video_feat.to(device)
                label = label.float().to(device)
                out = model(video_feat, None)
                pred = out['score']

                loss = mse_loss(pred, label)
                tol_loss += (loss.item() * label.shape[0])
                tol_sample += label.shape[0]

                if len(preds) == 0:
                    preds = pred.cpu().detach().numpy()
                    labels = label.cpu().detach().numpy()
                else:
                    preds = np.concatenate((preds, pred.cpu().detach().numpy()), axis=0)
                    labels = np.concatenate((labels, label.cpu().detach().numpy()), axis=0)
            coef, _ = spearmanr(preds, labels)
            RL2 = 100 * np.power((preds - labels) / (labels.max() - labels.min()), 2).sum() / labels.shape[0]
            metric_list.append((coef, RL2))
            if logger is not None:
                logger.add_scalar('Test coef', coef, epoch)
                logger.add_scalar('Test loss', loss, epoch)

    avg_coef, avg_RL2 = compute_average(metric_list[:4])
    metric_list = [(avg_coef, avg_RL2), metric_list[-2], metric_list[-1]]
    # print(metric_list)
    avg_coef, avg_RL2 = compute_average(metric_list)
    return avg_RL2, avg_coef, metric_list
