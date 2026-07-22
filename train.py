import numpy as np
from scipy.stats import spearmanr
import pdb
import torch
import torch.nn.functional as F
from utils import AverageMeter


def train_epoch(epoch, model, loss_fn, train_loader, optim, logger, device, args):
    model.train()
    preds = np.array([])
    labels = np.array([])
    avg_coef = 0
    avg_loss = 0
    losses = AverageMeter('loss', logger)
    for i, (video_feat, label, data_id) in enumerate(train_loader):
        video_feat = video_feat.to(device)      # (b, t, c)
        video_feat = video_feat.squeeze(0)
        label = label.float().to(device)
        label = label.squeeze(0)
        out = model(video_feat, data_id)
        pred = out['score']
        loss, mse, div, route = loss_fn(
            pred,
            label,
            out['aux_score'],
            out['grade_representations'],
            out['aux_grade_representations'],
            out['route_loss'],
        )

        optim.zero_grad()
        loss.backward()
        # pdb.set_trace()
        optim.step()

        losses.update(loss, label.shape[0])

        if len(preds) == 0:
            preds = pred.cpu().detach().numpy()
            labels = label.cpu().detach().numpy()
        else:
            preds = np.concatenate((preds, pred.cpu().detach().numpy()), axis=0)
            labels = np.concatenate((labels, label.cpu().detach().numpy()), axis=0)

    coef, _ = spearmanr(preds, labels)
    avg_coef += coef
    if logger is not None:
        logger.add_scalar('train coef', coef, epoch)
    avgloss = losses.done(epoch)
    avg_loss += avgloss
    return avg_loss, avg_coef
