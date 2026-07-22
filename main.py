import torch
import numpy as np
import options
from datasets import RGDataset, FisVDataset, LOGODataset
from torch.utils.data import Subset, DataLoader, ConcatDataset, Dataset
from torch.utils.data._utils.collate import default_collate
from tensorboardX import SummaryWriter
from models import model, loss
import os
from torch import nn
import train
from test import test_epoch
import random


class AugmentedBatchDataset(Dataset):
    def __init__(self, dataset: Dataset, batch_size: int,
                 shuffle: bool = False, data_id: int = None,
                 other_datasets: list = None, augment_ratio: float = 0.1, augment_prob: float = 0.6):
        self.dataset = dataset
        self.batch_size = batch_size
        self.augment_ratio = augment_ratio
        self.augment_prob = augment_prob
        self.data_id = data_id
        self.other_datasets = other_datasets  # 所有数据集引用

        indices = list(range(len(dataset)))
        if shuffle:
            random.shuffle(indices)

        self.batches = [indices[i: i + batch_size] for i in range(0, len(indices), batch_size)]

    def __len__(self):
        return len(self.batches)

    def _augment(self, x, y, target_len):
        """对一个样本进行伪增强（拼接其他数据集的干扰段）"""
        clip_len = x.shape[0]
        keep_len = int(clip_len * (1 - self.augment_ratio))
        noise_len = clip_len - keep_len

        # 原始片段（连续）
        start = random.randint(0, max(0, clip_len - keep_len))
        real_part = x[start:start + keep_len]

        # 噪声片段（随机选另一个数据集）
        other_ds = random.choice(self.other_datasets)
        rand_idx = random.randint(0, len(other_ds) - 1)
        noise_x, _ = other_ds[rand_idx]

        # 如果 noise_x 过短则 resize（线性插值）
        if noise_x.shape[0] < noise_len:
            noise_x = F.interpolate(noise_x.unsqueeze(0).permute(0, 2, 1), size=noise_len, mode='linear',
                                    align_corners=False).squeeze(0).permute(1, 0)
        noise_part = noise_x[:noise_len]

        mixed = torch.cat([real_part, noise_part], dim=0)

        # 强制对齐到目标长度
        if mixed.shape[0] != target_len:
            mixed = F.interpolate(mixed.unsqueeze(0).permute(0, 2, 1), size=target_len, mode='linear',
                                  align_corners=False).squeeze(0).permute(1, 0)

        return mixed, y * (1 - self.augment_ratio)

    def __getitem__(self, idx):
        inds = self.batches[idx]
        batch = [self.dataset[i] for i in inds]

        feats, labels = [], []
        target_len = batch[0][0].shape[0]

        for x, y in batch:
            if random.random() < self.augment_prob and self.other_datasets:
                x_aug, y_aug = self._augment(x, y, target_len)
                feats.append(x_aug)
                labels.append(torch.tensor(y_aug, dtype=torch.float32))
            else:
                feats.append(x)
                labels.append(torch.tensor(y, dtype=torch.float32))

        return torch.stack(feats), torch.stack(labels), self.data_id


def setup_seed(seed):
    random.seed(79)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_optim(model, args):
    if args.optim == 'sgd':
        optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optim == 'adam':
        optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim == 'adamw':
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim == 'rmsprop':
        optim = torch.optim.RMSprop(model.parameters(), lr=args.lr, momentum=args.momentum,
                                    weight_decay=args.weight_decay)
    else:
        raise Exception("Unknown optimizer")
    return optim


def get_scheduler(optim, args):
    if args.lr_decay is not None:
        if args.lr_decay == 'cos':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=args.epoch - args.warmup, eta_min=args.lr * args.decay_rate)
        elif args.lr_decay == 'multistep':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=[args.epoch - 30], gamma=args.decay_rate)
        else:
            raise Exception("Unknown Scheduler")
    else:
        scheduler = None
    return scheduler


if __name__ == '__main__':
    args = options.parser.parse_args()
    setup_seed(args.seed)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    '''
    1. load data
    '''
    '''
    train data
    '''
    data1 = RGDataset('./GDLT_data/swintx_avg_fps25_clip32',
                      './GDLT_data/train.txt', clip_num=68, action_type='all')
    data2 = FisVDataset('./fis-v/swintx_avg_fps25_clip32',
                        './fis-v/train.txt', clip_num=124,
                        action_type='all', score_type='TES')
    data3 = LOGODataset('./LOGO/logo_feats',
                        './LOGO/LOGO Anno&Split/train_split3.pkl', clip_num=48)
    batch_size = args.batch
    shuffle_each = True
    batch_ds_list = [
        AugmentedBatchDataset(data1, batch_size, shuffle=True, data_id=0, other_datasets=[data2, data3], augment_ratio=args.augment_ratio, augment_prob=args.augment_prob),
        AugmentedBatchDataset(data2, batch_size, shuffle=True, data_id=1, other_datasets=[data1, data3], augment_ratio=args.augment_ratio, augment_prob=args.augment_prob),
        AugmentedBatchDataset(data3, batch_size, shuffle=True, data_id=2, other_datasets=[data1, data2], augment_ratio=args.augment_ratio, augment_prob=args.augment_prob),
    ]
    merged_dataset = ConcatDataset(batch_ds_list)
    train_loader = DataLoader(merged_dataset, batch_size=1, shuffle=True, num_workers=8)

    '''
    test data
    '''
    data1_1 = RGDataset('./GDLT_data/swintx_avg_fps25_clip32',
                        './GDLT_data/test.txt', clip_num=68, action_type='Ball', train=False)
    data1_2 = RGDataset('./GDLT_data/swintx_avg_fps25_clip32',
                        './GDLT_data/test.txt', clip_num=68, action_type='Clubs', train=False)
    data1_3 = RGDataset('./GDLT_data/swintx_avg_fps25_clip32',
                        './GDLT_data/test.txt', clip_num=68, action_type='Hoop', train=False)
    data1_4 = RGDataset('./GDLT_data/swintx_avg_fps25_clip32',
                        './GDLT_data/test.txt', clip_num=68, action_type='Ribbon', train=False)
    data2 = FisVDataset('./fis-v/swintx_avg_fps25_clip32',
                        './fis-v/test.txt', clip_num=124,
                        action_type='all', score_type='TES', train=False)
    data3 = LOGODataset('./LOGO/logo_feats',
                        './LOGO/LOGO Anno&Split/test_split3.pkl', clip_num=48,
                        train=False)
    test_loader1_1 = DataLoader(data1_1, batch_size=1, shuffle=False, num_workers=8)
    test_loader1_2 = DataLoader(data1_2, batch_size=1, shuffle=False, num_workers=8)
    test_loader1_3 = DataLoader(data1_3, batch_size=1, shuffle=False, num_workers=8)
    test_loader1_4 = DataLoader(data1_4, batch_size=1, shuffle=False, num_workers=8)
    test_loader2 = DataLoader(data2, batch_size=1, shuffle=False, num_workers=8)
    test_loader3 = DataLoader(data3, batch_size=1, shuffle=False, num_workers=8)
    test_loaders = [test_loader1_1, test_loader1_2, test_loader1_3, test_loader1_4, test_loader2, test_loader3]
    # test_loaders = [test_loader1, test_loader2, test_loader3]
    print('=============Load dataset successfully=============')

    '''
    2. load model
    '''
    model = model.MoAKE(args.in_dim, args.hidden_dim, args.n_head, args.n_encoder,
                       args.n_decoder, args.n_query, args.dropout, args).to(device)
    # Double check
    enabled = set()
    for name, param in model.named_parameters():
        if "CLIP" in name:
            param.requires_grad = False
        if param.requires_grad:
            enabled.add(name)
    print(f"Parameters to be updated: {enabled}")
    print(f"Total learnable items: {len(enabled)}")
    loss_fn = loss.MoAKELoss(args)
    train_fn = train.train_epoch
    if args.ckpt is not None:
        checkpoint = torch.load('./ckpt/' + args.ckpt + '.pkl')
        model.load_state_dict(checkpoint)
    print('=============Load model successfully=============')

    print(args)

    '''
    test mode
    '''
    if args.test:
        test_loss, coef, metric_list = test_epoch(0, model, test_loaders, None, device, args)
        print('Best Test Coef: {:.3f} / {:.3f}\tdata_1: {:.3f} / {:.3f}\tdata_2: {:.3f} / {:.3f}\tdata_3: {:.3f} / {:.3f}\t'.format(
                coef, test_loss,
                metric_list[0][0], metric_list[0][1],
                metric_list[1][0], metric_list[1][1],
                metric_list[2][0], metric_list[2][1]))
        raise SystemExit

    '''
    3. record
    '''
    if not os.path.exists("./ckpt/"):
        os.makedirs("./ckpt/")
    if not os.path.exists("./logs/" + args.model_name):
        os.makedirs("./logs/" + args.model_name)
    logger = SummaryWriter(os.path.join('./logs/', args.model_name))
    best_coef, best_epoch, best_coef_list, best_RL2, best_epoch2, best_RL2_list = -1, -1, [], 100000., -1, []
    final_train_loss, final_train_coef, final_test_loss, final_test_coef = 0, 0, 0, 0
    best_coef_RL2, best_RL2_coef = 0, 0

    '''
    4. train
    '''
    optim = get_optim(model, args)
    scheduler = get_scheduler(optim, args)
    print('=============Begin training=============')
    if args.warmup:
        warmup = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lambda t: t / args.warmup)
    else:
        warmup = None

    for epc in range(args.epoch):
        if args.warmup and epc < args.warmup:
            warmup.step()
        # print(optim.state_dict()['param_groups'][0]['lr'])
        avg_loss, train_coef = train_fn(epc, model, loss_fn, train_loader, optim, logger, device, args)
        if scheduler is not None and (args.lr_decay != 'cos' or epc >= args.warmup):
            scheduler.step()
        test_loss, test_coef, metric_list = test_epoch(epc, model, test_loaders, logger, device, args)
        if test_coef > best_coef:
            best_coef, best_coef_RL2, best_epoch, best_coef_list = test_coef, test_loss, epc, metric_list
            torch.save(model.state_dict(), './ckpt/' + args.model_name + '_best.pkl')
        # if test_coef > 0.7:
        #     torch.save(model.state_dict(), './ckpt/' + args.model_name + '_' + str(epc) + '.pkl')
        if test_loss < best_RL2:
            best_RL2, best_RL2_coef, best_epoch2, best_RL2_list = test_loss, test_coef, epc, metric_list
            torch.save(model.state_dict(), './ckpt/' + args.model_name + '_best_RL2.pkl')
        print('Epoch: {}\tLoss: {:.4f}\tTrain Coef: {:.3f}\tTest Loss: {:.4f}\tTest Coef: {:.3f}'
              .format(epc, avg_loss, train_coef, test_loss, test_coef))
        if epc == args.epoch - 1:
            final_train_loss, final_train_coef, final_test_loss, final_test_coef = \
                avg_loss, train_coef, test_loss, test_coef
    # torch.save(model.state_dict(), './ckpt/' + args.model_name + '.pkl')
    print('Best Test Coef: {:.3f}\tBest Test Eopch: {}\tBest Test RL2: {:.3f}\tBest RL2 Eopch: {}'.format(best_coef,
                                                                                                          best_epoch,
                                                                                                          best_RL2,
                                                                                                          best_epoch2))
    print(
        'Best Test Coef: {:.3f} / {:.3f}\tdata_1: {:.3f} / {:.3f}\tdata_2: {:.3f} / {:.3f}\tdata_3: {:.3f} / {:.3f}\t'.format(
            best_coef, best_coef_RL2,
            best_coef_list[0][0], best_coef_list[0][1],
            best_coef_list[1][0], best_coef_list[1][1],
            best_coef_list[2][0], best_coef_list[2][1]))
    print(
        'Best Test RL2: {:.3f} / {:.3f}\tdata_1: {:.3f} / {:.3f}\tdata_2: {:.3f} / {:.3f}\tdata_3: {:.3f} / {:.3f}\t'.format(
            best_RL2, best_RL2_coef,
            best_RL2_list[0][0], best_RL2_list[0][1],
            best_RL2_list[1][0], best_RL2_list[1][1],
            best_RL2_list[2][0], best_RL2_list[2][1]))
