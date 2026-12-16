import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from utils import *
from model import DeepDTAGen
from FetterGrad import FetterGrad

from tqdm import tqdm
import sys, os
import time
import pickle
import random
from torch.utils.data import Subset

seed = 4221
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

if torch.cuda.is_available():
  generator = torch.Generator('cuda').manual_seed(seed)
else:
  generator = torch.Generator().manual_seed(seed)

def train(model, device, train_loader, optimizer, mse_f, epoch, train_data, FLAGS):
    model.train()

    with tqdm(train_loader, desc=f"Epoch {epoch + 1}") as t:
        for i, data in enumerate(t):
            optimizer.zero_grad()
            batch = data.batch.to(device)
            Pridection, new_drug, lm_loss, kl_loss = model(data.to(device))

            mse_loss = mse_f(Pridection, data.y.view(-1, 1).float().to(device))

            train_ci = get_cindex(Pridection.cpu().detach().numpy(), data.y.view(-1, 1).float().cpu().detach().numpy())

            loss = kl_loss * 0.001 + mse_loss + lm_loss

            losses = [loss, mse_loss]
            optimizer.ft_backward(losses)
            optimizer.step()
            t.set_postfix(MSE=mse_loss.item(), Train_cindex=train_ci, KL=kl_loss.item(), LM=lm_loss.item())
        msg = f"Epoch {epoch+1}, total loss={loss.item()}, MSE={mse_loss.item()}, KL_loss={kl_loss.item()}, LM={lm_loss.item()}"
        logging(msg, FLAGS)
    return model


def evaluate(model, device, loader, dataset, FLAGS):
    print('Evaluating on {} samples...'.format(len(loader.dataset)))
    model.eval()
    total_true = torch.Tensor()
    total_predict = torch.Tensor()
    total_loss = 0

    if dataset == "kiba":
        thresholds = [10.0, 10.50, 11.0, 11.50, 12.0, 12.50]
    else:
        thresholds = [5.0, 5.50, 6.0, 6.50, 7.0, 7.50, 8.0, 8.50]

    with torch.no_grad():
        for i, data in enumerate(tqdm(loader)):

            Pridection, new_drug, lm_loss, kl_loss = model(data.to(device))

            total_true = torch.cat((total_true, data.y.view(-1, 1).cpu()), 0)
            total_predict = torch.cat((total_predict, Pridection.cpu()), 0)
            G = total_true.numpy().flatten()
            P = total_predict.numpy().flatten()
            mse_loss = mse(G, P)
            val_ci = get_cindex(G, P)
            rm2 = get_rm2(G, P)
            auc_values = []
            for t in thresholds:
                auc = get_auc(np.int32(G > t), P)
                auc_values.append(auc)
            loss = lm_loss + kl_loss
            total_loss += loss.item() * data.num_graphs
    return total_loss, mse_loss, val_ci, rm2, auc_values, G, P


def experiment(FLAGS, dataset, device):
    logging('Starting program', FLAGS)

    BATCH_SIZE = 32
    LR = 0.0002
    NUM_EPOCHS = 500
    EVAL_EVERY = 1

    print(f"Dataset: {dataset}")
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LR}")
    print(f"Epochs: {NUM_EPOCHS}")

    msg = f"Dataset {dataset}, Device {device}, batch size {BATCH_SIZE}, learning rate {LR}, epochs {NUM_EPOCHS}"
    logging(msg, FLAGS)

    with open(f'data/{dataset}_tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)

    processed_data_file_train = f"data/processed/{dataset}_train.pt"
    if not os.path.isfile(processed_data_file_train):
        print("Please run create_data.py to prepare data in PyTorch format!")
    else:
        train_data = TestbedDataset(root="data", dataset=f"{dataset}_train")

        train_set, val_set = prepare(dataset, len(train_data))
        train_subset = Subset(train_data, train_set)
        val_subset = Subset(train_data, val_set)

        msg = f"train {len(train_set)} | val {len(val_set)} | rows {val_set[0]}-{val_set[-1]}"
        logging(msg, FLAGS)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

        model = DeepDTAGen(tokenizer).to(device)
        optimizer = FetterGrad(optim.Adam(model.parameters(), lr=LR))
        mse_f = nn.MSELoss()

        best_mse = float('inf')
        for epoch in range(NUM_EPOCHS):
            model = train(model, device, train_loader, optimizer, mse_f, epoch, train_data, FLAGS)

            if (epoch + 1) % EVAL_EVERY == 0:
                val_loss, val_mse, val_ci, val_rm2, val_aucs, G, P = evaluate(model, device, val_loader, dataset, FLAGS)
                msg = (f"Epoch {epoch+1} VAL MSE: {val_mse:.4f} | CI: {val_ci:.4f} | RM2: {val_rm2:.4f} | "
                       f"AUCs: {', '.join([f'{a:.4f}' for a in val_aucs])}")
                print(msg)
                logging(msg, FLAGS)

                filename = f"saved_models/deepdtagen_model_{dataset}.pth"
                if val_mse < best_mse:
                    best_mse = val_mse
                    torch.save(model.state_dict(), filename)
                    print('model saved')
                    msg = f"Epoch {epoch+1} best model saved, val MSE {val_mse:.4f}"
                    logging(msg, FLAGS)

        logging('Program finished', FLAGS)


def davis(training_data, n_blocks=10):
    seed = 3030
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    b = [(i * training_data) // n_blocks for i in range(n_blocks + 1)]
    val_set = list(range(b[3], b[4]))
    held = set(val_set)
    train_set = [i for i in range(training_data) if i not in held]
    return train_set, val_set


def kiba(training_data, n_blocks=10):
    seed = 6060
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    b = [(i * training_data) // n_blocks for i in range(n_blocks + 1)]
    val_set = list(range(b[0], b[1]))
    held = set(val_set)
    train_set = [i for i in range(training_data) if i not in held]
    return train_set, val_set


def bindingdb(training_data, n_blocks=10):
    seed = 456
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    b = [(i * training_data) // n_blocks for i in range(n_blocks + 1)]
    val_set = list(range(b[7], b[8]))
    held = set(val_set)
    train_set = [i for i in range(training_data) if i not in held]
    return train_set, val_set


def prepare(name, training_data):
    builder = globals().get(name)
    if builder is None:
        raise ValueError(name)
    return builder(training_data)


if __name__ == "__main__":

    datasets = ['davis', 'kiba', 'bindingdb']
    dataset_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    dataset = datasets[dataset_idx]

    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:" + str(int(sys.argv[2])) if len(sys.argv) > 2 and torch.cuda.is_available() else default_device)

    FLAGS = lambda: None
    FLAGS.log_dir = 'logs'
    FLAGS.dataset_name = f'dataset_{dataset}_{int(time.time())}'

    os.makedirs(FLAGS.log_dir, exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)

    experiment(FLAGS, dataset, device)
