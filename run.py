"""
HyperPersona: training and evaluation.

Place next to Model.py, Multilevelsegmantation.py, Multilevelvectorization.py
and data/essays.csv.

Usage:   python run.py
Outputs: graphs.pt            graph cache (delete to rebuild)
         splits/*.npz         train/val/test indices per trait and seed
         results_seeds.csv    test metrics per trait and seed
         results_main.tex     mean +- std over seeds

Protocol: stratified 70/10/20 train/val/test split per (trait, seed).
The epoch is selected on validation accuracy only. The test set is evaluated
once, with the selected checkpoint.
"""

import os
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import networkx as nx
from tqdm import tqdm
from sklearn.model_selection import StratifiedShuffleSplit
from torch_geometric.loader import DataLoader

from Model import TFConv, init_weights, evaluate, convert_nx_to_pyg
import Multilevelvectorization as MV
from Multilevelsegmantation import segment

SEEDS = [42, 123, 1682, 2027, 3519, 4571, 5379, 6518, 7251, 8735]
EPOCHS, BATCH, LR, WD, DROPOUT = 30, 8, 3e-4, 3e-4, 0.2
TRAITS = {"O": "Openness", "C": "Conscientiousness", "E": "Extrovertion",
          "A": "Agreeableness", "N": "Neuroticism"}
METRICS = ["accuracy", "f1", "precision", "recall"]

device = MV.device


# ------------------------------------------------------------------ graphs
def merged_words(text):
    """Word strings aligned 1:1 with MV.string_components_embeddings output."""
    words = []
    for t in MV.tokenizer.tokenize(text)[:510]:
        if t.startswith("##") and words:
            words[-1] += t[2:]
        else:
            words.append(t)
    return words


def build_graph(doc, sentences):
    """Document - sentence - word graph with cosine-similarity edge weights."""
    G = nx.Graph()
    G.add_node("document_0", feature=MV.string_embedding(doc))
    for i, sent in enumerate(sentences):
        words = merged_words(sent)
        if not words:
            continue
        embs = MV.string_components_embeddings(sent)
        if len(embs) != len(words):
            continue
        sid = f"sentence_{i}"
        G.add_node(sid, feature=MV.string_embedding(sent))
        G.add_edge("document_0", sid)
        for w, e in zip(words, embs):
            if w not in G:
                G.add_node(w, feature=e)
            G.add_edge(sid, w)
    for u, v in G.edges():
        a, b = G.nodes[u]["feature"], G.nodes[v]["feature"]
        G[u][v]["similarity"] = max(0.0, torch.cosine_similarity(a, b, dim=0).item())
    return G


def get_graphs(texts):
    if os.path.exists("graphs.pt"):
        return torch.load("graphs.pt", weights_only=False)
    segs = segment([t.lower() for t in texts])
    graphs = [build_graph(d, s) for d, s, _ in tqdm(segs, desc="Building graphs")]
    data = convert_nx_to_pyg(graphs)
    torch.save(data, "graphs.pt")
    return data


# ------------------------------------------------------------------ protocol
def split3(y, seed):
    """Stratified 70/10/20 train/val/test indices."""
    idx = np.arange(len(y))
    tr, rest = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=seed).split(idx, y))
    va, te = next(StratifiedShuffleSplit(1, test_size=2/3, random_state=seed).split(rest, y[rest]))
    return tr, rest[va], rest[te]


def with_label(d, yi):
    c = copy.copy(d)
    c.y = torch.tensor([float(yi)])
    return c


def run_one(data, y, trait, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr, va, te = split3(y, seed)
    np.savez(f"splits/{trait}_seed{seed}.npz", train=tr, val=va, test=te)

    def loader(ids, shuffle):
        return DataLoader([with_label(data[i], y[i]) for i in ids], batch_size=BATCH, shuffle=shuffle)

    train_loader, val_loader, test_loader = loader(tr, True), loader(va, False), loader(te, False)

    model = TFConv(data[0].x.shape[1], dropout=DROPOUT).to(device)
    model.apply(init_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    crit = nn.BCEWithLogitsLoss()

    best_acc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for b in train_loader:
            b = b.to(device)
            opt.zero_grad()
            loss = crit(model(b).view(-1), b.y.view(-1).float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # model selection: validation set only
        val = evaluate(model, val_loader, crit)
        if val["accuracy"] > best_acc:
            best_acc, best_epoch = val["accuracy"], epoch
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}

    # final evaluation: test set, once
    model.load_state_dict(best_state)
    m = evaluate(model, test_loader, crit)
    m["best_epoch"] = best_epoch
    return m


# ------------------------------------------------------------------ main
def main():
    os.makedirs("splits", exist_ok=True)
    df = pd.read_csv("data/essays.csv")
    data = get_graphs(df["Essay Text"].tolist())

    rows = []
    for trait, col in TRAITS.items():
        y = df[col].astype(int).values
        for seed in SEEDS:
            m = run_one(data, y, trait, seed)
            rows.append(dict(trait=trait, seed=seed, best_epoch=m["best_epoch"],
                             **{k: 100 * m[k] for k in METRICS}))
            print(trait, seed, {k: round(100 * m[k], 2) for k in METRICS})
            pd.DataFrame(rows).to_csv("results_seeds.csv", index=False)

    res = pd.DataFrame(rows)
    mean = res.groupby("trait")[METRICS].mean().loc[list(TRAITS)]
    std = res.groupby("trait")[METRICS].std().loc[list(TRAITS)]
    per_seed = res.groupby("seed")[METRICS].mean()

    lines = [f"\\textbf{{{t}}} & "
             + " & ".join(f"{mean.loc[t, c]:.2f} $\\pm$ {std.loc[t, c]:.2f}" for c in METRICS)
             + r" \\" for t in TRAITS]
    lines += [r"\midrule", r"\textbf{Average} & " + " & ".join(
        f"\\textbf{{{per_seed[c].mean():.2f}}} $\\pm$ {per_seed[c].std():.2f}" for c in METRICS) + r" \\"]
    with open("results_main.tex", "w") as f:
        f.write("\n".join(lines))
    print(res.groupby("trait")[METRICS].mean().round(2))


if __name__ == "__main__":
    main()
