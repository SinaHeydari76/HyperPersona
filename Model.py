"""
HyperPersona: model and utilities.
    Part 1: NetworkX graphs to PyTorch Geometric Data objects
    Part 2: Model definition
    Part 3: Utility functions
"""

import torch
from torch_geometric.nn import TransformerConv, global_add_pool
from torch_geometric.data import Data
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


# ==============================================================
# Part 1: NetworkX graphs to PyTorch Geometric Data objects
# ==============================================================
def convert_nx_to_pyg(graphs, labels=None):
    """
    Converts hierarchical NetworkX graphs (document, sentences, words)
    into PyTorch Geometric Data objects.

    Each node needs a 'feature' tensor. Each edge may have a 'similarity' float.

    Returns a list of Data objects with:
        x          : node features [num_nodes, feature_dim]
        edge_index : edge pairs [2, num_edges]
        edge_attr  : edge weights [num_edges, 1]
        y          : label (if provided)
    """
    pyg_data_list = []

    for idx, G in enumerate(graphs):
        node_map = {old: new for new, old in enumerate(G.nodes())}
        x = torch.stack([G.nodes[n]['feature'].float() for n in G.nodes()])

        edge_index = torch.tensor(
            [[node_map[u], node_map[v]] for u, v in G.edges()],
            dtype=torch.long
        ).t().contiguous()

        edge_attr = torch.tensor(
            [[G[u][v].get('similarity', 0.0)] for u, v in G.edges()],
            dtype=torch.float
        )
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_attr = torch.cat([edge_attr, edge_attr], dim=0)

        y = torch.tensor([labels[idx]], dtype=torch.float) if labels is not None else None

        pyg_data_list.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y))

    return pyg_data_list


# ==============================================================
# Part 2: Model definition
# ==============================================================
class TFConv(torch.nn.Module):
    """
    Feature-selective Transformer-based graph encoder:
    Gumbel feature mask, two TransformerConv layers with residual projections,
    additive pooling and a feedforward classification head.
    """
    def __init__(self, in_channels, num_labels=1, dropout=0.3, temperature=0.5):
        super().__init__()
        self.temperature = temperature

        # Trainable feature selection logits
        self.feature_logits = torch.nn.Parameter(torch.zeros(in_channels))

        self.gnn1 = TransformerConv(in_channels, 128, heads=2, concat=False, edge_dim=1, dropout=dropout)
        self.gnn2 = TransformerConv(128, 64, heads=1, concat=False, edge_dim=1, dropout=dropout)

        self.proj1 = torch.nn.Linear(in_channels, 128)
        self.ln1 = torch.nn.LayerNorm(128)
        self.proj2 = torch.nn.Linear(128, 64)
        self.ln2 = torch.nn.LayerNorm(64)

        self.cls_head = torch.nn.Sequential(
            torch.nn.Linear(64, 16),
            torch.nn.LayerNorm(16),
            torch.nn.Dropout(dropout),
            torch.nn.Sigmoid(),
            torch.nn.Linear(16, num_labels)
        )

        self.pool = global_add_pool
        self.activation_sigmoid = torch.nn.Sigmoid()

    def sample_hard_mask(self, deterministic=False):
        """Binary feature mask: Gumbel-sigmoid in training, threshold at inference."""
        if deterministic:
            return (torch.sigmoid(self.feature_logits) > 0.5).float()
        gumbel = -torch.log(-torch.log(torch.rand_like(self.feature_logits) + 1e-9) + 1e-9)
        y_soft = torch.sigmoid((self.feature_logits + gumbel) / self.temperature)
        y_hard = (y_soft > 0.5).float()
        return y_hard + (y_soft - y_soft.detach())

    def forward(self, batch, deterministic=False):
        x, edge_index, edge_attr, batch_idx = batch.x, batch.edge_index, batch.edge_attr, batch.batch

        x = x * self.sample_hard_mask(deterministic=deterministic)

        x = self.activation_sigmoid(self.ln1(self.gnn1(x, edge_index, edge_attr) + self.proj1(x)))
        x = self.activation_sigmoid(self.ln2(self.gnn2(x, edge_index, edge_attr) + self.proj2(x)))

        return self.cls_head(self.pool(x, batch_idx))


# ==============================================================
# Part 3: Utility functions
# ==============================================================
def init_weights(m):
    """Xavier initialization for linear layers."""
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)


@torch.no_grad()
def evaluate(model, loader, criterion, deterministic=True):
    """Mean loss, accuracy, precision, recall and F1 on a validation or test loader."""
    model.eval()
    device = next(model.parameters()).device
    total_loss, all_preds, all_labels = 0, [], []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch, deterministic=deterministic).view(-1)
        targets = batch.y.view(-1).float()

        total_loss += criterion(out, targets).item()
        all_preds.append((torch.sigmoid(out) > 0.5).float().cpu())
        all_labels.append(targets.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0)
    }
