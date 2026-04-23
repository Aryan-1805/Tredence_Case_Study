"""
Self-Pruning Neural Network for CIFAR-10 Classification
Tredence AI Engineering Internship – Case Study Solution

Author: [Your Name]
Description:
    Implements a feed-forward neural network with learnable "gate" parameters
    that encourage weight sparsity during training (no post-training pruning).
    Uses L1 regularization on sigmoid gates to drive weak connections to zero.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

# ─────────────────────────────────────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer augmented with learnable gate parameters.

    For each weight w_ij, a scalar gate g_ij ∈ (0, 1) is learned.
    The effective weight used in the forward pass is:
        pruned_weight = weight * sigmoid(gate_score)

    When gate_score → -∞, sigmoid(gate_score) → 0, effectively pruning the weight.
    The L1 sparsity loss penalises large gate values, pushing them toward 0.

    Gradients flow through both `weight` and `gate_scores` via autograd,
    since all operations (sigmoid, element-wise multiply, F.linear) are
    differentiable.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias — same as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores: same shape as weight, registered as a parameter so the
        # optimiser updates them alongside weights.
        # Initialised to 0 → sigmoid(0) = 0.5 (all gates half-open at start)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming initialisation for the weight (good default for ReLU nets)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Map gate_scores ∈ ℝ → gates ∈ (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)           # shape: (out, in)

        # Step 2: Element-wise gating of weights
        pruned_weights = self.weight * gates              # shape: (out, in)

        # Step 3: Standard affine transformation using pruned weights
        # F.linear computes: x @ pruned_weights.T + bias
        # Gradients flow back through gates → gate_scores via chain rule.
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Returns the current gate values (detached) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_fraction(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below `threshold` (i.e., effectively pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A feed-forward network for CIFAR-10 (32×32 RGB → 10 classes).
    All linear layers are PrunableLinear so every weight has a learnable gate.
    """

    def __init__(self):
        super().__init__()
        # Input: 3 × 32 × 32 = 3072 features
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512,  256)
        self.fc4 = PrunableLinear(256,  10)

        self.dropout = nn.Dropout(p=0.3)
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)           # flatten
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def prunable_layers(self):
        """Iterator over all PrunableLinear layers in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values across every PrunableLinear layer.

        L1 penalty on sigmoid outputs encourages gates to be exactly 0
        (see Report for the mathematical intuition). This is the sum,
        not the mean, so λ must be tuned relative to network size.
        """
        total = torch.tensor(0.0, requires_grad=True)
        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            total = total + gates.abs().sum()   # gates ≥ 0, so |g| = g
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Global fraction of gates below threshold across the whole network."""
        pruned = total = 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            pruned += (gates < threshold).sum().item()
            total  += gates.numel()
        return pruned / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128, data_dir: str = "./data"):
    """Download and return CIFAR-10 train / test DataLoaders."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam: float):
    """Run one training epoch. Returns (avg_total_loss, avg_cls_loss, avg_sp_loss)."""
    model.train()
    total_loss = cls_loss_sum = sp_loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits = model(images)

        # Classification loss (cross-entropy)
        cls_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation (L1 on gates)
        sp_loss = model.sparsity_loss()

        # Total loss = cross-entropy + λ * L1-gates
        loss = cls_loss + lam * sp_loss

        loss.backward()
        optimizer.step()

        total_loss  += loss.item()
        cls_loss_sum += cls_loss.item()
        sp_loss_sum  += sp_loss.item()

    n = len(loader)
    return total_loss / n, cls_loss_sum / n, sp_loss_sum / n


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns top-1 test accuracy (0–100 %)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


def train_and_evaluate(lam: float, epochs: int, device, train_loader, test_loader,
                        verbose: bool = True):
    """
    Full training run for a given λ.
    Returns (final_test_accuracy, sparsity_level, all_gate_values_flat).
    """
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Training with λ = {lam}")
        print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        total_l, cls_l, sp_l = train_one_epoch(
            model, train_loader, optimizer, device, lam)
        scheduler.step()

        if verbose and (epoch % 5 == 0 or epoch == 1):
            sparsity = model.overall_sparsity() * 100
            acc = evaluate(model, test_loader, device)
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {total_l:.4f} (cls={cls_l:.4f}, sp={sp_l:.2f}) | "
                  f"Acc: {acc:.2f}% | Sparsity: {sparsity:.1f}%")

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity() * 100

    # Collect all gate values for plotting
    all_gates = []
    for layer in model.prunable_layers():
        all_gates.append(layer.get_gates().cpu().numpy().ravel())
    all_gates_flat = np.concatenate(all_gates)

    if verbose:
        print(f"\n  ✓ Final Test Accuracy : {final_acc:.2f}%")
        print(f"  ✓ Final Sparsity Level: {final_sparsity:.2f}%")

    return final_acc, final_sparsity, all_gates_flat, model


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(all_gates: np.ndarray, lam: float, acc: float,
                            sparsity: float, save_path: str):
    """
    Histogram of final gate values.
    A successful pruning shows a large spike near 0 and a smaller cluster near 1.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(all_gates, bins=100, color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(
        f"Gate Value Distribution  |  λ={lam}  |  "
        f"Acc={acc:.1f}%  |  Sparsity={sparsity:.1f}%",
        fontsize=12
    )
    ax.axvline(x=0.01, color='red', linestyle='--', linewidth=1.5,
               label='Prune threshold (0.01)')
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ✓ Plot saved → {save_path}")


def plot_comparison(results: list, save_path: str):
    """Bar chart comparing accuracy and sparsity across λ values."""
    lambdas   = [str(r['lambda']) for r in results]
    accs      = [r['accuracy']  for r in results]
    sparsities = [r['sparsity'] for r in results]

    x = np.arange(len(lambdas))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width/2, accs,      width, label='Test Accuracy (%)',
                    color='steelblue', alpha=0.85)
    bars2 = ax2.bar(x + width/2, sparsities, width, label='Sparsity (%)',
                    color='darkorange', alpha=0.85)

    ax1.set_xlabel("Lambda (λ)", fontsize=13)
    ax1.set_ylabel("Test Accuracy (%)", color='steelblue', fontsize=12)
    ax2.set_ylabel("Sparsity Level (%)", color='darkorange', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lambdas)
    ax1.set_title("Accuracy vs Sparsity Trade-off across λ values", fontsize=13)
    ax1.set_ylim(0, 100)
    ax2.set_ylim(0, 100)

    # Add value labels
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}", ha='center', va='bottom', fontsize=9)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ✓ Comparison plot saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Config ────────────────────────────────────────────────────────────────
    EPOCHS     = 2          # Running 2 epochs for quick output generation
    BATCH_SIZE = 128
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # low / medium / high sparsity pressure
    OUTPUT_DIR = "./outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

    results = []
    best_gates   = None
    best_lam     = None
    best_acc     = -1

    for lam in LAMBDAS:
        acc, sparsity, all_gates, model = train_and_evaluate(
            lam=lam,
            epochs=EPOCHS,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
        )
        results.append({"lambda": lam, "accuracy": acc, "sparsity": sparsity})

        # Save per-λ gate distribution plot
        plot_gate_distribution(
            all_gates, lam, acc, sparsity,
            save_path=os.path.join(OUTPUT_DIR, f"gate_dist_lambda_{lam}.png")
        )

        # Track best model (highest accuracy) for summary plot
        if acc > best_acc:
            best_acc   = acc
            best_gates = all_gates
            best_lam   = lam

    # ── Print summary table ────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'Lambda':<12} {'Test Accuracy':>14} {'Sparsity (%)':>14}")
    print("-"*55)
    for r in results:
        print(f"{r['lambda']:<12} {r['accuracy']:>13.2f}% {r['sparsity']:>13.2f}%")
    print("="*55)

    # ── Comparison plot ────────────────────────────────────────────────────
    plot_comparison(results, save_path=os.path.join(OUTPUT_DIR, "lambda_comparison.png"))

    # ── Best-model gate distribution ───────────────────────────────────────
    best_result = next(r for r in results if r['lambda'] == best_lam)
    plot_gate_distribution(
        best_gates, best_lam, best_result['accuracy'], best_result['sparsity'],
        save_path=os.path.join(OUTPUT_DIR, "best_model_gate_dist.png")
    )

    print("\nAll outputs saved to ./outputs/")


if __name__ == "__main__":
    main()
