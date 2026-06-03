import torch
import torch.nn as nn

from src.models.graph_encoder import DynamicGraphEncoder
from src.models.maet.maet import Fusion


def eeg_vector_to_nodes(eeg: torch.Tensor, num_bands: int = 5, num_channels: int = 62) -> torch.Tensor:
    """Map a band-major EEG DE vector (B, num_bands*num_channels) to graph nodes.

    SEED-VII features are flattened from (T, 5, 62) as band*62 + channel, so we
    reshape to (B, num_bands, num_channels) then transpose to put channels first:
    (B, num_channels, num_bands) — one node per electrode, num_bands features each.
    """
    b = eeg.shape[0]
    x = eeg.view(b, num_bands, num_channels)          # (B, 5, 62)
    x = x.permute(0, 2, 1).contiguous()               # (B, 62, 5)
    return x


class GnnEyeModel(nn.Module):
    """Probe-grade GNN(EEG) + MLP(Eye) model with MAET-compatible interface.

    NOTE: this is a probe to test whether a GNN EEG encoder beats MAET's flat
    encoder on raw accuracy. It is NOT the final Phase-B architecture.
    """

    def __init__(self, eeg_dim: int = 310, eye_dim: int = 33, num_classes: int = 7,
                 embed_dim: int = 64, num_channels: int = 62, num_bands: int = 5,
                 gnn_hidden: int = 128, gnn_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        assert eeg_dim == num_channels * num_bands, \
            f"eeg_dim {eeg_dim} != num_channels*num_bands {num_channels*num_bands}"
        self.num_channels = num_channels
        self.num_bands = num_bands

        self.eeg_encoder = DynamicGraphEncoder(
            num_channels=num_channels,
            node_feature_dim=num_bands,
            hidden_dim=gnn_hidden,
            num_gcn_layers=gnn_layers,
            dropout=dropout,
            learnable_adjacency=True,
            use_dual_attention=True,
            num_frequency_bands=num_bands,
        )
        self.eeg_proj = nn.Linear(gnn_hidden, embed_dim)

        self.eye_encoder = nn.Sequential(
            nn.Linear(eye_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

        self.fusion = Fusion(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, eeg=None, eye=None, **kwargs):
        nodes = eeg_vector_to_nodes(eeg, self.num_bands, self.num_channels)  # (B,62,5)
        eeg_embed = self.eeg_proj(self.eeg_encoder(nodes)["embedding"])      # (B, embed_dim)
        eye_embed = self.eye_encoder(eye)                                    # (B, embed_dim)
        fused = self.fusion(eeg_embed, eye_embed)                            # (B, embed_dim)
        logits = self.head(fused)                                           # (B, num_classes)
        probs = torch.softmax(logits, dim=-1)
        return {"logits": logits, "probs": probs}


def build_gnn_eye_model(config: dict) -> GnnEyeModel:
    """Factory mirroring build_maet(config) so it slots into the probe runner."""
    m = config.get("model", {})
    d = config.get("dataset", {})
    return GnnEyeModel(
        eeg_dim=m.get("eeg_dim", 310),
        eye_dim=m.get("eye_dim", 33),
        num_classes=d.get("num_classes", 7),
        embed_dim=m.get("embed_dim", 64),
        num_channels=m.get("num_channels", 62),
        num_bands=m.get("num_bands", 5),
        gnn_hidden=m.get("gnn_hidden", 128),
        gnn_layers=m.get("gnn_layers", 3),
        dropout=m.get("dropout", 0.3),
    )
