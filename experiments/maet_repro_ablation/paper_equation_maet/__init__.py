"""Paper-equation MAET variant (reproducibility ablation, condition 3 & 4)."""
from experiments.maet_repro_ablation.paper_equation_maet.model import (
    PaperEquationMAET,
    build_paper_equation_maet,
)
from experiments.maet_repro_ablation.paper_equation_maet.embedding import (
    PaperMultiViewEmbedding,
)

__all__ = [
    "PaperEquationMAET",
    "build_paper_equation_maet",
    "PaperMultiViewEmbedding",
]
