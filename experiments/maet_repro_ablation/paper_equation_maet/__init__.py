# The paper-equation MAET variant, used by conditions 3 and 4 of the
# reproducibility ablation.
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
