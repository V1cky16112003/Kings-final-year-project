# Temporal-context features for feature A, the within-block first-order delta.
#
# DE-EEG windows inside the same clip are temporally consecutive and
# LDS-smoothed, so the first-order difference w[t] - w[t-1] carries the
# direction of emotional change.
#
# The delta is computed within each block, with the first window of every block
# zeroed. That boundary handling is the important part: it keeps the
# block-level train/test split semantics intact, so no information crosses a
# block boundary.
#
# The augmented feature is [eeg_norm, delta_eeg], shape (N, 2*D).

import numpy as np


def compute_temporal_delta(eeg_norm: np.ndarray, block_ids: np.ndarray) -> np.ndarray:
    # Augment the EEG windows with a within-block first-order temporal delta.
    #
    # Args:
    #     eeg_norm: (N, D) z-scored EEG features.
    #     block_ids: (N,) integer block IDs. Windows sharing a block are one
    #                contiguous temporal group. build_block_ids assigns them in
    #                order, so indices within a block already run ascending.
    #
    # Returns an (N, 2*D) array, [eeg_norm | delta_eeg] concatenated along axis
    # 1. The first window of each block gets delta=0, since there is no prior
    # window inside that block to difference against.
    delta = np.zeros_like(eeg_norm)
    for bid in np.unique(block_ids):
        idxs = np.where(block_ids == bid)[0]
        if len(idxs) > 1:
            delta[idxs[1:]] = eeg_norm[idxs[1:]] - eeg_norm[idxs[:-1]]
    return np.concatenate([eeg_norm, delta], axis=1)
