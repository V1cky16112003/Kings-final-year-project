"""
Temporal-context features for Feature A (within-block first-order delta).

DE-EEG windows within the same clip are temporally consecutive (LDS-smoothed),
so the first-order difference w[t] - w[t-1] encodes the direction of emotional
change.  We compute this within each block, zeroing the boundary window (first
window of each block), so the block-level train/test split semantics are
preserved — no cross-block information is introduced.

The augmented feature is [eeg_norm, delta_eeg] → shape (N, 2*D).
"""

import numpy as np


def compute_temporal_delta(eeg_norm: np.ndarray, block_ids: np.ndarray) -> np.ndarray:
    """Augment EEG windows with within-block first-order temporal delta.

    Args:
        eeg_norm: (N, D) z-scored EEG features.
        block_ids: (N,) integer block IDs; same block = same contiguous temporal
                   group (assigned in order by build_block_ids, so indices within
                   a block are already sorted ascending).

    Returns:
        (N, 2*D) array: [eeg_norm | delta_eeg] concatenated along axis 1.
        The first window of every block has delta=0 (no prior window in that
        block).
    """
    delta = np.zeros_like(eeg_norm)
    for bid in np.unique(block_ids):
        idxs = np.where(block_ids == bid)[0]
        if len(idxs) > 1:
            delta[idxs[1:]] = eeg_norm[idxs[1:]] - eeg_norm[idxs[:-1]]
    return np.concatenate([eeg_norm, delta], axis=1)
