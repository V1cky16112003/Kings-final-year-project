import numpy as np, pytest, torch
from experiments.ia_maet.run_dual_protocol import run_variant_one_subject

def _subj():
    T = 3
    eeg = np.random.randn(80*T,310).astype("float32")
    eye = np.random.randn(80*T,33).astype("float32")
    vids = np.repeat(np.arange(1,81), T)
    labels = (vids % 7).astype("int64")
    folds = ((vids-1) % 20 // 5).astype("int64")
    inten = np.random.rand(80*T).astype("float32")
    return {"subject_id":"1","eeg":eeg,"eye":eye,"labels":labels,
            "fold_ids":folds,"video_ids":vids,"intensity":inten}

_CFG = {"model":{"embed_dim":32,"num_views":5,"num_heads":4,"depth":3,
                 "mlp_ratio":4.0,"num_classes":7,"eeg_dim":310,"eye_dim":33},
        "training":{"epochs":1,"batch_size":16,"learning_rate":1e-4,
                    "weight_decay":0.01,"num_workers":0,"use_amp":False,
                    "warmup_epochs":0,"patience":5}}

@pytest.mark.parametrize("variant", ["baseline", "iw_loss", "aux_head", "iw_aux"])
def test_both_protocols_return_accuracy(variant):
    r = run_variant_one_subject(_subj(), _CFG, torch.device("cpu"),
                                variant=variant, block_size=44, seed=42)
    assert 0.0 <= r["honest"] <= 1.0
    assert 0.0 <= r["leaky"] <= 1.0
