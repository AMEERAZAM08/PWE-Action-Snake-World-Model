from snakewm.models.cnn_gru import CNNGRUWorldModel
from snakewm.models.copy_last import ActionBlindWorldModel, CopyLastWorldModel
from snakewm.models.privileged import PrivilegedWorldModel
from snakewm.models.pwe_action import PWEActionWorldModel

MODELS = {
    "copy_last": CopyLastWorldModel,
    "action_blind": ActionBlindWorldModel,
    "cnn_gru": CNNGRUWorldModel,
    "privileged": PrivilegedWorldModel,
    "pwe": PWEActionWorldModel,
}


def build_model(name: str, cfg):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}. Choose from {sorted(MODELS)}")
    return MODELS[name](cfg)
