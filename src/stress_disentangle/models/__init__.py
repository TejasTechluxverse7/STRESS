"""Model architectures: classical baselines, deep sequence baselines, activity-physiology, and counterfactual disentanglement."""

from .activity_physiology import ActivityPhysiologyPredictor
from .classical_baselines import ClassicalBaselineSuite
from .deep_baselines import CNNLSTMModel, DeepBaselineTrainer, PhysioTransformerModel, Res1DCNNModel
from .disentangled_model import CounterfactualDisentanglementNet, DisentangledTrainer
from .residuals import compute_physiological_residuals
from .shortcut_baselines import ShortcutAuditModel, build_protocol_position_features

__all__ = [
    "ClassicalBaselineSuite",
    "Res1DCNNModel",
    "CNNLSTMModel",
    "PhysioTransformerModel",
    "DeepBaselineTrainer",
    "ActivityPhysiologyPredictor",
    "compute_physiological_residuals",
    "CounterfactualDisentanglementNet",
    "DisentangledTrainer",
    "ShortcutAuditModel",
    "build_protocol_position_features",
]
