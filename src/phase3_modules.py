"""Phase 3 independent auxiliary AI module interfaces (post-Phase 1/2 extensions).

Design Principles:
    1. Each capability is an independent, modality-specific module.
    2. Modules MUST NOT be trained or evaluated without appropriate labelled
       datasets for that modality and label taxonomy.
    3. RGB imagery CANNOT independently confirm thermal signatures; the thermal
       module explicitly enforces thermal sensor input rather than RGB arrays.
    4. All modules are advisory and completely decoupled from Pixhawk flight
       control.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class ModuleCapabilitySpec:
    name: str
    modality: str
    classes: tuple[str, ...]
    recommended_datasets: tuple[str, ...]
    trained: bool = False
    notes: str = ""


@dataclass(slots=True)
class AuxiliaryPrediction:
    module_name: str
    modality: str
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BasePhase3Module(ABC):
    """Base interface for independent Phase 3 disaster/survivor modules."""

    spec: ModuleCapabilitySpec

    def ensure_ready(self) -> None:
        if not self.spec.trained:
            raise RuntimeError(
                f"Module '{self.spec.name}' is not trained. Provide a labelled "
                f"{self.spec.modality} dataset from {self.spec.recommended_datasets} "
                "before enabling inference."
            )

    @abstractmethod
    def predict(self, inputs: Any) -> list[AuxiliaryPrediction]:
        """Run modality-specific inference once trained weights are loaded."""


class PostureClassifierModule(BasePhase3Module):
    """Posture recognition on cropped/tracked person boxes: standing, sitting, lying_down."""

    spec = ModuleCapabilitySpec(
        name="posture_classifier",
        modality="rgb_person_crop_or_pose",
        classes=("standing", "sitting", "lying_down"),
        recommended_datasets=("SARD", "Okutama-Action", "Aerial-Pose labelled crops"),
        trained=False,
        notes="Takes Phase 1/2 person crops or keypoints; never guesses without posture labels.",
    )

    def predict(self, inputs: np.ndarray) -> list[AuxiliaryPrediction]:
        self.ensure_ready()
        return []


class DistressGestureModule(BasePhase3Module):
    """Temporal/keypoint distress gesture detector: raised_arms, waving, call_for_help."""

    spec = ModuleCapabilitySpec(
        name="distress_gesture",
        modality="rgb_temporal_sequence_or_pose",
        classes=("raised_arms", "waving", "visible_call_for_help"),
        recommended_datasets=("Okutama-Action", "UAV-Human", "Annotated SAR gesture clips"),
        trained=False,
        notes="Requires temporal window or pose sequence across tracked frames.",
    )

    def predict(self, inputs: list[np.ndarray]) -> list[AuxiliaryPrediction]:
        self.ensure_ready()
        return []


class ThermalSignatureModule(BasePhase3Module):
    """Thermal hotspot detector for actual thermal camera imagery ONLY."""

    spec = ModuleCapabilitySpec(
        name="thermal_signature",
        modality="thermal_ir",
        classes=("possible_human_heat_signature",),
        recommended_datasets=("FLIR ADAS/Thermal", "HIT-UAV Thermal", "LLVIP"),
        trained=False,
        notes="Strictly requires 1-channel radiometric/thermal imagery; RGB input is rejected.",
    )

    def validate_thermal_frame(self, frame: np.ndarray, is_thermal_sensor: bool = False) -> None:
        if not is_thermal_sensor:
            raise ValueError(
                "RGB imagery cannot independently confirm thermal signatures. "
                "Pass actual thermal camera frames with is_thermal_sensor=True."
            )
        if frame.ndim == 3 and frame.shape[2] == 3:
            raise ValueError(
                "Expected single-channel thermal matrix (H, W) or (H, W, 1); "
                "got 3-channel RGB-shaped array."
            )

    def predict(
        self, frame: np.ndarray, is_thermal_sensor: bool = False
    ) -> list[AuxiliaryPrediction]:
        self.validate_thermal_frame(frame, is_thermal_sensor=is_thermal_sensor)
        self.ensure_ready()
        return []


class AudioDistressModule(BasePhase3Module):
    """Audio event classifier for shouting, calls_for_help, and tapping."""

    spec = ModuleCapabilitySpec(
        name="audio_distress",
        modality="audio_waveform",
        classes=("shouting", "call_for_help", "tapping"),
        recommended_datasets=("ESC-50 / AudioSet subsets", "SAR microphone recordings"),
        trained=False,
        notes="Requires onboard/tethered directional audio filtered for rotor noise.",
    )

    def predict(self, waveform: np.ndarray, sample_rate_hz: int = 16000) -> list[AuxiliaryPrediction]:
        if waveform.ndim not in (1, 2) or sample_rate_hz <= 0:
            raise ValueError("Invalid audio waveform or sample rate.")
        self.ensure_ready()
        return []


class DisasterHazardModule(BasePhase3Module):
    """Aerial hazard detector: fire, smoke, floodwater, rubble, collapsed_structure."""

    spec = ModuleCapabilitySpec(
        name="disaster_hazard",
        modality="rgb_aerial_frame",
        classes=("fire", "smoke", "floodwater", "rubble", "collapsed_structure"),
        recommended_datasets=("RescueNet", "FloodNet", "FLAME / D-Fire"),
        trained=False,
        notes="Keep separate from person detector to avoid degrading small-person recall.",
    )

    def predict(self, frame: np.ndarray) -> list[AuxiliaryPrediction]:
        self.ensure_ready()
        return []
