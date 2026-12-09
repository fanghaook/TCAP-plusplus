"""ms-swift plugin for the TCAP++ trainer."""

import sys
from pathlib import Path

from swift.trainers.trainer_factory import TrainerFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcappp.trainer import GuardedAttentionTrainer


TrainerFactory.TRAINER_MAPPING["causal_lm"] = "guard.GuardedAttentionTrainer"
