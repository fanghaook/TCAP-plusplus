"""ms-swift plugin for the TCAP++ trainer."""

import sys
from pathlib import Path

from swift.trainers.trainer_factory import TrainerFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcappp.trainer import GuardedAttentionTrainer as BaseTrainer


class GuardedAttentionTrainer(BaseTrainer):
    image_token = "<image>"
    image_end_token = "<image>"
    turn_end_token = "<|eot_id|>"


TrainerFactory.TRAINER_MAPPING["causal_lm"] = "guard.GuardedAttentionTrainer"
