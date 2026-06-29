import os

from .gere_trainer import GeReTrainer


class GeReTrustTrainer(GeReTrainer):
    def __init__(self, *args, replay_data_file=None, replay_dataset_name="TrustRetentionMixed8020",
                 replay_num_samples=1000, **kwargs):
        current_dir = os.path.dirname(__file__)
        if replay_data_file is None:
            replay_data_file = os.path.join(
                current_dir,
                "trustworthy",
                "trust_retention_mixed_80_20_1k.jsonl",
            )

        super().__init__(
            *args,
            replay_data_file=replay_data_file,
            replay_dataset_name=replay_dataset_name,
            replay_num_samples=replay_num_samples,
            **kwargs,
        )
