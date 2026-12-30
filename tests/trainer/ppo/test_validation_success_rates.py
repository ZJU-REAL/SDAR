# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise validation with synthetic trajectories and the real rollout aggregation."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.multi_turn_rollout import TrajectoryCollector
from agent_system.reward_manager import EpisodeRewardManager
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _validate(batches):
    """Each input row describes a (data source, terminal outcome, active steps) trajectory."""
    config = OmegaConf.create(
        {
            "algorithm": {"filter_groups": {"enable": False}},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1, "do_sample": False}}},
            "reward_model": {"enable": False},
        }
    )
    tokenizer = Mock(eos_token_id=2, pad_token_id=0)
    tokenizer.decode.return_value = ""
    collector = TrajectoryCollector(config, tokenizer)
    envs = SearchEnvironmentManager(None, None, config)
    prompts, rollouts = [], []
    for idx, batch in enumerate(batches):
        sources, wins, lengths = zip(*batch)
        prompts.append(
            {
                "input_ids": torch.ones(len(batch), 1, dtype=torch.long),
                "attention_mask": torch.ones(len(batch), 1, dtype=torch.long),
                "position_ids": torch.zeros(len(batch), 1, dtype=torch.long),
                "data_source": np.array(sources, dtype=object),
                "raw_prompt_ids": np.zeros(len(batch), dtype=object),
            }
        )
        ids = np.array([f"{idx}-{i}" for i in range(len(batch))], dtype=object)
        steps, infos = [], []
        for uid, (source, won, length) in zip(ids, batch):
            steps.append(
                [
                    {
                        "traj_uid": uid,
                        "active_masks": True,
                        "data_source": source,
                        "prompts": torch.ones(1, dtype=torch.long),
                        "responses": torch.ones(1, dtype=torch.long),
                        "attention_mask": torch.ones(2, dtype=torch.long),
                    }
                    for _ in range(length)
                ]
            )
            infos.append([{"data_source": source, "won": won}] * length)
        success = envs.success_evaluator(total_batch_list=steps, total_infos=infos)
        rollouts.append((steps, np.array(wins), np.array(lengths), success, ids, np.zeros(len(batch))))
    collector.vanilla_multi_turn_loop = Mock(side_effect=rollouts)
    trainer = Mock(
        config=config,
        tokenizer=tokenizer,
        val_dataloader=prompts,
        traj_collector=collector,
        val_envs=envs,
        val_reward_fn=EpisodeRewardManager(tokenizer, num_examine=0),
    )
    return RayPPOTrainer._validate(trainer)


def test_source_counts_exclude_other_sources():
    # In #60 only 124 of the first 512 trajectories contribute to Bamboogle.
    other = [("other", 0, 1)] * 388
    questions = [("bamboogle", int(i < 40 or i == 124), 1) for i in range(125)]
    for batches in ([other + questions[:-1], questions[-1:]], [other, questions]):
        metrics = _validate(batches)
        assert metrics["val/bamboogle_success_rate"] == pytest.approx(41 / 125)
        assert metrics["val/other_success_rate"] == 0
        assert metrics["val/success_rate"] == pytest.approx(41 / 513)


@pytest.mark.parametrize("lengths", [(1, 4), (4, 1)])
def test_success_rates_ignore_trajectory_lengths(lengths):
    metrics = _validate([[("bamboogle", 1, lengths[0])], [("bamboogle", 0, lengths[1])]])
    assert metrics["val/success_rate"] == pytest.approx(0.5)
    assert metrics["val/bamboogle_success_rate"] == pytest.approx(0.5)
