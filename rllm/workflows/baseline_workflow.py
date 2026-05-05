from typing import List, Dict, Type, Optional

import numpy as np

from rllm.engine.rollout import ModelOutput, RolloutEngine
from rllm.environments.base.base_env import BaseEnv
from rllm.agents.agent import Episode, Step, Trajectory
from rllm.workflows.workflow import Workflow


class BaselineWorkflow(Workflow):
    def __init__(
        self,
        rollout_engine: RolloutEngine,
        env_cls: Type[BaseEnv] = BaseEnv,
        env_args: Optional[Dict] = None,
        use_length_reward: bool = False,
        use_format_reward: bool = False,
        max_response_length: int = 1024,
        **kwargs
    ):
        super().__init__(rollout_engine, **kwargs)
        self.env_cls = env_cls
        self.env_args = env_args or {}
        self.env = self.env_cls(**self.env_args)
        self.use_length_reward = use_length_reward
        self.use_format_reward = use_format_reward
        self.max_response_length = max_response_length

    def _length_reward(self, length: int, ratio: float = 0.5) -> float:
        if self.use_length_reward:
            threshold = ratio * self.max_response_length
            if length <= threshold:
                return 0.0
            elif threshold < length <= self.max_response_length:
                return -(length - threshold) / (self.max_response_length - threshold)
            else:
                return -1.0
        else:
            return 0.0

    def _format_reward(self, format: bool) -> float:
        if self.use_format_reward:
            if format:
                return 0.0
            else:
                return -1.0
        else:
            return 0.0

    def _clip_reward(self, reward: float, lower: float = -1.0, upper: float = 1.0) -> float:
        return min(max(reward, lower), upper)

    async def run(self, task: Optional[Dict] = None, uid: Optional[str] = None, **kwargs) -> Episode:
        self.reset(task, uid)
        steps: List[Step] = []
        observation, information = await self.run_in_executor(self.env.reset, self.task)
        done = False

        while not done:
            prompt = f"{information['description']}\n{information['context']}\n{information['instruction']}"
            messages = [{
                "role": "user",
                "content": prompt
            }]
            output: ModelOutput = await self.rollout_engine.get_model_response(messages, **kwargs)
            messages.append({
                "role": "assistant",
                "content": output.content,
                "reasoning": output.reasoning,
            })

            response = output.content or output.text
            observation, reward, done, information = await self.run_in_executor(self.env.step, response)
            step = Step(
                chat_completions=messages,
                thought=output.reasoning,
                action=response,
                model_output=output,
                info={
                    "group": "action",
                    "length": output.completion_length,
                    "number": information["number"],
                    "format": information["format"],
                    "reward": information["reward"]
                }
            )
            steps.append(step)

        rewards = [step.info["reward"] for step in steps]
        outcome_reward = sum(rewards)
        for step in steps:
            length_reward = self._length_reward(step.info["length"])
            format_reward = self._format_reward(step.info["format"])
            step.reward = self._clip_reward(outcome_reward + length_reward + format_reward)

        trajectory = Trajectory(
            name="baseline",
            task=task,
            steps=steps,
            reward=outcome_reward
        )
        collections = self.env.compute_metrics()
        metrics = {f"metrics/{key}": float(np.mean(value)) for key, value in collections.items()}
        episode = Episode(
            id=uid,
            task=task,
            is_correct=True,
            trajectories=[trajectory],
            metrics=metrics
        )
        return episode
