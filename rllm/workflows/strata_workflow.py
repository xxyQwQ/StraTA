import asyncio
from copy import deepcopy
from typing import Type, List, Dict, Optional

import numpy as np
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

from rllm.engine.rollout import ModelOutput, RolloutEngine
from rllm.environments.base.base_env import BaseEnv
from rllm.agents.agent import Step, Trajectory, Episode
from rllm.workflows.workflow import Workflow


class StrataWorkflow(Workflow):
    strategy_prompt: str = """{description}

{context}

Before you start to work on the task, you should propose a global strategy. The requirements are presented as follows:
1. The strategy is a constant text snippet, which guides your future actions throughout the whole episode to achieve the goal.
2. The strategy should be concrete enough, so that future actions can be taken by strictly following it.
3. The strategy should be practical enough, so that future actions can be taken based on existing information.

First think step by step to come up with an overall planning. Then propose your strategy enclosed within <strategy>...</strategy> tags. For example:\nAccording to the rules, any non-random strategy will lead to sub-optimal outcomes.\n<strategy>Select one of the actions uniformly at random at each step.</strategy>"""

    action_prompt: str = """{description}

You should strictly observe the following strategy to take actions:
{strategy}

{context}

{instruction}"""

    judgment_prompt: str = """{description}

The proposed global strategy for the task is presented as follows:
{strategy}

The complete history of actions taken is presented as follows:
{history}

You should point out all the problematic steps. A step is said to be problematic if it neither follows the global strategy nor pushes forward the task progress.

First think step by step to analyze the history. Then provide your judgment enclosed within <judgment>...</judgment> tags. The content should be a list of step numbers corresponding to the given history. If all the steps are reasonable, yield an empty list. For example:\nStep 1 seems to deviate from the strategy, but it effectively facilitates future exploration. Step 2 and 5 fail to follow the strategy and make no contribution to the final success.\n<judgment>[2, 5]</judgment>"""

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        env_cls: Type[BaseEnv] = BaseEnv,
        env_args: Optional[Dict] = None,
        use_length_reward: bool = False,
        use_format_reward: bool = False,
        use_diverse_stras: bool = False,
        use_self_judgment: bool = False,
        num_pre_trajs_per_run: int = 1,
        num_stras_per_run: int = 4,
        num_cands_per_stra: int = 8,
        num_trajs_per_stra: int = 8,
        max_response_length: int = 1024,
        lambda_coef: float = 0.5,
        delta_coef: float = 0.5,
        kappa_coef: float = 0.1,
        embed_path: str = "all-MiniLM-L6-v2",
        embed_device: str = "cpu",
        **kwargs
    ):
        super().__init__(rollout_engine, **kwargs)

        # save parameters
        self.env_cls = env_cls
        self.env_args = env_args or {}
        self.use_length_reward = use_length_reward
        self.use_format_reward = use_format_reward
        self.use_diverse_stras = use_diverse_stras
        self.use_self_judgment = use_self_judgment
        self.num_pre_trajs_per_run = num_pre_trajs_per_run
        self.num_stras_per_run = num_stras_per_run
        self.num_cands_per_stra = num_cands_per_stra
        self.num_trajs_per_stra = num_trajs_per_stra
        self.max_response_length = max_response_length
        self.lambda_coef = lambda_coef
        self.delta_coef = delta_coef
        self.kappa_coef = kappa_coef
        self.embed_path = embed_path
        self.embed_device = embed_device

        # create environment
        self.num_envs = self.num_stras_per_run * self.num_trajs_per_stra
        self.env_list: List[BaseEnv] = []
        for _ in range(self.num_envs):
            env = self.env_cls(**self.env_args)
            self.env_list.append(env)

        # load embedding
        if self.use_diverse_stras:
            self.num_cands = self.num_stras_per_run * self.num_cands_per_stra
            self.embed_model = SentenceTransformer(self.embed_path, device=self.embed_device)

    def _extract_content(self, text: str, tag: str) -> Optional[str]:
        try:
            soup = BeautifulSoup(text, "html.parser")
            candidates = soup.find_all(tag)
            if len(candidates) != 1:
                return None
            else:
                content = candidates[0].text.strip()
                if content == "":
                    return None
                return content
        except Exception:
            return None

    def _parse_judgment(self, text: str) -> Optional[List[int]]:
        try:
            judgment = eval(text)
            if not isinstance(judgment, list):
                return None
            for element in judgment:
                if not isinstance(element, int):
                    return None
            return judgment
        except Exception:
            return None

    def _length_reward(self, length: int) -> float:
        if self.use_length_reward:
            threshold = self.lambda_coef * self.max_response_length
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

    def _judgment_reward(self, flagged: List[int], number: int) -> float:
        if self.use_self_judgment:
            if number in flagged:
                return -self.kappa_coef
            else:
                return 0.0
        else:
            return 0.0

    def _clip_reward(self, reward: float, lower: float = -1.0, upper: float = 1.0) -> float:
        return min(max(reward, lower), upper)

    async def _rollout_strategy(self, info: Dict, **kwargs) -> Dict:
        prompt = self.strategy_prompt.format(
            description=info["description"],
            context=info["context"]
        )
        messages = [{
            "role": "user",
            "content": prompt
        }]
        output: ModelOutput = await self.rollout_engine.get_model_response(messages, **kwargs)
        messages.append({
            "role": "assistant",
            "content": output.content,
            "reasoning": output.reasoning
        })

        response = output.content or output.text
        extracted = self._extract_content(response, "strategy")
        strategy = extracted or "(empty strategy)"

        step = Step(
            chat_completions=messages,
            thought=output.reasoning,
            action=strategy,
            model_output=output,
            info={
                "group": "strategy",
                "length": output.completion_length,
                "format": extracted is not None,
                "reward": 0.0,
                "strategy": strategy
            }
        )
        return {"step": step}

    def _select_strategies(self, stras: List[Dict]) -> List[Dict]:
        assert len(stras) >= self.num_stras_per_run

        texts = [stra["step"].info["strategy"] for stra in stras]
        embeddings = self.embed_model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        average = np.mean(embeddings, axis=0)
        index = int(np.argmax(embeddings @ average))
        largest = embeddings @ embeddings[index]
        largest[index] = np.inf

        indices = [index]
        for _ in range(1, self.num_stras_per_run):
            index = int(np.argmin(largest))
            similarity = embeddings @ embeddings[index]
            largest = np.maximum(largest, similarity)
            largest[index] = np.inf
            indices.append(index)

        return [stras[index] for index in indices]

    async def _rollout_trajectory(self, env_id: int, stra_id: int, stra_text: str, **kwargs) -> Dict:
        steps: List[Step] = []
        records: List[Dict] = []
        env = self.env_list[env_id]
        observation, information = await self.run_in_executor(env.reset, self.task)
        done = False

        while not done:
            prompt = self.action_prompt.format(
                description=information["description"],
                strategy=stra_text,
                context=information["context"],
                instruction=information["instruction"]
            )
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
            observation, reward, done, information = await self.run_in_executor(env.step, response)
            step = Step(
                chat_completions=messages,
                thought=output.reasoning,
                action=response,
                model_output=output,
                info={
                    "group": f"action_{stra_id}",
                    "length": output.completion_length,
                    "number": information["number"],
                    "format": information["format"],
                    "reward": information["reward"]
                }
            )
            record = {
                "number": information["number"],
                "action": information["action"],
                "feedback": information["feedback"],
                "reward": information["reward"]
            }
            steps.append(step)
            records.append(record)

        metrics = await self.run_in_executor(env.compute_metrics)
        return {"steps": steps, "records": records, "metrics": metrics}

    async def _rollout_trajectories(self, stra_id: int, stra_text: str, **kwargs) -> List[Dict]:
        tasks = []
        for traj_id in range(self.num_trajs_per_stra):
            env_id = stra_id * self.num_trajs_per_stra + traj_id
            tasks.append(self._rollout_trajectory(env_id, stra_id, stra_text, **kwargs))
        trajectories = await asyncio.gather(*tasks)
        return trajectories

    async def _rollout_judgment(self, info: Dict, stra_text: str, records: List[Dict], **kwargs) -> Dict:
        history = "\n".join([record["feedback"] for record in records])
        prompt = self.judgment_prompt.format(
            description=info["description"],
            strategy=stra_text,
            history=history,
        )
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
        extracted = self._extract_content(response, "judgment")
        judgment = extracted or "(empty judgment)"
        flagged = self._parse_judgment(judgment)
        step = Step(
            chat_completions=messages,
            thought=output.reasoning,
            action=judgment,
            model_output=output,
            info={
                "group": "judgment",
                "length": output.completion_length,
                "format": flagged is not None,
                "reward": 0.0,
                "flagged": flagged
            }
        )
        return {"step": step}

    async def _rollout_judgments(self, info: Dict, stra_text: str, trajs: List[Dict], **kwargs) -> List[Dict]:
        tasks = []
        for traj in trajs:
            tasks.append(self._rollout_judgment(info, stra_text, traj["records"], **kwargs))
        judgments = await asyncio.gather(*tasks)
        return judgments

    async def run(self, task: Optional[Dict] = None, uid: Optional[str] = None, **kwargs) -> Episode:
        self.reset(task, uid)
        engine_status = getattr(self.rollout_engine, "validate", None)
        is_eval = False if engine_status is None else bool(engine_status)

        # evaluation mode
        if is_eval:
            tasks = []
            _, info = await self.run_in_executor(self.env_list[0].reset, self.task)
            tasks.append(self._rollout_strategy(info, **kwargs))
            strategies = await asyncio.gather(*tasks)

            tasks = []
            stra_text = strategies[0]["step"].info["strategy"]
            tasks.append(self._rollout_trajectory(0, 0, stra_text, **kwargs))
            trajectories = await asyncio.gather(*tasks)

            trajectory_groups = [trajectories]
            judgment_groups = [[None]]

        # training mode
        else:
            tasks = []
            _, info = await self.run_in_executor(self.env_list[0].reset, self.task)
            if self.use_diverse_stras:
                for _ in range(self.num_cands):
                    tasks.append(self._rollout_strategy(info, **kwargs))
                candidates = await asyncio.gather(*tasks)
                strategies = self._select_strategies(candidates)
            else:
                for _ in range(self.num_stras_per_run):
                    tasks.append(self._rollout_strategy(info, **kwargs))
                strategies = await asyncio.gather(*tasks)

            tasks = []
            for stra_id, strategy in enumerate(strategies):
                stra_text = strategy["step"].info["strategy"]
                tasks.append(self._rollout_trajectories(stra_id, stra_text, **kwargs))
            trajectory_groups = await asyncio.gather(*tasks)

            if self.use_self_judgment:
                tasks = []
                for strategy, trajectories in zip(strategies, trajectory_groups):
                    stra_text = strategy["step"].info["strategy"]
                    tasks.append(self._rollout_judgments(info, stra_text, trajectories, **kwargs))
                judgment_groups = await asyncio.gather(*tasks)
            else:
                judgment_groups = []
                for _ in range(self.num_stras_per_run):
                    judgment_groups.append([None] * self.num_trajs_per_stra)

        samples: List[Trajectory] = []
        collections: Dict[str, List] = {}

        for strategy, trajectories, judgments in zip(strategies, trajectory_groups, judgment_groups):
            # compute rewards for actions
            valid = False
            for trajectory in trajectories:
                for step in trajectory["steps"]:
                    if step.info["reward"] > 0.0:
                        valid = True
            if valid: # at least one valid trajectory exists
                for trajectory, judgment in zip(trajectories, judgments):
                    outcome_reward = 0.0
                    for step in trajectory["steps"]:
                        outcome_reward += step.info["reward"]
                    flagged = []
                    if self.use_self_judgment and not is_eval:
                        if 2 * len(trajectory["steps"]) > self.task["num_steps"]:
                            flagged = judgment["step"].info["flagged"] or []
                    for step in trajectory["steps"]:
                        length_reward = self._length_reward(step.info["length"])
                        format_reward = self._format_reward(step.info["format"])
                        judgment_reward = self._judgment_reward(flagged, step.info["number"])
                        step.reward = self._clip_reward(outcome_reward + length_reward + format_reward + judgment_reward)
            else: # the trajectories should be filtered out
                for trajectory in trajectories:
                    for step in trajectory["steps"]:
                        step.reward = 0.0

            # compute rewards for strategies
            outcome_rewards = []
            for trajectory in trajectories:
                outcome_reward = 0.0
                for step in trajectory["steps"]:
                    outcome_reward += step.info["reward"]
                outcome_rewards.append(outcome_reward)
            outcome_rewards = sorted(outcome_rewards, reverse=True) # only a top proportion of trajectories are considered
            outcome_rewards = outcome_rewards[:int(self.delta_coef * len(outcome_rewards))]
            outcome_reward = sum(outcome_rewards) / max(1, len(outcome_rewards))
            length_reward = self._length_reward(strategy["step"].info["length"])
            format_reward = self._format_reward(strategy["step"].info["format"])
            strategy["step"].reward = self._clip_reward(outcome_reward + length_reward + format_reward)

            # compute rewards for judgments
            if self.use_self_judgment and not is_eval:
                for judgment in judgments:
                    length_reward = self._length_reward(judgment["step"].info["length"])
                    format_reward = self._format_reward(judgment["step"].info["format"])
                    judgment["step"].reward = self._clip_reward(length_reward + format_reward)

            # compose samples for training
            for trajectory, judgment in zip(trajectories, judgments):
                steps = [deepcopy(strategy["step"])]
                rewards = []
                for step in trajectory["steps"]:
                    steps.append(deepcopy(step))
                    rewards.append(step.info["reward"])
                if self.use_self_judgment and not is_eval:
                    steps.append(deepcopy(judgment["step"]))
                sample = Trajectory(
                    name="strategy",
                    task=self.task,
                    steps=steps,
                    reward=sum(rewards)
                )
                samples.append(sample)

            # collect metrics for evaluation
            for trajectory, judgment in zip(trajectories, judgments):
                action_formats = []
                for step in trajectory["steps"]:
                    action_formats.append(1.0 if step.info["format"] else 0.0)
                action_format = sum(action_formats) / max(1, len(action_formats))
                trajectory["metrics"]["action_format"] = action_format
                if self.use_self_judgment and not is_eval:
                    judgment_format = 1.0 if judgment["step"].info["format"] else 0.0
                    flagged_steps = len(judgment["step"].info["flagged"] or [])
                    flagged_ratio = flagged_steps / max(1, len(trajectory["steps"]))
                    trajectory["metrics"]["judgment_format"] = judgment_format
                    trajectory["metrics"]["flagged_steps"] = flagged_steps
                    trajectory["metrics"]["flagged_ratio"] = flagged_ratio
                for key, value in trajectory["metrics"].items():
                    if key not in collections:
                        collections[key] = []
                    collections[key].append(value)

        metrics = {f"metrics/{key}": float(np.mean(value)) for key, value in collections.items()}
        episode = Episode(
            id=uid,
            task=self.task,
            is_correct=True,
            trajectories=samples,
            metrics=metrics
        )
        return episode
