import os
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from typing import Any, Tuple, List, Dict, Optional

from bs4 import BeautifulSoup

from rllm.environments.base.base_env import BaseEnv


class WebshopTextEnv(BaseEnv):
    @staticmethod
    def from_dict(env_args: Dict) -> "WebshopTextEnv":
        return WebshopTextEnv(**env_args)

    description_template = """You are interacting with a WebShop environment with text interface. Your goal is to purchase an item that satisfies the following requirement: {description_text}."""

    context_template = """The recent history is presented as follows:\n{history_text}\nThe current observation is presented as follows:\n{observation_text}"""

    instruction_template = """You have taken {current_steps} steps with {remaining_steps} steps remaining.\nThe admissible actions are listed as follows:\n{action_text}\nPlease take an action right now. Provide your action enclosed within <action>...</action> tags. For example: <action>click[buy now]</action>"""

    def __init__(self, base_url: Optional[str] = None, num_histories: int = 2, **kwargs: Dict):
        self.base_url = base_url
        if self.base_url is None:
            self.base_url = os.environ.get("WEBSHOP_API_BASE_URL", None)
        assert self.base_url is not None, "API is not provided."
        self.num_histories = num_histories
        self.env_id = self._api_create()

    def __del__(self):
        if self.env_id is not None:
            self._api_close()
        self.env_id = None

    def _api_request(self, method: str = "GET", path: str = "/docs", payload: Optional[Dict] = None) -> Any:
        try:
            url = self.base_url + path
            headers = {"Content-Type": "application/json"}
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            request = Request(url=url, data=data, headers=headers, method=method)
            response = urlopen(request, timeout=300)
            return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RuntimeError(f"API request {url} failed (status {error.code}).") from error
        except Exception as error:
            raise RuntimeError(f"API request {url} failed (unexpected error).") from error

    def _api_create(self) -> int:
        try:
            response = self._api_request(
                method="POST",
                path="/create"
            )
            assert isinstance(response, int), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to create environment.") from error

    def _api_close(self) -> None:
        try:
            response = self._api_request(
                method="POST",
                path="/close",
                payload={"env_idx": self.env_id}
            )
            assert isinstance(response, bool), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to close environment.") from error

    def _api_reset(self, index: int) -> str:
        try:
            response = self._api_request(
                method="POST",
                path="/reset",
                payload={"env_idx": self.env_id, "session_id": index}
            )
            assert isinstance(response, list), "API response is unexpected."
            return response[0]
        except Exception as error:
            raise RuntimeError(f"Failed to reset environment.") from error

    def _api_step(self, action: str) -> Tuple[str, float, bool]:
        try:
            response = self._api_request(
                method="POST",
                path="/step",
                payload={"env_idx": self.env_id, "action": action},
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response["state"], response["reward"], response["done"]
        except Exception as error:
            raise RuntimeError(f"Failed to step environment.") from error

    def _api_available_actions(self) -> Tuple[bool, List]:
        try:
            response = self._api_request(
                method="GET",
                path=f"/available_actions?env_idx={self.env_id}"
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response["has_search_bar"], response["clickables"]
        except Exception as error:
            raise RuntimeError(f"Failed to fetch the available actions.") from error

    def _extract_description(self, text: str) -> str:
        parts = text.split(" [SEP] ")
        if "Instruction:" in parts:
            index = parts.index("Instruction:")
            if index + 1 < len(parts):
                return parts[index + 1].strip()
        return "(empty description)"

    def _extract_observation(self, text: str) -> str:
        parts = text.split(" [SEP] ")
        if "Instruction:" in parts:
            index = parts.index("Instruction:")
            if index + 1 < len(parts):
                return " [SEP] ".join(parts[index + 1:]).strip()
        return text.strip()

    def _extract_action(self) -> List[str]:
        searchbar, clickables = self._api_available_actions()
        action_list: List[str] = []
        if searchbar:
            action_list.append("search[...]")
        for clickable in clickables:
            action_list.append(f"click[{clickable}]")
        return action_list

    def _format_description(self) -> str:
        return self.description_template.format(
            description_text=self.description_text.strip()
        )

    def _format_context(self) -> str:
        if len(self.history) == 0:
            history_text = "(empty history)"
        else:
            history_text = ""
            for record in self.history[-self.num_histories :]:
                history_text += f"Step: {record['step']} | Action: {record['action']} | Feedback: {record['feedback']}\n"
        return self.context_template.format(
            history_text=history_text.strip(),
            observation_text=self.observation_text.strip()
        )

    def _format_instruction(self) -> str:
        if len(self.action_list) == 0:
            action_text = "(empty action)"
        else:
            action_text = ""
            for action in self.action_list:
                action_text += f"- {action}\n"
        return self.instruction_template.format(
            current_steps=self.steps,
            remaining_steps=self.num_steps - self.steps,
            action_text=action_text.strip()
        )

    def _clip_context(self, text: str, head: int = 100, tail: int = 100) -> str:
        if len(text) > head + tail:
            return f"{text[:head]} ... {text[-tail:]}"
        return text

    def _parse_action(self, text: str, tag: str) -> Optional[str]:
        try:
            soup = BeautifulSoup(text, "html.parser")
            candidates = soup.find_all(tag)
            if len(candidates) != 1:
                return None
            content = candidates[0].text.strip()
            return content or None
        except Exception:
            return None

    def reset(self, task: Optional[Dict] = None) -> Tuple[str, Dict]:
        assert task is not None, "Webshop task is required."
        self.random_seed = task["random_seed"]
        self.data_source = task["data_source"]
        self.num_steps = task["num_steps"]
        self.task_index = task["task_index"]

        observation = self._api_reset(self.task_index)
        self.description_text = self._extract_description(observation)
        self.observation_text = self._extract_observation(observation)
        self.action_list = self._extract_action()
        self.steps = 0
        self.reward = 0.0
        self.done = False
        self.score = 0.0
        self.history = [{
            "step": 0,
            "action": "null",
            "format": True,
            "reward": 0.0,
            "feedback": self.observation_text
        }]

        self.description = self._format_description()
        self.context = self._format_context()
        self.instruction = self._format_instruction()
        feedback = f"Step: 0 | Action: null | Feedback: null | Remark: environment reset"
        observation = f"{self.description}\n\n{self.context}\n\n{self.instruction}"
        information = {
            "number": self.steps,
            "description": self.description,
            "context": self.context,
            "instruction": self.instruction,
            "action": None,
            "score": self.score,
            "feedback": feedback,
            "observation": observation
        }
        return observation, information

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        if self.done:
            reward = 0.0
            feedback = f"Step: -1 | Action: null | Feedback: null | Remark: task finished"
            observation = f"{feedback}\n\nYou do not need to take any action."
            information = {
                "number": self.steps,
                "description": self.description,
                "context": self.context,
                "instruction": self.instruction,
                "action": None,
                "score": self.score,
                "feedback": feedback,
                "observation": observation,
                "format": True,
                "reward": reward
            }
            return observation, reward, self.done, information

        selected_action = self._parse_action(action, "action")
        if selected_action is None:
            reward = 0.0
            self.steps += 1
            self.reward += reward
            self.done = self.steps >= self.num_steps
            self.history.append({
                "step": self.steps,
                "action": "null",
                "format": False,
                "reward": reward,
                "feedback": "invalid action"
            })
            self.context = self._format_context()
            self.instruction = self._format_instruction()
            feedback = f"Step: {self.steps} | Action: null | Feedback: null | Remark: invalid action"
            observation = f"{feedback}\n\n{self.instruction}"
            information = {
                "number": self.steps,
                "description": self.description,
                "context": self.context,
                "instruction": self.instruction,
                "action": selected_action,
                "score": self.score,
                "feedback": feedback,
                "observation": observation,
                "format": False,
                "reward": reward
            }
            return observation, reward, self.done, information

        observation, reward, done = self._api_step(selected_action)
        self.observation_text = self._extract_observation(observation)
        self.action_list = self._extract_action()
        score = reward
        success = done and score == 1.0
        reward = self.num_steps / (self.num_steps + self.steps) if success else 0.0
        self.steps += 1
        self.reward += reward
        self.done = done or self.steps >= self.num_steps
        self.score = score
        self.history.append({
            "step": self.steps,
            "action": selected_action,
            "format": True,
            "reward": reward,
            "feedback": self.observation_text
        })
        self.context = self._format_context()
        self.instruction = self._format_instruction()
        feedback = f"Step: {self.steps} | Action: {selected_action} | Feedback: {self.observation_text} | Remark: action taken"
        observation = f"{feedback}\n\n{self.instruction}"
        information = {
            "number": self.steps,
            "description": self.description,
            "context": self.context,
            "instruction": self.instruction,
            "action": selected_action,
            "score": self.score,
            "feedback": self._clip_context(feedback),
            "observation": observation,
            "format": True,
            "reward": reward
        }
        return observation, reward, self.done, information

    def compute_metrics(self) -> Dict:
        if not self.done:
            raise RuntimeError("Environment is unfinished yet.")
        num_steps = self.steps
        num_formats = 0
        for record in self.history[1:]:
            if "format" in record and record["format"]:
                num_formats += 1
        format_rate = num_formats / max(1, num_steps)
        total_reward = self.reward
        task_score = self.score
        success_rate = 1.0 if self.done and self.reward > 0.0 else 0.0
        return {
            "num_steps": num_steps,
            "num_formats": num_formats,
            "format_rate": format_rate,
            "total_reward": total_reward,
            "task_score": task_score,
            "success_rate": success_rate
        }
