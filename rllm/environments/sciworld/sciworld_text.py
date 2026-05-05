import os
import re
import ast
import json

from urllib.error import HTTPError
from urllib.request import Request, urlopen
from typing import Any, Tuple, Dict, Optional

from rllm.environments.base.base_env import BaseEnv


SCIWORLD_DOCUMENTATION = '''
def open(obj: str) -> None:
    """Open a container or door.
    Args:
        obj: The container or door to open. Provide a specific location if needed (e.g. "door to kitchen").
    """

def close(obj: str) -> None:
    """Close a container or door.
    Args:
        obj: The container or door to close. Provide a specific location if needed (e.g. "door to living room").
    """

def activate(obj: str) -> None:
    """Activate (i.e. turn on) a device or appliance.
    Args:
        obj: The device or appliance to activate (e.g. "stove" to heat something).
    """

def deactivate(obj: str) -> None:
    """Deactivate (i.e. turn off) a device or appliance.
    Args:
        obj: The device or appliance to deactivate (e.g. "sink" to stop water flow).
    """

def connect(obj1: str, obj2: str) -> None:
    """Connect two electrical components to form a working circuit.
    Args:
        obj1: The first electrical component to connect.
        obj2: The second electrical component to connect.
    """

def disconnect(obj: str) -> None:
    """Disconnect an electrical component from a circuit.
    Args:
        obj: The electrical component to disconnect.
    """

def use(tool: str, obj: str = None) -> None:
    """Use a device or item as a tool, optionally on another object.
    Args:
        tool: The device or item to use as a tool.
        obj: The object which the tool will be used on (optional, default is none).
    """

def lookaround() -> None:
    """Get an overview of the current room."""

def lookat(obj: str) -> None:
    """Get detailed information about an object.
    Args:
        obj: The object to get detailed information about.
    """

def lookin(obj: str) -> None:
    """Get the contents of a container.
    Args:
        obj: The container to get the contents of.
    """

def read(obj: str) -> None:
    """Read a note or book to find out instructions to accomplish a certain task.
    Args:
        obj: The note or book to read.
    """

def move(obj: str, container: str) -> None:
    """Move an object into a container (except "inventory", use "pickup" if you want to move an object to the inventory, use "drop" if you want to move an object from the inventory to the outside).
    Args:
        obj: The object to move into the container.
        container: The container to move the object into.
    """

def pickup(obj: str) -> None:
    """Pick up an object and place it in the inventory.
    Args:
        obj: The object to pick up into the inventory.
    """

def drop(obj: str) -> None:
    """Drop an object from the inventory into the current location.
    Args:
        obj: The object to drop out of the inventory.
    """

def pour(liq: str, container: str) -> None:
    """Pour a liquid into a container.
    Args:
        liq: The liquid to pour into the container.
        container: The container to pour the liquid into.
    """

def dunk(container: str, liq: str) -> None:
    """Dunk a container into a liquid.
    Args:
        container: The container to dunk into the liquid.
        liq: The liquid to dunk the container into.
    """

def mix(container: str) -> None:
    """Chemically mix the contents of a container.
    Args:
        container: The container whose contents to mix.
    """

def goto(loc: str) -> None:
    """Move to a new location.
    Args:
        loc: The location to move to.
    """

def eat(food: str) -> None:
    """Eat a food item.
    Args:
        food: The food item to eat.
    """

def flush(obj: str) -> None:
    """Flush a toilet.
    Args:
        obj: The specific toilet to flush.
    """

def focus(obj: str) -> None:
    """Signal intent on a task object.
    Args:
        obj: The task object to send signal intent.
    """

def wait(duration: int = 1) -> None:
    """Take no action for some duration. Call this if you want to wait for a response from the environment.
    Args:
        duration: The number of iterations you choose to wait, with value being either 1 or 10 (optional, default is 1).
    """

def choose(option: int) -> None:
    """Select the number for the action you intended based on the previous response from the environment.
    Args:
        option: The number of the action you intended.
    """

def examine(obj: str) -> None:
    """Get a description of an object. Call this if you want to know what kind of substance the object is.
    Args:
        obj: The object to get a description of.
    """

def task() -> None:
    """Get a description of the current task. Call this if you have to confirm it."""

def inventory() -> None:
    """Get the list of objects currently carried in the inventory."""
'''


SCIWORLD_FUNCTIONS: Dict[str, Dict] = {
    "open":       {"required": ["obj"],             "optional": [],           "defaults": {}},
    "close":      {"required": ["obj"],             "optional": [],           "defaults": {}},
    "activate":   {"required": ["obj"],             "optional": [],           "defaults": {}},
    "deactivate": {"required": ["obj"],             "optional": [],           "defaults": {}},
    "connect":    {"required": ["obj1", "obj2"],    "optional": [],           "defaults": {}},
    "disconnect": {"required": ["obj"],             "optional": [],           "defaults": {}},
    "use":        {"required": ["tool"],            "optional": ["obj"],      "defaults": {"obj": None}},
    "lookaround": {"required": [],                  "optional": [],           "defaults": {}},
    "lookat":     {"required": ["obj"],             "optional": [],           "defaults": {}},
    "lookin":     {"required": ["obj"],             "optional": [],           "defaults": {}},
    "read":       {"required": ["obj"],             "optional": [],           "defaults": {}},
    "move":       {"required": ["obj", "container"],"optional": [],           "defaults": {}},
    "pickup":     {"required": ["obj"],             "optional": [],           "defaults": {}},
    "drop":       {"required": ["obj"],             "optional": [],           "defaults": {}},
    "pour":       {"required": ["liq", "container"],"optional": [],           "defaults": {}},
    "dunk":       {"required": ["container", "liq"],"optional": [],           "defaults": {}},
    "mix":        {"required": ["container"],       "optional": [],           "defaults": {}},
    "goto":       {"required": ["loc"],             "optional": [],           "defaults": {}},
    "eat":        {"required": ["food"],            "optional": [],           "defaults": {}},
    "flush":      {"required": ["obj"],             "optional": [],           "defaults": {}},
    "focus":      {"required": ["obj"],             "optional": [],           "defaults": {}},
    "wait":       {"required": [],                  "optional": ["duration"], "defaults": {"duration": 1}},
    "choose":     {"required": ["option"],          "optional": [],           "defaults": {}},
    "examine":    {"required": ["obj"],             "optional": [],           "defaults": {}},
    "task":       {"required": [],                  "optional": [],           "defaults": {}},
    "inventory":  {"required": [],                  "optional": [],           "defaults": {}}
}


class SciworldTextEnv(BaseEnv):
    @staticmethod
    def from_dict(env_args: Dict) -> "SciworldTextEnv":
        return SciworldTextEnv(**env_args)

    description_template = """You are interacting with a ScienceWorld environment with text interface. Your goal is to complete this task: {description_text}"""

    context_template = """The recent history is presented as follows:\n{history_text}\nThe current observation is presented as follows:\n{observation_text}"""

    instruction_template = """You have taken {current_steps} steps so far with {remaining_steps} steps remaining.\nPlease take an action right now by Python-style function calling. The action guidance is provided as follows:\n{guidance_text}\nProvide your action within a\n```python\n...\n```\nblock. For example:\n```python\nopen("door to kitchen")\n```"""

    def __init__(self, base_url: Optional[str] = None, num_histories: int = 2, **kwargs: Dict):
        self.base_url = base_url
        if self.base_url is None:
            self.base_url = os.environ.get("SCIWORLD_API_BASE_URL", None)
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
            assert isinstance(response, dict), "API response is unexpected."
            return response["id"]
        except Exception as error:
            raise RuntimeError(f"Failed to create environment.") from error

    def _api_close(self) -> None:
        try:
            response = self._api_request(
                method="POST",
                path="/close",
                payload={"id": self.env_id}
            )
            assert isinstance(response, bool), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to close environment.") from error

    def _api_reset(self, index: int) -> Dict[str, Any]:
        try:
            response = self._api_request(
                method="POST",
                path="/reset",
                payload={"id": self.env_id, "data_idx": index}
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to reset environment.") from error

    def _api_step(self, action: str) -> Dict[str, Any]:
        try:
            response = self._api_request(
                method="POST",
                path="/step",
                payload={"id": self.env_id, "action": action}
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to step environment.") from error

    def _api_hint(self) -> Dict[str, Any]:
        try:
            response = self._api_request(
                method="GET",
                path=f"/hint?id={self.env_id}"
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to get action hint.") from error

    def _build_guidance(self) -> str:
        payload = self._api_hint()
        obj_list = payload.get("possible_actions", [])
        guidance_text = f"The available actions are listed as follows:\n"
        guidance_text += f"{SCIWORLD_DOCUMENTATION.strip()}\n"
        guidance_text += f"The available objects are listed as follows:\n"
        if len(obj_list) == 0:
            guidance_text += "(empty object list)"
        else:
            for obj in obj_list:
                guidance_text += f"- {obj}\n"
        return guidance_text

    def _parse_action(self, text: str) -> Optional[str]:
        try:
            pattern = re.compile(r'```python(.*?)```', re.DOTALL)
            candidates = pattern.findall(text)
            if len(candidates) != 1:
                return None
            code = candidates[0].strip()

            tree = ast.parse(code)
            if len(tree.body) != 1:
                return None
            stat = tree.body[0]
            if not isinstance(stat, ast.Expr):
                return None
            if not isinstance(stat.value, ast.Call):
                return None
            func = stat.value.func
            if not isinstance(func, ast.Name):
                return None
            func_name = func.id.strip()
            if func_name not in SCIWORLD_FUNCTIONS:
                return None

            required_args = SCIWORLD_FUNCTIONS[func_name]["required"]
            optional_args = SCIWORLD_FUNCTIONS[func_name]["optional"]
            all_args = required_args + optional_args
            defaults = SCIWORLD_FUNCTIONS[func_name]["defaults"]
            arg_values: Dict[str, Any] = {}
            for i, node in enumerate(stat.value.args):
                if i < len(all_args):
                    arg_values[all_args[i]] = ast.literal_eval(node)
            for kw in stat.value.keywords:
                if kw.arg in all_args:
                    arg_values[kw.arg] = ast.literal_eval(kw.value)
            for param in optional_args:
                if param not in arg_values and param in defaults:
                    arg_values[param] = defaults[param]
            for param in required_args:
                if param not in arg_values:
                    return None

            if func_name == "open":
                return f"open {arg_values['obj']}"
            elif func_name == "close":
                return f"close {arg_values['obj']}"
            elif func_name == "activate":
                return f"activate {arg_values['obj']}"
            elif func_name == "deactivate":
                return f"deactivate {arg_values['obj']}"
            elif func_name == "connect":
                return f"connect {arg_values['obj1']} to {arg_values['obj2']}"
            elif func_name == "disconnect":
                return f"disconnect {arg_values['obj']}"
            elif func_name == "use":
                if arg_values["obj"] is None:
                    return f"use {arg_values['tool']}"
                return f"use {arg_values['tool']} on {arg_values['obj']}"
            elif func_name == "lookaround":
                return "look around"
            elif func_name == "lookat":
                return f"look at {arg_values['obj']}"
            elif func_name == "lookin":
                return f"look in {arg_values['obj']}"
            elif func_name == "read":
                return f"read {arg_values['obj']}"
            elif func_name == "move":
                return f"move {arg_values['obj']} to {arg_values['container']}"
            elif func_name == "pickup":
                return f"pick up {arg_values['obj']}"
            elif func_name == "drop":
                return f"put down {arg_values['obj']}"
            elif func_name == "pour":
                return f"pour {arg_values['liq']} into {arg_values['container']}"
            elif func_name == "dunk":
                return f"dunk {arg_values['container']} into {arg_values['liq']}"
            elif func_name == "mix":
                return f"mix {arg_values['container']}"
            elif func_name == "goto":
                return f"go to {arg_values['loc']}"
            elif func_name == "eat":
                return f"eat {arg_values['food']}"
            elif func_name == "flush":
                return f"flush {arg_values['obj']}"
            elif func_name == "focus":
                return f"focus on {arg_values['obj']}"
            elif func_name == "wait":
                duration = arg_values["duration"]
                return "wait" if duration == 10 else "wait1"
            elif func_name == "choose":
                return f"{arg_values['option']}"
            elif func_name == "examine":
                return f"examine {arg_values['obj']}"
            elif func_name == "task":
                return "task"
            elif func_name == "inventory":
                return "inventory"
            else:
                return None
        except Exception:
            return None

    def _format_description(self) -> str:
        return self.description_template.format(
            description_text=self.description_text.strip()
        )

    def _format_context(self) -> str:
        if len(self.history) == 0:
            history_text = "(empty history)"
        else:
            history_text = ""
            for record in self.history[-self.num_histories:]:
                history_text += f"Step: {record['step']} | Action: {record['action']} | Feedback: {record['feedback']}\n"
        return self.context_template.format(
            history_text=history_text.strip(),
            observation_text=self.observation_text.strip(),
        )

    def _format_instruction(self) -> str:
        return self.instruction_template.format(
            current_steps=self.steps,
            remaining_steps=self.num_steps - self.steps,
            guidance_text=self.guidance_text.strip()
        )

    def _clip_context(self, text: str, head: int = 100, tail: int = 100) -> str:
        if len(text) > head + tail:
            return f"{text[:head]} ... {text[-tail:]}"
        return text

    def reset(self, task: Optional[Dict] = None) -> Tuple[str, Dict]:
        assert task is not None, "SciWorld task is required."
        self.random_seed = task["random_seed"]
        self.data_source = task["data_source"]
        self.num_steps = task["num_steps"]
        self.task_index = task["task_index"]

        payload = self._api_reset(self.task_index)
        self.description_text = str(payload["task_description"])
        self.observation_text = str(payload["observation"])
        self.guidance_text = self._build_guidance()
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
        feedback = "Step: 0 | Action: null | Feedback: null | Remark: environment reset"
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
            feedback = "Step: -1 | Action: null | Feedback: null | Remark: task finished"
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

        selected_action = self._parse_action(action)
        if selected_action is None:
            self.steps += 1
            done = self.steps >= self.num_steps
            reward = self.score * self.num_steps / (self.num_steps + self.steps) if done else 0.0
            self.reward += reward
            self.done = done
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

        payload = self._api_step(selected_action)
        self.observation_text = str(payload["observation"])
        self.guidance_text = self._build_guidance()
        self.steps += 1
        done = bool(payload["done"]) or self.steps >= self.num_steps
        score = max(0.0, float(payload["score"]) / 100.0)
        reward = score * self.num_steps / (self.num_steps + self.steps) if done else 0.0
        self.reward += reward
        self.done = done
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

    def compute_metrics(self) -> Dict[str, float]:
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
        success_rate = 1.0 if self.done and self.score == 1.0 else 0.0
        return {
            "num_steps": num_steps,
            "num_formats": num_formats,
            "format_rate": format_rate,
            "total_reward": total_reward,
            "task_score": task_score,
            "success_rate": success_rate
        }
