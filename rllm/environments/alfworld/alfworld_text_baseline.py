from typing import Tuple, Dict

from rllm.environments.alfworld.alfworld_text import AlfworldTextEnv


class AlfworldTextBaselineEnv(AlfworldTextEnv):
    @staticmethod
    def from_dict(env_args: Dict) -> "AlfworldTextBaselineEnv":
        return AlfworldTextBaselineEnv(**env_args)

    instruction_template = """You have taken {current_steps} steps so far with {remaining_steps} steps remaining.\nThe admissible actions are listed as follows:\n{action_text}\nPlease select a new action exactly from the list. First think step by step to determine the suitable admissible action. Then provide your action enclosed within <action>...</action> tags. For example:\nI need to examine cabinet 1. Before that, I should first get to it.\n<action>go to cabinet 1</action>"""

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
                "status": self.status,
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
            if self.done and self.reward == 0.0:
                self.status = "failed"
            self.history.append({
                "step": self.steps,
                "action": "null",
                "format": False,
                "reward": reward,
                "feedback": "invalid action",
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
                "action": None,
                "status": self.status,
                "feedback": feedback,
                "observation": observation,
                "format": False,
                "reward": reward
            }
            return observation, reward, self.done, information

        observation, reward, action_list, done = self._api_step(selected_action)
        self.observation_text = observation
        self.action_list = action_list
        success = done and reward > 0.0
        reward = 1.0 if success else 0.0
        self.steps += 1
        self.reward += reward
        self.done = done or self.steps >= self.num_steps
        if success:
            self.status = "succeeded"
        elif done:
            self.status = "failed"
        self.history.append({
            "step": self.steps,
            "action": selected_action,
            "format": True,
            "reward": reward,
            "feedback": self.observation_text,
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
            "status": self.status,
            "feedback": self._clip_context(feedback),
            "observation": observation,
            "format": True,
            "reward": reward
        }
        return observation, reward, self.done, information
