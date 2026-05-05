from typing import Tuple, Dict

from rllm.environments.webshop.webshop_text import WebshopTextEnv


class WebshopTextBaselineEnv(WebshopTextEnv):
    @staticmethod
    def from_dict(env_args: Dict) -> "WebshopTextBaselineEnv":
        return WebshopTextBaselineEnv(**env_args)

    instruction_template = """You have taken {current_steps} steps with {remaining_steps} steps remaining.\nThe admissible actions are listed as follows:\n{action_text}\nPlease take an action right now. First think step by step to decide the next action. Then provide your action enclosed within <action>...</action> tags. For example:\nThe item satisfies the user's requirements. I need to directly purchase it.\n<action>click[buy now]</action>"""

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
        reward = 1.0 if success else 0.0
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
