from typing import Dict

from rllm.environments.sciworld.sciworld_text import SciworldTextEnv


class SciworldTextBaselineEnv(SciworldTextEnv):
    @staticmethod
    def from_dict(env_args: Dict) -> "SciworldTextBaselineEnv":
        return SciworldTextBaselineEnv(**env_args)

    instruction_template = """You have taken {current_steps} steps so far with {remaining_steps} steps remaining.\nPlease take an action right now by Python-style function calling. The action guidance is provided as follows:\n{guidance_text}\nFirst think step by step to determine the suitable action. Then provide your action within a\n```python\n...\n```\nblock. For example:\nI may find the fridge in the kitchen. Before that, I should first open the door to the kitchen.\n```python\nopen(\"door to kitchen\")\n```"""
