import os

from rllm.environments.sciworld.sciworld_text import SciworldTextEnv


def main():
    base_url = os.getenv("SCIWORLD_API_BASE_URL")
    assert base_url is not None, "SCIWORLD_API_BASE_URL is not set"

    env = SciworldTextEnv(base_url=base_url)
    tasks = [
        {
            "random_seed": 0,
            "data_source": "sciworld",
            "num_steps": 20,
            "task_index": 0
        },
        {
            "random_seed": 1,
            "data_source": "sciworld",
            "num_steps": 20,
            "task_index": 1
        },
        {
            "random_seed": 2,
            "data_source": "sciworld",
            "num_steps": 20,
            "task_index": 2
        },
    ]

    print("========== Reset Test ==========")
    for task in tasks:
        observation, information = env.reset(task)
        print("Observation:", observation)
        print("==========")

    actions = [
        "```python\nopen('door to bathroom')\n```",
        "```python\ngoto('bathroom')\n```",
        "```python\nfocus('bathtub')\n```",
    ]

    print("========== Step Test ==========")
    for action in actions:
        observation, reward, done, information = env.step(action)
        print("Observation:", observation)
        print("==========")
        print("Reward:", reward)
        print("==========")
        print("Done:", done)
        print("==========")

    print("========== Close Test ==========")
    env.close()


if __name__ == "__main__":
    main()
