import os

from rllm.environments.alfworld.alfworld_text import AlfworldTextEnv


def main():
    base_url = os.getenv("ALFWORLD_API_BASE_URL")
    assert base_url is not None, "ALFWORLD_API_BASE_URL is not set"

    env = AlfworldTextEnv(base_url=base_url)
    tasks = [
        {
            "random_seed": 0,
            "data_source": "alfworld",
            "num_steps": 50,
            "task_index": 0
        },
        {
            "random_seed": 1,
            "data_source": "alfworld",
            "num_steps": 50,
            "task_index": 1
        },
        {
            "random_seed": 2,
            "data_source": "alfworld",
            "num_steps": 50,
            "task_index": 2
        },
    ]

    print("========== Reset Test ==========")
    for task in tasks:
        observation, information = env.reset(task)
        print("Observation:", observation)
        print("==========")

    actions = [
        "<action>look</action>",
        "<action>go to bed 1</action>",
        "<action>examine bed 1</action>",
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
