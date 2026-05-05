import os

from rllm.environments.webshop.webshop_text import WebshopTextEnv


def main():
    base_url = os.getenv("WEBSHOP_API_BASE_URL")
    assert base_url is not None, "WEBSHOP_API_BASE_URL is not set"

    env = WebshopTextEnv(base_url=base_url)
    tasks = [
        {
            "random_seed": 0,
            "data_source": "webshop",
            "num_steps": 15,
            "task_index": 0
        },
        {
            "random_seed": 1,
            "data_source": "webshop",
            "num_steps": 15,
            "task_index": 1
        },
        {
            "random_seed": 2,
            "data_source": "webshop",
            "num_steps": 15,
            "task_index": 2
        },
    ]

    print("========== Reset Test ==========")
    for task in tasks:
        observation, information = env.reset(task)
        print("Observation:", observation)
        print("==========")

    actions = [
        "<action>search[headphones]</action>",
        "<action>click[next >]</action>",
        "<action>click[b096l3fnmr]</action>"
    ]

    print("========== Step Test ==========")
    for index in range(3):
        action = actions[index]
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
