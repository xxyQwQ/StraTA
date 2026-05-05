import os
import json
import threading
import multiprocessing as mp

from .environment import SingleAlfredTWEnv
from .utils import load_config, process_ob

# Seconds to wait for a response from a worker process before raising a timeout.
_WORKER_TIMEOUT = 300


def _env_worker(config: dict, data_path: str, cmd_q: mp.Queue, res_q: mp.Queue):
    """
    Target function for each env subprocess.

    Owns a single AlfWorld gym env and processes commands from cmd_q, writing
    results back to res_q.  Running each env in a dedicated process removes GIL
    contention and allows all envs to reset / step truly in parallel.

    Protocol (tuples placed on cmd_q / res_q):
        cmd_q <- ("reset", game_file: str, seed: int)
        cmd_q <- ("step",  action: str)
        cmd_q <- ("stop",)
        res_q -> ("ready", None)          -- after successful init
        res_q -> ("init_error", msg: str) -- if init fails
        res_q -> ("ok",    payload)       -- successful reset / step
        res_q -> ("error", msg: str)      -- exception in reset / step
    """
    os.environ["ALFWORLD_DATA"] = data_path

    try:
        env_obj = SingleAlfredTWEnv(config)
        gym_env = env_obj.init_env(batch_size=1)
    except Exception as exc:
        res_q.put(("init_error", str(exc)))
        return

    res_q.put(("ready", None))

    while True:
        try:
            msg = cmd_q.get()
        except Exception:
            break

        cmd = msg[0]

        if cmd == "reset":
            _, game_file, seed = msg
            try:
                gym_env.gamefiles = [game_file]
                gym_env.seed(seed)
                ob, info = gym_env.reset()
                res_q.put(("ok", (ob, info)))
            except Exception as exc:
                res_q.put(("error", str(exc)))

        elif cmd == "step":
            _, action = msg
            try:
                ob, _, done, info = gym_env.step([action])
                res_q.put(("ok", (ob, done, info)))
            except Exception as exc:
                res_q.put(("error", str(exc)))

        elif cmd == "stop":
            break


class ALFWorld_Wrapper:
    def __init__(self, **kwargs):
        # load data_path
        self.data_path = kwargs.get("data_path", None)
        if self.data_path is None:
            raise Exception("missing parameter data_path")
        os.environ["ALFWORLD_DATA"] = self.data_path

        # load config for alfworld benchmark
        self.config_path = kwargs.get("config_path", None)
        if self.config_path is None:
            raise Exception("missing parameter config_path")
        self.config = load_config(self.config_path)

        self._max_id = 0
        self.ls: list[int] = []
        self._cmd_qs: dict[int, mp.Queue] = {}  # per-env command queues
        self._res_qs: dict[int, mp.Queue] = {}  # per-env result queues
        self._procs: dict[int, mp.Process] = {}  # per-env worker processes
        self.info: dict[int, dict] = {}
        self.games: list[str] = []
        self._lock = threading.Lock()

        train_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "train"
        )
        test_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "valid_seen"
        )

        train_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_train.json",
        )
        test_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_test.json",
        )

        with open(train_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        train_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

        with open(test_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        test_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

    def __del__(self):
        for idx in list(self.ls):
            self.close(idx)

    def _check_id(self, idx: int, is_reset: bool = False):
        if idx not in self.info:
            raise NameError(f"The id {idx} is not valid.")
        if self.info[idx]["deleted"]:
            raise NameError(f"The task with environment {idx} has been deleted.")
        if not is_reset and self.info[idx]["done"]:
            raise NameError(f"The task with environment {idx} has finished.")

    def create(self):
        """Spawn a new worker process owning a fresh AlfWorld gym env."""
        try:
            with self._lock:
                idx = self._max_id
                self._max_id += 1

            cmd_q: mp.Queue = mp.Queue()
            res_q: mp.Queue = mp.Queue()
            proc = mp.Process(
                target=_env_worker,
                args=(self.config, self.data_path, cmd_q, res_q),
                daemon=True,
            )
            proc.start()

            # Block until the worker signals it has finished initialising.
            status, msg = res_q.get(timeout=_WORKER_TIMEOUT)
            if status == "init_error":
                proc.terminate()
                raise RuntimeError(f"Worker initialisation failed: {msg}")

            with self._lock:
                self._cmd_qs[idx] = cmd_q
                self._res_qs[idx] = res_q
                self._procs[idx] = proc
                self.info[idx] = {"done": False, "reward": 0, "deleted": False}
                self.ls.append(idx)

            print(f"-------Env {idx} created--------")
            payload = {"id": idx}
        except Exception as exc:
            payload = {"error": str(exc)}
        return payload

    def reset(self, idx: int, game: int, world_type: str):
        if world_type not in ("Text", "Embody", "Hybrid"):
            return {"error": 'world_type must be one of "Text", "Embody" and "Hybrid"'}
        try:
            self._check_id(idx, is_reset=True)
            self._cmd_qs[idx].put(("reset", self.games[game], 1234))
            status, result = self._res_qs[idx].get(timeout=_WORKER_TIMEOUT)
            if status == "error":
                raise RuntimeError(result)
            ob, info = result
            ob = "\n".join(ob[0].split("\n\n")[1:])
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "id": idx,
                "observation": ob,
                "available_actions": available_actions,
                "task_type": "/".join(info["extra.gamefile"][0].split("/")[-3:-1]),
            }
            self.info[idx] = {
                "world_type": world_type,
                "game": game,
                "observation": ob,
                "available_actions": available_actions,
                "done": False,
                "reward": 0,
                "deleted": False,
            }
        except Exception as exc:
            payload = {"error": str(exc)}
        return payload

    def step(self, idx: int, action: str):
        try:
            self._check_id(idx)
            self._cmd_qs[idx].put(("step", action))
            status, result = self._res_qs[idx].get(timeout=_WORKER_TIMEOUT)
            if status == "error":
                raise RuntimeError(result)
            ob, done, info = result
            ob = process_ob(ob[0])
            reward = float(info["won"][0])
            done = done[0]
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "observation": ob,
                "reward": reward,
                "available_actions": available_actions,
                "done": done,
            }
            self.info[idx].update(payload)
        except Exception as exc:
            payload = {"error": str(exc)}
        return payload

    def close(self, idx: int):
        try:
            self._check_id(idx, is_reset=True)
            self._cmd_qs[idx].put(("stop",))
            self._procs[idx].join(timeout=_WORKER_TIMEOUT)
            if self._procs[idx].is_alive():
                self._procs[idx].terminate()
                self._procs[idx].join(timeout=2)
            with self._lock:
                if idx in self.info:
                    self.info[idx]["deleted"] = True
                if idx in self.ls:
                    self.ls.remove(idx)
                self._cmd_qs.pop(idx, None)
                self._res_qs.pop(idx, None)
                self._procs.pop(idx, None)
                self.info.pop(idx, None)
            print(f"-------Env {idx} closed--------")
            return True
        except Exception as exc:
            print("Error id:", idx)
            return {"error": str(exc)}

    def get_observation(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["observation"]
        except Exception as exc:
            return {"error": str(exc)}

    def get_available_actions(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["available_actions"]
        except Exception as exc:
            return {"error": str(exc)}

    def get_detailed_info(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]
        except Exception as exc:
            return {"error": str(exc)}


os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/.cache/alfworld")
server = ALFWorld_Wrapper(
    data_path=os.environ["ALFWORLD_DATA"],
    config_path=os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "configs", "base_config.yaml"
    ),
)
