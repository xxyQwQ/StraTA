import hydra

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.environments.alfworld.alfworld_text import AlfworldTextEnv
from rllm.environments.alfworld.alfworld_text_baseline import AlfworldTextBaselineEnv
from rllm.workflows.baseline_workflow import BaselineWorkflow
from rllm.workflows.strata_workflow import StrataWorkflow


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    method = config.experiment.method
    if method == "ppo":
        workflow_cls = BaselineWorkflow
        workflow_args = dict(config.rllm.workflow.workflow_args)
        workflow_args["env_cls"] = AlfworldTextBaselineEnv
    elif method == "grpo":
        workflow_cls = BaselineWorkflow
        workflow_args = dict(config.rllm.workflow.workflow_args)
        workflow_args["env_cls"] = AlfworldTextBaselineEnv
    elif method == "strata":
        workflow_cls = StrataWorkflow
        workflow_args = dict(config.rllm.workflow.workflow_args)
        workflow_args["env_cls"] = AlfworldTextEnv
    else:
        raise ValueError(f"Method {method} is unsupported.")

    train_dataset = DatasetRegistry.load_dataset("alfworld_text", "train")
    val_dataset = DatasetRegistry.load_dataset("alfworld_text", "test")
    if train_dataset is None or val_dataset is None:
        raise ValueError("The dataset is empty.")

    trainer = AgentTrainer(
        workflow_class=workflow_cls,
        workflow_args=workflow_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
