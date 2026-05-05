def safe_import(module_path, class_name):
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None


# Import environment classes
ENV_CLASSES = {
    "alfworld": safe_import("rllm.environments.alfworld.alfworld_text", "AlfworldTextEnv"),
    "webshop": safe_import("rllm.environments.webshop.webshop_text", "WebshopTextEnv"),
    "sciworld": safe_import("rllm.environments.sciworld.sciworld_text", "SciworldTextEnv"),
}

# Import agent classes
AGENT_CLASSES = {}

WORKFLOW_CLASSES = {
    "baseline_workflow": safe_import("rllm.workflows.baseline_workflow", "BaselineWorkflow"),
    "strata_workflow": safe_import("rllm.workflows.strata_workflow", "StrataWorkflow"),
}

# Filter out None values for unavailable imports
ENV_CLASS_MAPPING = {k: v for k, v in ENV_CLASSES.items() if v is not None}
AGENT_CLASS_MAPPING = {k: v for k, v in AGENT_CLASSES.items() if v is not None}
WORKFLOW_CLASS_MAPPING = {k: v for k, v in WORKFLOW_CLASSES.items() if v is not None}
