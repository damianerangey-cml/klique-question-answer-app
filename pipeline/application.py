"""The Question and Answer App's components, as one pipeline.

Three service steps and two job steps. The service steps leave their services running (see service_step.py); the job
steps run and finish, as pipeline steps always have:

    chat-model    (a service: the llama.cpp catalogue app, shared by every app that calls it, found by its route)
    ingest-docs   (a job: versions the support articles as the dataset `Product docs`)

The apps are not steps. support-assistant (assistant/) starts its own vector store and embedding model as subtasks of
its main task - internal, no route, stopped with it - and loads the articles from the dataset into them; ticket-triage
(triage/) only calls the chat model.

Running the pipeline applies it: a service whose description has not changed keeps running untouched, a changed one is
replaced once its new instance answers, and a service whose state is set to `stopped` is stopped.

What can be changed from the pipeline's parameters, without touching the code:
  chat_model             the chat model (a GGUF file on Hugging Face)
  <service>_state        running or stopped, per service

Run it from a clone of this repository, or as a task created from it: python pipeline/application.py
"""
import glob
import json
import os

from clearml import PipelineController, Task

from ingest_pipeline import ingest_docs
from service_step import service

PIPELINE = "Question and Answer App"
PROJECT = os.environ.get("PROJECT", "Question and Answer App")
QUEUE = os.environ.get("QUEUE", "1XCPU")
DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
CHAT_MODEL = "ggml-org/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q4_K_M.gguf"


def llama(name: str, model: str, alias: str, embedding: bool = False) -> str:
    """Launch settings of the llama.cpp catalogue app, as its launch form sends them."""
    return json.dumps({
        "task_name": name, "project": PROJECT, "queue_name": QUEUE,
        "config_per_instance": [{
            "cli": "", "verbose": False, "no_mmap": False, "cont_batching": False, "embedding": embedding,
            "model": model, "alias": alias, "ngl": 9999, "temp": 0.8, "top_k": 40, "top_p": 0.9, "min_p": 0.9,
            "xtc_probability": 0, "xtc_threshold": 0.1, "typical": 1, "repeat_last_n": 64, "ctx_size": 8192,
            "rope_scaling": None, "rope_freq_base": None, "rope_freq_scale": None, "yarn_ext_factor": 1,
            "yarn_attn_factor": 1, "yarn_beta_fast": 32, "yarn_beta_slow": 1, "threads": None, "threads_batch": None,
            "tensor_split": "", "parallel": 1, "max_concurrent_requests": "10", "numa": None, "split_mode": "layer",
            "main_gpu": "",
        }],
        "debug": False, "log_disable": False, "enable_automatic_cpu_offloading": True,
        "enable_disk_model_swapping": False, "hf_token": "", "max_cuda_mem": "", "cuda_mem_mng_min_thr": "",
        "environment_vars_list": [], "max_idle_time_hour": "None", "last_activity_report_interval_seconds": 300,
    })


def address(step: str) -> str:
    return "${" + step + ".parameters.Service/address}"


if __name__ == "__main__":
    docs = {os.path.basename(p): open(p).read() for p in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md")))}
    pipe = PipelineController(name=PIPELINE, project=PROJECT, version="1.0.0", add_pipeline_tags=False)
    pipe.add_parameter("chat_model", CHAT_MODEL, "the chat model")
    pipe.add_parameter("docs_json", json.dumps(docs), "the product docs, from docs/ in the repository")
    for s in ("chat_model",):
        pipe.add_parameter(f"{s}_state", "running", f"{s.replace('_', '-')}: running or stopped")

    def service_step(step: str, parents: list[str] | None = None, **kwargs) -> None:
        name = step.replace("_", "-")
        pipe.add_function_step(
            name=step, function=service, parents=parents or [], cache_executed_step=False,
            function_kwargs=dict(pipeline=PIPELINE, name=name, route=f"qa-{name}", path=f"question-answer/{name}",
                                 state="${pipeline." + step + "_state}", **kwargs),
            function_return=["address"])

    service_step("chat_model", app="llama-cpp-model-deployment", health="/chat/v1/models",
                 launch=llama("chat-model", "${pipeline.chat_model}", "chat"))

    pipe.add_function_step(name="ingest_docs", function=ingest_docs, function_kwargs=dict(docs_json="${pipeline.docs_json}"),
                           function_return=["dataset_id"], cache_executed_step=False)
    pipe.start_locally(run_pipeline_steps_locally=True)
