import sys
# Hide training-only packages from the pytorch module. Transformers 4.51 (.tf4mtebvenv, llama-embed-nemotron)
# imports them on load if installed, and the module's versions are built for newer transformers:
#   deepspeed -> circular import with transformers; apex -> no apex.amp any more; peft -> same risk.
# Evaluation uses none of them. With this, find_spec() returns None and transformers skips them.
for _pkg in ("deepspeed", "apex", "peft"):
    sys.modules[_pkg] = None
import mteb
from mteb.cache import ResultCache
from sentence_transformers import SentenceTransformer
import sys
import os
languages = ["fra", "zho", "ita", "deu", "jpn", "bul", "fin", "hin", "ell", "fas", "ukr", "vie", "eng"]
langauges_tatoeba = [f"{i}-eng" for i in languages if i!="eng"]


def load_model(model_name):
    model = mteb.get_model(model_name)
    return model

task_groups = ("default", "webfaq", "all")
assert len(sys.argv) in (2, 3), f"Usage: mteb_evaluate.py <model> [{'|'.join(task_groups)}] (default: all)"
model_name = sys.argv[1]
task_group = sys.argv[2] if len(sys.argv) == 3 else "all"
assert task_group in task_groups, f"task group must be one of {task_groups}, got {task_group}"
if os.path.exists(model_name):
    # take basename and convert
    model_name = os.path.basename(model_name).replace("__", "/")   # for model loading
model = load_model(model_name)
# no model.eval(): mteb wrappers (AbsEncoder) are not torch modules and have no eval()

def get_tatoeba():
    # from ChatGPT
    # Get the Tatoeba task
    tatoeba = mteb.get_task("Tatoeba")
    # --- find which attribute in your installed mteb holds the list of subsets ---
    subsets = None
    for attr in ("available_subsets", "hf_subsets", "subsets"):
        if hasattr(tatoeba, attr):
            subsets = getattr(tatoeba, attr)
            break

    if subsets is None:
        raise RuntimeError(
            "Couldn't find subsets on the Tatoeba task. "
            "Print tatoeba.__dict__ (or dir(tatoeba)) to inspect available fields."
        )

    # Pick the subset names that correspond to eng-deu and eng-fin
    # (naming can vary slightly; this matches common MTEB conventions)
    wanted = langauges_tatoeba
    chosen = [s for s in subsets if s in wanted]

    if not chosen:
        raise RuntimeError(
            f"None of {wanted} found. Available subsets include e.g.: {subsets[:30]}"
        )

    # --- create a new task instance restricted to those subsets ---
    # In mteb 2.x, tasks commonly accept `task_langs` and/or `hf_subsets`/`eval_splits`.
    # For Tatoeba, restricting by hf_subsets is the usual route.
    tatoeba_restricted = mteb.get_task("Tatoeba", hf_subsets=chosen)
    return tatoeba_restricted

def get_webfaq():
    webfaq = mteb.get_task("WebFAQRetrieval")
    # --- find which attribute in your installed mteb holds the list of subsets ---
    subsets = None
    for attr in ("available_subsets", "hf_subsets", "subsets"):
        if hasattr(webfaq, attr):
            subsets = getattr(webfaq, attr)
            break

    if subsets is None:
        raise RuntimeError(
            "Couldn't find subsets on the WebFAQRetrieval task. "
            "Print webfaq.__dict__ (or dir(webfaq)) to inspect available fields."
        )

    # Pick the subset names that correspond to eng-deu and eng-fin
    # (naming can vary slightly; this matches common MTEB conventions)
    wanted = languages
    chosen = [s for s in subsets if s in wanted]

    if not chosen:
        raise RuntimeError(
            f"None of {wanted} found. Available subsets include e.g.: {subsets[:30]}"
        )

    # --- create a new task instance restricted to those subsets ---
    # In mteb 2.x, tasks commonly accept `task_langs` and/or `hf_subsets`/`eval_splits`.
    # For Tatoeba, restricting by hf_subsets is the usual route.
    webfaq_restricted = mteb.get_task("WebFAQRetrieval", hf_subsets=chosen)
    return webfaq_restricted


# Select tasks
default_tasks = mteb.get_tasks(tasks=[
                            "ARCChallenge", 
                            "SummEvalSummarization.v2",
                            "RTE3",
                            ], 
                            languages=languages
                            )

tatoeba_restricted = get_tatoeba()
webfaq_restricted = get_webfaq()
#print(default_tasks)
#print(tatoeba_restricted)
# WebFAQ is its own group because it is much slower than the others (hours vs minutes)
if task_group == "default":
    tasks = list(default_tasks) + [tatoeba_restricted]
elif task_group == "webfaq":
    tasks = [webfaq_restricted]
else:
    tasks = list(default_tasks) + [tatoeba_restricted] + [webfaq_restricted]

print(tasks)
# evaluate
outfile = f"/scratch/project_2022882/amanda/anonymous-repo/embedding-pair-retention/mteb_out/{model_name.replace('/', '__')}"
os.makedirs(outfile, exist_ok=True)

cache = ResultCache(cache_path=outfile)
results = mteb.evaluate(model, tasks=tasks, cache=cache, encode_kwargs={"batch_size": 8})
print(model_name)
print(results) # just in case 