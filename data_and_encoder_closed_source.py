"""
Embed paired datasets with closed-source (API) embedding models.

Counterpart of data_and_encoder.py: reads the data the same way, embeds both columns,
and writes a dataset with the original columns + emb1, emb2, query_instructions,
document_instructions. Fitting is done separately (e.g. fit_paired_data.py with --embs).

Supported providers (chosen by model name prefix):
    OpenAI:  text-embedding-*   (needs OPENAI_API_KEY)
    Gemini:  gemini-embedding-* (needs GEMINI_API_KEY)

Instructions/prompts:
    OpenAI models have no native instruction mechanism, so --prompt is prepended to the text
    with the default template 'Instruct: <prompt>\nQuery: <text>' (same as the earlier
    closed-source runs and the default template in data_and_encoder.py).
    Gemini models use their native task_type instead (analogous to how embeddinggemma is
    handled in data_and_encoder.py): RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT for asymmetric tasks
    and SEMANTIC_SIMILARITY for symmetric tasks.
    As in data_and_encoder.py, symmetric tasks (rte*, tatoeba) get the instruction on both sides,
    asymmetric tasks only on the query (first column) side.
"""
import os
import random
import time
from os import makedirs, listdir
from os.path import exists, dirname, isfile

import numpy as np

from arguments import parser, parse_further
from data_and_encoder import read_paired_dataset, write_dataset

debug = True
def report(message):
    if debug:
        print(message, flush=True)
DO_NOT_OVERWRITE = True

# requests per API call; OpenAI also limits total tokens per request (300k), so keep this moderate
OPENAI_CHUNK_SIZE = 256
GEMINI_CHUNK_SIZE = 90
MAX_RETRIES = 6


#-----------------------------------------Providers------------------------------------------#

def get_provider(model_name):
    if model_name.startswith("text-embedding-"):
        return "openai"
    if model_name.startswith("gemini-embedding"):
        return "gemini"
    raise NotImplementedError(f"Unknown closed-source model {model_name}; expected text-embedding-* (OpenAI) or gemini-embedding-* (Gemini).")


_clients = {}
def get_client(provider):
    """Create clients lazily so that only the needed API key is required."""
    if provider not in _clients:
        if provider == "openai":
            from openai import OpenAI
            _clients[provider] = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        elif provider == "gemini":
            from google import genai
            _clients[provider] = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    return _clients[provider]


def with_retries(fn, *args, **kwargs):
    """Call fn, retrying with exponential backoff (rate limits, transient server errors)."""
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt * 5
            print(f"API call failed ({type(e).__name__}: {e}); retrying in {wait}s...", flush=True)
            time.sleep(wait)


def embed_openai(texts, model_name):
    client = get_client("openai")
    embeddings = []
    for i in range(0, len(texts), OPENAI_CHUNK_SIZE):
        chunk = texts[i : i + OPENAI_CHUNK_SIZE]
        result = with_retries(client.embeddings.create, input=chunk, model=model_name)
        # sort by index to be safe about ordering
        embeddings += [e.embedding for e in sorted(result.data, key=lambda e: e.index)]
        report(f"  {min(i + OPENAI_CHUNK_SIZE, len(texts))}/{len(texts)}")
    return embeddings


def embed_gemini(texts, model_name, task_type=None):
    from google.genai import types
    client = get_client("gemini")
    config = types.EmbedContentConfig(task_type=task_type) if task_type else None
    embeddings = []
    for i in range(0, len(texts), GEMINI_CHUNK_SIZE):
        chunk = texts[i : i + GEMINI_CHUNK_SIZE]
        result = with_retries(client.models.embed_content, model=model_name, contents=chunk, config=config)
        embeddings += [e.values for e in result.embeddings]
        report(f"  {min(i + GEMINI_CHUNK_SIZE, len(texts))}/{len(texts)}")
    return embeddings


#-----------------------------------------Instructions------------------------------------------#

def is_symmetric_task(data_name):
    """Same rule as get_instruction_formats() in data_and_encoder.py."""
    name = os.path.basename(data_name.rstrip("/")).lower()
    return name.startswith("rte") or "tatoeba" in name


def get_instructions(model_name, data_name, prompt):
    """
    Returns (query_side, document_side) instructions. For OpenAI these are text prefixes,
    for Gemini they are task_type names. None means no instruction.
    """
    if not prompt:
        return None, None
    provider = get_provider(model_name)
    symmetric = is_symmetric_task(data_name)
    if provider == "openai":
        prefix = f"Instruct: {prompt}\nQuery: "
        return prefix, (prefix if symmetric else None)
    elif provider == "gemini":
        if symmetric:
            return "SEMANTIC_SIMILARITY", "SEMANTIC_SIMILARITY"
        return "RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"


def embed(model_name, instruction, texts):
    """Embed texts with an (optional) instruction; returns L2-normalized embeddings as lists."""
    texts = list(texts)
    assert all(t.strip() for t in texts), "Found empty texts; the APIs reject these, filter them out first."
    provider = get_provider(model_name)
    report(f"Embedding {len(texts)} texts with {model_name}, instruction={instruction!r}")
    if provider == "openai":
        if instruction:
            texts = [instruction + t for t in texts]
        embs = embed_openai(texts, model_name)
    else:
        embs = embed_gemini(texts, model_name, task_type=instruction)
    # normalize, as in data_and_encoder.py (normalize_embeddings=True)
    embs = np.asarray(embs, dtype=np.float32)
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    return embs.tolist()


def check_prompt_reaches_model(model_name, instructions, text="This is a text example"):
    """
    Analogue of the check in data_and_encoder.py: the instructions must change the embedding.
    Checks each given (non-None) instruction against no instruction. Fails only if none of them
    has an effect: e.g. Gemini's default task type is RETRIEVAL_QUERY, so for retrieval-style
    datasets only the document side (RETRIEVAL_DOCUMENT) differs from the no-prompt embeddings.
    """
    without = np.array(embed(model_name, None, [text])[0])
    any_effect = False
    for instruction in dict.fromkeys(i for i in instructions if i):   # unique, keep order
        with_p = np.array(embed(model_name, instruction, [text])[0])
        cos = float(with_p @ without)
        report(f"Sanity: cosine(with {instruction!r}, without instruction) = {cos:.4f}")
        if cos > 0.9999:
            print(f"WARNING: instruction {instruction!r} gives the same embedding as no instruction "
                  "(it is probably the model's default).", flush=True)
        else:
            any_effect = True
    if not any_effect:
        raise RuntimeError("Instruction does not affect the model outputs.")


#-----------------------------------------Runner------------------------------------------#

def read_and_embed_paired_dataset(options):
    query_side_instruction, document_side_instruction = get_instructions(options.model_name, options.data_name, options.prompt)

    ds = read_paired_dataset(options)
    key1, key2 = options.columns

    if query_side_instruction or document_side_instruction:
        check_prompt_reaches_model(options.model_name, [query_side_instruction, document_side_instruction])

    report(f"""Sanity check:
        Using instructions
        {query_side_instruction=}
        {ds[key1][1]}
        {document_side_instruction=}
        {ds[key2][1]}
        """)
    embeds1 = embed(options.model_name, query_side_instruction, ds[key1])
    embeds2 = embed(options.model_name, document_side_instruction, ds[key2])

    ds = ds.add_column("emb1", embeds1)
    ds = ds.add_column("emb2", embeds2)
    ds = ds.add_column("query_instructions", [query_side_instruction] * len(ds))
    ds = ds.add_column("document_instructions", [document_side_instruction] * len(ds))
    embeds1 = np.array(embeds1)
    embeds2 = np.array(embeds2)
    print(f"Embedding done. Shape of embedded sentences: {embeds1.shape}, {embeds2.shape}")

    report(f"Writing embeddings to {options.embs}")
    if dirname(options.embs):
        makedirs(dirname(options.embs), exist_ok=True)
    write_dataset(ds, options.embs)
    return embeds1, embeds2, ds


if __name__ == "__main__":
    options = parser.parse_args()
    random.seed(options.seed)
    np.random.seed(options.seed)
    debug = options.debug
    options = parse_further(options)
    print(options)
    get_provider(options.model_name)  # fail early on unknown models
    # make white space systematic
    options.prompt = options.prompt.rstrip() if options.prompt is not None else options.prompt
    assert options.embs, "Give the embedding saving file (--embs) for data_and_encoder_closed_source.py"
    # skip if already calculated
    if isfile(options.embs) or (exists(options.embs) and len(listdir(options.embs)) > 0):
        if DO_NOT_OVERWRITE:
            print("Exiting, since embeddings exist already. Change global DO_NOT_OVERWRITE to disable this.")
            exit()

    read_and_embed_paired_dataset(options)
