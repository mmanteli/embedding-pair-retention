import pandas as pd
import numpy as np
from datasets import load_dataset, load_from_disk, DatasetDict, Dataset, Value
import pickle
import random
from sentence_transformers import SentenceTransformer
from os import makedirs
from os.path import exists, dirname, isfile, basename
import torch
from ast import literal_eval
# for testing debug is always true
debug=True
def report(message):
    if debug:
        print(message, flush=True)
DO_NOT_OVERWRITE = True


# import agument parsing from another file
# contains definitions and futher parsing
from arguments import parser, parse_further
# opt-in fixes for library-version dependent models (nemotron, e5-mistral), see embedding_fixes.py
from embedding_fixes import prepare_model, verify_against_reference, write_settings


# snowflake formats
def get_detailed_instruct_snowflake(task_description: str, query: str) -> str:
    return f'Represent this sentence for searching relevant passages: {query}'
def get_detailed_instruct_snowflake_v2(task_description: str, query: str) -> str:
    return f'query: {query}'
# gemma has specific task descriptions, but not for all tasks
# https://gemma.ai/models/embeddinggemma/model-card-v1/#prompt-instructions
# to keep things comparable, use the retrieval one for all, as this is framed as retrieval
def get_detailed_instruct_gemma(task_description: str, query: str) -> str:
    return f'task: search result | query: {query}'
def get_detailed_instruct_gemma_STS(task_description: str, query: str) -> str:
    return f'task: sentence similarity | query: {query}'
def get_detailed_instruct_gemma_document_side(task_description: str, query: str) -> str:
    return f'title: None | text: {query}'
def get_detailed_instruct_Qwen(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'
# Default: used by infloat llama-nemotron, KaLM (and arguably Qwen above)
def get_detailed_instruct_default(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery: {query}'
def no_instruct(task_description: str, query: str):
    return ""

def get_instruction_formats(model_name, data_name):
    # data_name is usually a full path, so match on the basename
    dataset_basename = basename(data_name.rstrip("/")).lower()
    if dataset_basename.startswith("rte") or "tatoeba" in dataset_basename: # STS or bitext task: add instruction to both sides
        # return the same for both query and document
        # Gemma has a special case
        if "snowflake" in model_name.lower():
            if "v2.0" in model_name:
                return get_detailed_instruct_snowflake_v2, get_detailed_instruct_snowflake_v2  
            else:
                return get_detailed_instruct_snowflake, get_detailed_instruct_snowflake
        elif "embeddinggemma" in model_name.lower():
            return get_detailed_instruct_gemma_STS, get_detailed_instruct_gemma_STS
        if "qwen3-embedding" in model_name.lower():
            return get_detailed_instruct_Qwen, get_detailed_instruct_Qwen
        else: 
            return get_detailed_instruct_default, get_detailed_instruct_default
    else:
        # return the query side instruction and "" for document,
        # except for gemma, that has the special case
        if "snowflake" in model_name.lower():
            if "v2.0" in model_name:
                return get_detailed_instruct_snowflake_v2, no_instruct 
            else:
                return get_detailed_instruct_snowflake, no_instruct 
        elif "embeddinggemma" in model_name.lower():
            return get_detailed_instruct_gemma, get_detailed_instruct_gemma_document_side
        if "qwen3-embedding" in model_name.lower():
            return get_detailed_instruct_Qwen, no_instruct 
        else: 
            return get_detailed_instruct_default, no_instruct 
        
"""
Qwen instructions for example
# Encode the queries and documents. Note that queries benefit from using a prompt
# Here we use the prompt called "query" stored under `model.prompts`, but you can
# also pass your own prompt via the `prompt` argument
query_embeddings = model.encode(queries, prompt_name="query")
document_embeddings = model.encode(documents)
...
# transformers usage examples gives the template fully:
def get_detailed_instruct_default(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'
"""

#-------------------------------------------Datasets---------------------------------------------#

def flatten_dataset(ds, predefined_split):
    if predefined_split:
        return ds[predefined_split]
    else:
        try:
            return ds["train"]
        except:
            try:
                return ds["validation"]
            except:
                return ds["test"]
                

def read_paired_dataset(options):
    """Read a dataset with 2 columns with some for of correspondence (translation etc.)"""

    data_name_or_path = options.data_name

    # try reading with multiple formats
    if ".jsonl" in data_name_or_path:
        ds = load_dataset("json", data_files=data_name_or_path)
    elif ".tsv" in data_name_or_path:
        ds = load_dataset("csv", delimiter = "\t", data_files=data_name_or_path)
    elif ".csv" in data_name_or_path:
        ds = load_dataset("csv", delimiter = ",", data_files=data_name_or_path)
    else:
        data_to_search = options.data_name
        if options.data_split:
            data_to_search += f":{options.data_split}"
        if exists(data_to_search):   # local dataset
            report(f"Loading {data_to_search} from disk")
            ds = load_from_disk(data_to_search)
        else:
            # try from huggingface
            try:
                if options.data_split:
                    # here split means language or other subset selection
                    ds = load_dataset(options.data_name, options.data_split)
                    report("Loaded dataset from huggingface hub")
                else:
                    ds = load_dataset(options.data_name)
                    report("Loaded dataset from huggingface hub")
            except:
                raise Exception(f"Cannot download dataset {options.data_name} from local disk nor from from Huggingface Hub.")
    report(f"Dataset read:\n{ds}")

    #try to flatten, --train_validation_test_split contains the split, if not, train>validation>test
    if isinstance(ds, DatasetDict):
        ds = flatten_dataset(ds, options.train_validation_test_split)
    

    # check whether it is in the correct format
    assert not isinstance(ds, DatasetDict), f"Dataset is still in DatasetDict format, please flatten it, for example by adding a key to --train_validation_test_split: \n{ds}"
    assert len(ds) > 0, f"Read an empty dataset"
    assert options.columns[0] in ds.column_names and options.columns[0] in ds.column_names, f"Given columns {options.columns} not found in dataset column names:\n{ds.column_names}."

    # if defined, select rows with --labels
    if options.labels:
        report(f"Filtering the dataset based on {options.labels}...")
        label_column, accepted_value = options.labels
        assert label_column in ds.column_names, f"Label column given, but no such column exists: {label_column} vs {ds.column_names}"
        if accepted_value not in set(np.unique(ds[label_column])):
            # it might be an integer/boolean mixup, try to parse that:
            accepted_value = literal_eval(accepted_value)
            assert accepted_value in set(np.unique(ds[label_column])), f"Could not find any {accepted_value} values in column {label_column}."
        ds = ds.filter(lambda x: x[label_column]==accepted_value)
        report(f"After filtering:\n{ds}")
        assert len(ds) > 0, f"Filtering with {options.labels} resulted in empty dataset."
    
    #downsample, if defined by params:
    total_rows = len(ds)
    if options.downsample and options.downsample < total_rows:
        report("Downsampling the dataset...")
        # generate a list of random indices
        random_indices = random.sample(range(total_rows), options.downsample)
        # select the rows using the random indices
        ds = ds.select(random_indices)

    # assign all values to strings (as we will be embedding them)
    # this for datasets with numerical labels; NOTE that using them might not be wise 
    # as the embeddings are likely bad for a single number
    # consider transforming them into "this sentence is negative" ect.
    for feat, typ in ds.features.items():
        if feat in options.columns and typ != Value('string'):   # i.e. anything we embed -> to string
            ds = ds.cast_column(feat, Value('string'))
    
    print(f"Dataset loaded, after row-selection, downsamplic and other filtering:\n{ds}")
    # all done
    return ds


#----------------------------------------Embedding models------------------------------------------#

def check_prompt_reaches_model(model, prompt="Instruction for task", text="This is a text example"):
    model.default_prompt_name = None
    seen = []
    orig_tokenize = model.tokenize

    def spy(texts, *args, **kwargs):
        seen.extend(texts)
        return orig_tokenize(texts, *args, **kwargs)

    model.tokenize = spy
    try:
        with_p = model.encode([text], prompt=prompt, normalize_embeddings=True)
    except Exception as e:
        print(e)
    finally:
        del model.tokenize  # restore the class method
    
    without = model.encode([text], prompt=None, normalize_embeddings=True)
    #print(with_p.shape)
    #print(without.shape)
    cos = float((with_p * without).sum())
    #print(seen)
    #in_text = bool(seen) and seen[0].startswith(prompt)
    #print(f"text seen by tokenizer: {seen[0]!r}")
    #print(f"prefix present: {in_text} ")
    report(f"Sanity: cosine(with prompt, without prompt) = {cos:.4f}")
    #if not in_text:
    #    print("WARNING: prompt was not prepended to the tokenizer input")
    if cos > 0.9999:
        print("WARNING: embedding unchanged, so the prompt does not influence the model")
        raise RuntimeError("Instruction does not affect the model outputs.")
    #return in_text, cos

def load_model(model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = SentenceTransformer(
                model_name,
                trust_remote_code=True,
                device=device,
                model_kwargs={"attn_implementation": "sdpa"}
            )
    except ValueError as e:
        # some custom-code models (e.g. jina-embeddings-v2) do not support sdpa;
        # fall back to the model's default attention implementation
        if "scaled_dot_product_attention" not in str(e) and "sdpa" not in str(e).lower():
            raise
        print(f"sdpa attention not supported, loading with default attention instead ({e.__class__.__name__})")
        model = SentenceTransformer(
                model_name,
                trust_remote_code=True,
                device=device,
            )
    print("Model loaded")
    return model


def embed(model, instruction, input_texts, batch_size=32):
    """Embed given texts with given model."""
    model.default_prompt_name = None  # make sure no instruction is applied implicitly inside the model
    report("Embedding...")

    if instruction:
        return model.encode(input_texts,
                            prompt=instruction, 
                            convert_to_tensor=False,
                            normalize_embeddings=True,
                            batch_size=batch_size)
    else:
        return model.encode(input_texts,
                            prompt="",
                            convert_to_tensor=False,
                            normalize_embeddings=True,
                            batch_size=batch_size)


#---------------------------------Reading and writing embeddings-----------------------------------#

def read_pickled_data(path):
    """Read embeddings that are pickled hf-dataset"""
    report(f'Reading embeddings form {path}...')
    with open(path, "rb") as f:
        data = pickle.load(f)
    # flatten in case
    if isinstance(data, DatasetDict):
        data = flatten_dataset(data, None)
    if not isinstance(data, Dataset):
        try: 
            data = Dataset.from_dict(data)
        except:
            raise NotImplementedError("Pickled data is assumed to be a huggingface dataset or to be able to be parsed as such.")
    return data

def read_formatted_data(path):
    """Read embeddings from common filetypes"""
    report(f'Reading embeddings form {path}...')
    if ".jsonl" in path:
        ds = load_dataset("json", data_files=path)
    elif ".tsv" in path:
        ds = load_dataset("csv", delimiter = "\t", data_files=path)
    elif ".csv" in path:
        ds = load_dataset("csv", delimiter = ",", data_files=path)
    else: # try from huggingface or disk in the hf format
        try:
            ds = load_from_disk(path)
        except:
            try:
                ds = load_dataset(path)
            except:
                raise NotImplementedError(f"Cannot read embeddings from {path}, file type can be .pkl .csv .tsv .jsonl .hf")
    if isinstance(ds, DatasetDict):
        ds = flatten_dataset(ds, None)
    return ds



def write_pkl(ds, path):
    report(f"Writing pickled data to {path}")
    # remove the dependence to arrow files; makes pickles unopenable
    # i.e. make it a dict than can be easily read later
    data = {col: list(ds[col]) for col in ds.column_names}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    report("Writing done")
    

def write_hf(ds, path):
    report(f"Saving dataset to Hugging Face format in {path}")
    ds.save_to_disk(str(path))
    report("Writing done")

def write_dataset(ds, path):
    if ".pkl" in path:
        write_pkl(ds, path)
    else:
        write_hf(ds, path)


#-----------------------------------Encoding "runners"-------------------------------------#


def read_precalculated_embeddings(path, columns, filt=None):
    """Read a file containing a dataset with texts and precalculated embeddings."""
    if ".pkl" in path:
        ds = read_pickled_data(path)
    else:
        ds = read_formatted_data(path)
    if filt:
        if "summeval" not in path:
            column, key = filt
            ds = ds.filter(lambda example: example[column]==key)
            report(f"After filtering with {filt}; {len(ds)}")
        else:
            pass # summeval only one source possibility
    t1 = np.array(ds[columns[0]])
    t2 = np.array(ds[columns[1]])
    print(f'Read pre-calculated embeddings, shape: {t1.shape}, {t2.shape}')
    return t1, t2, ds, None  # None for model, we never downloaded it


def read_and_embed_paired_dataset(options):
    """Read a dataset and embed text instances. If --embs given, write them as well."""
    # set instruction forwarding based on model name
    get_instruct_q, get_instruct_d = get_instruction_formats(options.model_name, options.data_name)
    # get the instruction/prompt if defined, else None
    # get the instructions (without the added query, hence "" -> we use model.encode() to set prompt)
    query_side_instruction=get_instruct_q(options.prompt, "") if options.prompt else None
    # this below directs to empty string most of the time:
    document_side_instruction = get_instruct_d(options.prompt, "") if options.prompt else None

    # read the data
    ds = read_paired_dataset(options)

    model = load_model(options.model_name)
    if options.prompt:
        check_prompt_reaches_model(model)
        del model
        model = load_model(options.model_name)
    # diagnostics + opt-in fixes (--attention / --eos); with the defaults nothing is changed
    attention_mode = getattr(options, "attention", "default") or "default"
    eos_mode = getattr(options, "eos", "default") or "default"
    undo_fixes, settings = prepare_model(model, options.model_name, attention_mode, eos_mode)
    # encode in batches:
    embeds1 = []
    embeds2 = []
    key1, key2 = options.columns   # columns to encode

    report("Starting embedding/encoding...")
    report(f"""Sanity check:
        Using instructions 
        {query_side_instruction=} 
        {ds[key1][1]}
        {document_side_instruction=}
        {ds[key2][1]}
        """)
    try:
        embeds1.extend(embed(model, query_side_instruction, ds[key1], options.batch_size))
        embeds2.extend(embed(model, document_side_instruction, ds[key2], options.batch_size))
        if attention_mode != "default" or eos_mode != "default":
            # check that encode() really used the fixed setup (must run before undo_fixes)
            settings["reference_check"] = {
                key1: verify_against_reference(model, ds[key1], query_side_instruction, embeds1, eos_mode),
                key2: verify_against_reference(model, ds[key2], document_side_instruction, embeds2, eos_mode)}
    finally:
        undo_fixes()  # remove monkeypatches (no-op with the defaults)
    settings["query_instructions"] = query_side_instruction
    settings["document_instructions"] = document_side_instruction

    # add them to the dataset
    ds = ds.add_column(f"emb1", embeds1)
    ds = ds.add_column(f"emb2", embeds2)
    ds = ds.add_column("query_instructions", [query_side_instruction]*len(ds))
    ds = ds.add_column("document_instructions",[document_side_instruction]*len(ds))
    embeds1 = np.array(embeds1)
    embeds2 = np.array(embeds2)
    print(f'Embedding done. Shape of embedded sentences: {embeds1.shape}, {embeds2.shape}')
    if options.embs is not None:
        report(f"Writing embeddings to {options.embs}")
        makedirs(dirname(options.embs), exist_ok=True)
        write_dataset(ds, options.embs)
        write_settings(settings, options.embs)  # sidecar <embs>.settings.json, the pickle format is unchanged
    return embeds1, embeds2, ds, model



if __name__=="__main__":
    options = parser.parse_args()
    seed = options.seed
    random.seed(seed)
    np.random.seed(seed)
    debug = options.debug
    options = parse_further(options)
    print(options)
    # make white space systematic
    options.prompt = options.prompt.rstrip() if options.prompt is not None else options.prompt
    # for this script we definitely want to save the embeddings
    assert options.embs, "Give the embeddding saving file for data_and_encoder.py"
    # if we have already calculated skip
    if isfile(options.embs) or (exists(options.embs) and ".hf" in options.embs):
        if DO_NOT_OVERWRITE:
            print("Exiting, since embeddings exists already. Change global DO_NOT_OVERWRITE do disable this.")
            exit()
    
    # read and embed
    read_and_embed_paired_dataset(options)