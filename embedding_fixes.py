"""Diagnostics and opt-in fixes for embedding models whose behaviour depends on the library version.

Background: dev/outlier_explanations/embedding_checks.md (reference code: compare_models.py there).
  * nvidia/llama-embed-nemotron-8b should be bidirectional. Its remote code relies on the hook
    LlamaModel._update_causal_mask, which transformers 5.x never calls -> runs causally.
    Fix: --attention bidirectional
  * intfloat/e5-mistral-7b-instruct is causal with last-token pooling, and the input must end with EOS.
    Fix: --eos add (and --attention causal to verify causality)
  * google/embeddinggemma-300m: transformers 5.x is already correct (bidirectional), leave it as it is.

With --attention default and --eos default nothing is changed: only diagnostics are logged
(the attention probe and the tokenizer check only read from the model).
"""
import inspect
import json
import sys

# models known to need a fix on Roihu (transformers 5.x); used only to print a warning
KNOWN_AFFECTED = {
    "llama-embed-nemotron": "--attention bidirectional",
    "e5-mistral-7b-instruct": "--attention causal --eos add",
}


def report(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def library_versions():
    import torch, transformers, sentence_transformers, tokenizers
    return {"torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "tokenizers": tokenizers.__version__}


def pooling_mode(model):
    """Return the pooling mode of the Pooling module ('lasttoken', 'mean', ...) or None."""
    for m in model:
        if type(m).__name__ != "Pooling":
            continue
        cfg = m.get_config_dict() if hasattr(m, "get_config_dict") else vars(m)
        if isinstance(cfg.get("pooling_mode"), str):
            return cfg["pooling_mode"]
        modes = [k[len("pooling_mode_"):] for k, v in cfg.items()
                 if k.startswith("pooling_mode_") and v is True]
        return "+".join(modes) if modes else None
    return None


def tokenizer_check(model, label=""):
    tok = model.tokenizer
    ids = tok(["Hello world, this is a test."])["input_ids"][0]
    toks = tok.convert_ids_to_tokens(ids)
    starts_bos = tok.bos_token_id is not None and ids[0] == tok.bos_token_id
    ends_eos = tok.eos_token_id is not None and ids[-1] == tok.eos_token_id
    report(f"  tokenizer{label}: {type(tok).__name__}, padding_side={tok.padding_side}, "
           f"pad={tok.pad_token!r}, bos={tok.bos_token!r}, eos={tok.eos_token!r}")
    report(f"  tokenizer{label}: sample -> {toks}  starts with BOS={starts_bos}, ends with EOS={ends_eos}")
    return {"sample": toks, "starts_bos": bool(starts_bos), "ends_eos": bool(ends_eos),
            "padding_side": tok.padding_side}


def model_diagnostics(model):
    hf = model[0].auto_model
    d = {"model_class": f"{type(hf).__module__}.{type(hf).__name__}",
         "dtype": str(next(hf.parameters()).dtype),
         "attn_implementation": getattr(hf.config, "_attn_implementation", None),
         "use_bidirectional_attention": getattr(hf.config, "use_bidirectional_attention", None),
         "sliding_window": getattr(hf.config, "sliding_window", None),
         "max_seq_length": model.max_seq_length,
         "pooling_mode": pooling_mode(model)}
    for k, v in d.items():
        report(f"  {k:28s}: {v}")
    return d


# ---------------------------------------------------------------------------
# EOS control
# ---------------------------------------------------------------------------
def set_eos(model, mode):
    """mode in {'default', 'add', 'none'}: rewrite the fast tokenizer's post-processor."""
    if mode == "default":
        return
    from tokenizers.processors import TemplateProcessing
    tok = model.tokenizer
    assert hasattr(tok, "backend_tokenizer"), "--eos requires a fast tokenizer"
    starts_bos = tokenizer_check(model, " (before --eos)")["starts_bos"]
    bos, eos = tok.bos_token, tok.eos_token
    assert eos is not None and tok.eos_token_id is not None, "--eos given but the tokenizer has no EOS token"
    pre = f"{bos} " if starts_bos else ""
    post = f" {eos}" if mode == "add" else ""
    special = []
    if starts_bos:
        special.append((bos, tok.bos_token_id))
    if mode == "add" and eos not in dict(special):
        special.append((eos, tok.eos_token_id))
    tok.backend_tokenizer.post_processor = TemplateProcessing(
        single=f"{pre}$A{post}",
        pair=f"{pre}$A{post} $B:1" + (f" {eos}:1" if mode == "add" else ""),
        special_tokens=special)
    report(f"  set tokenizer post-processor: single='{pre}$A{post}'")


def verify_against_reference(model, texts, instruction, embeddings, eos_mode, n=8, min_cos=0.999):
    """End-to-end check that model.encode() really used the fixed setup.

    Recomputes the first n embeddings by hand through the probed backbone (model[0].auto_model, with the
    fixed tokenizer and attention still active): tokenizer -> backbone -> pooling -> normalize, and
    compares them with what encode() returned. This does not rely on how sentence-transformers calls
    the model internally (in ST 6.3 neither a model[0].tokenize spy nor a forward hook on auto_model
    sees the encode() batches).
    With --eos add it also requires every hand-tokenized input to end with EOS.
    Raises on mismatch. Must be called BEFORE the fixes are undone. Returns a dict for the settings file.
    """
    import numpy as np
    import torch
    mods = [type(m).__name__ for m in model]
    if mods[0] != "Transformer" or any(m not in ("Transformer", "Pooling", "Normalize") for m in mods):
        raise RuntimeError(f"reference check: unsupported module stack {mods}, cannot verify the fixes")
    mode = pooling_mode(model)
    if mode not in ("lasttoken", "mean", "cls"):
        raise RuntimeError(f"reference check: unsupported pooling mode {mode!r}, cannot verify the fixes")

    hf, tok = model[0].auto_model, model.tokenizer
    hf.eval()
    dev = next(hf.parameters()).device
    n = min(n, len(texts))
    batch = [(instruction or "") + t for t in list(texts)[:n]]   # encode() prepends the prompt as a string
    feats = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=model.max_seq_length)
    ids, mask = feats["input_ids"].to(dev), feats["attention_mask"].to(dev)
    pos = torch.arange(ids.shape[1], device=dev).expand_as(ids)
    last_idx = (pos * mask.bool()).max(1).values                    # last real token, any padding side
    if eos_mode == "add":
        last = ids.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        bad = int((last != tok.eos_token_id).sum())
        if bad:
            raise RuntimeError(f"reference check: {bad}/{n} hand-tokenized inputs do not end with EOS")
    with torch.no_grad():
        h = hf(input_ids=ids, attention_mask=mask).last_hidden_state.float()
    if mode == "lasttoken":
        e = h[torch.arange(n, device=dev), last_idx]
    elif mode == "cls":
        e = h[:, 0]
    else:
        m = mask.unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
    ref = torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float64)
    got = np.asarray(embeddings[:n], dtype=np.float64)
    cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
    report(f"  reference check ({mode} pooling, {n} rows, padded batch): min cos {cos.min():.6f}, mean cos {cos.mean():.6f}")
    if cos.min() < min_cos:
        raise RuntimeError(f"reference check failed: encode() output differs from the fixed backbone "
                           f"(min cos {cos.min():.6f} < {min_cos}); the fixes did not reach encode()")
    return {"rows": n, "pooling": mode, "min_cos": float(cos.min()), "mean_cos": float(cos.mean())}


# ---------------------------------------------------------------------------
# Attention-mask control
# ---------------------------------------------------------------------------
def _padding_only_mask(orig_fn):
    """Wrap a create_*_mask function so it returns a padding-only (bidirectional) mask."""
    import torch
    sig = inspect.signature(orig_fn)

    def fn(*args, **kwargs):
        a = sig.bind_partial(*args, **kwargs).arguments
        mask = a.get("attention_mask")
        emb = a.get("input_embeds", a.get("inputs_embeds"))
        cfg = a.get("config")
        if mask is None or not torch.is_tensor(mask) or mask.dim() != 2:
            return None if mask is None else mask  # None => full attention; 4D masks passed through
        if bool(mask.all()):
            return None  # no padding => no mask needed (layers have is_causal=False)
        if getattr(cfg, "_attn_implementation", None) == "flash_attention_2":
            return mask
        dtype = emb.dtype if emb is not None else torch.float32
        m = mask[:, None, None, :].to(dtype)  # (b, 1, 1, k), broadcast over queries
        return (1.0 - m) * torch.finfo(dtype).min

    return fn


def _transformers_modules_of(hf):
    """The transformers modeling modules (own class + base classes) that build the masks."""
    mods = []
    for c in type(hf).__mro__:
        m = sys.modules.get(c.__module__)
        if m is not None and c.__module__.startswith("transformers.models.") and m not in mods:
            mods.append(m)
    return mods


def set_attention_mode(model, mode):
    """mode in {'default', 'causal', 'bidirectional'}. Returns an undo function."""
    if mode == "default":
        return lambda: None
    hf = model[0].auto_model
    undo = []
    remote = type(hf).__module__.startswith("transformers_modules")
    native_flag = (not remote) and hasattr(hf.config, "use_bidirectional_attention")
    layers = list(getattr(hf, "layers", []))
    if not layers:
        raise RuntimeError(f"--attention {mode}: model {type(hf).__name__} has no .layers, cannot set attention")

    # per-layer is_causal flag (used by sdpa / flash when no explicit mask is given)
    old_flags = [getattr(l.self_attn, "is_causal", None) for l in layers]
    for l in layers:
        l.self_attn.is_causal = (mode == "causal")
    undo.append(lambda: [setattr(l.self_attn, "is_causal", f) for l, f in zip(layers, old_flags)])
    report(f"  set self_attn.is_causal = {mode == 'causal'} in {len(layers)} layers")

    if hasattr(hf.config, "use_bidirectional_attention"):
        old = hf.config.use_bidirectional_attention
        hf.config.use_bidirectional_attention = (mode == "bidirectional")
        undo.append(lambda: setattr(hf.config, "use_bidirectional_attention", old))
        report(f"  set config.use_bidirectional_attention = {mode == 'bidirectional'}"
               f"{' (native support expected)' if native_flag else ''}")

    if mode == "bidirectional" and not native_flag:
        # do NOT do this for natively supported models (e.g. Gemma3), the sliding window would be lost
        for m in _transformers_modules_of(hf):
            for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
                if hasattr(m, name):
                    orig = getattr(m, name)
                    setattr(m, name, _padding_only_mask(orig))
                    undo.append(lambda m=m, name=name, orig=orig: setattr(m, name, orig))
                    report(f"  patched {m.__name__}.{name} -> padding-only mask")

    if mode == "causal" and remote and "_update_causal_mask" in type(hf).__dict__:
        # old transformers: the remote override is what makes it bidirectional -> use the stock one
        for base in type(hf).__mro__[1:]:
            if "_update_causal_mask" in base.__dict__:
                hf._update_causal_mask = base.__dict__["_update_causal_mask"].__get__(hf)
                undo.append(lambda: delattr(hf, "_update_causal_mask"))
                report(f"  replaced remote _update_causal_mask with {base.__name__} version")
                break

    return lambda: [u() for u in reversed(undo)]


def probe_attention(model):
    """Empirically check causality: change the LAST word of a sentence and see whether the hidden
    states of the tokens BEFORE it change (causal => they do not). Done without padding and inside a
    padded batch, since sdpa can behave differently in the two cases.
    Returns {"unpadded": "CAUSAL"|"BIDIRECTIONAL"|None, "padded": ...} (None = probe skipped)."""
    import torch
    hf, tok = model[0].auto_model, model.tokenizer
    hf.eval()  # no dropout in the probe (encode() would set eval mode anyway)
    dev = next(hf.parameters()).device
    s1, s2 = "The cat sat quietly on the mat", "The cat sat quietly on the dog"
    filler = "This is a much longer sentence that is only here so that the first sentence gets padded in the batch."

    def run(batch1, batch2):
        a = tok(batch1, return_tensors="pt", padding=True)
        b = tok(batch2, return_tensors="pt", padding=True)
        if a["input_ids"].shape != b["input_ids"].shape:
            return None
        keys = ("input_ids", "attention_mask")
        with torch.no_grad():
            ha = hf(**{k: a[k].to(dev) for k in keys}).last_hidden_state[0].float()
            hb = hf(**{k: b[k].to(dev) for k in keys}).last_hidden_state[0].float()
        ia, ib = a["input_ids"][0], b["input_ids"][0]
        pos = torch.nonzero(a["attention_mask"][0].bool()).squeeze(1).tolist()  # real tokens, any padding side
        diff_at = [p for p in pos if ia[p] != ib[p]]
        if not diff_at:
            return None
        prefix = [p for p in pos if p < diff_at[0]]
        xa, xb = ha[prefix], hb[prefix]
        return ((xa - xb).norm() / xa.norm()).item()

    out = {}
    for name, (b1, b2) in {"unpadded": ([s1], [s2]), "padded": ([s1, filler], [s2, filler])}.items():
        try:
            rel = run(b1, b2)
        except Exception as e:  # diagnostics must never break a default run
            report(f"  attention probe ({name}): failed ({e.__class__.__name__}: {e})")
            out[name] = None
            continue
        if rel is None:
            report(f"  attention probe ({name}): skipped (token lengths differ)")
            out[name] = None
            continue
        out[name] = "CAUSAL" if rel < 1e-4 else "BIDIRECTIONAL"
        report(f"  attention probe ({name}): prefix change after editing last word = {rel:.2e} "
               f"-> effectively {out[name]}")
    return out


def verify_attention(probe, mode):
    """Raise if a forced attention mode did not take effect."""
    if mode == "default":
        return
    seen = {k: v for k, v in probe.items() if v is not None}
    if not seen:
        raise RuntimeError(f"--attention {mode}: attention probe could not run, cannot verify")
    wrong = {k: v for k, v in seen.items() if v != mode.upper()}
    if wrong:
        raise RuntimeError(f"--attention {mode} did not take effect: probe says {wrong}")
    report(f"  attention verified: {mode.upper()} ({', '.join(seen)})")


# ---------------------------------------------------------------------------
# Glue for data_and_encoder.py
# ---------------------------------------------------------------------------
def warn_if_known_affected(model_name, attention, eos):
    for key, fix in KNOWN_AFFECTED.items():
        if key in model_name.lower() and attention == "default" and eos == "default":
            report(f"WARNING: {model_name} is known to embed incorrectly with default settings on "
                   f"transformers 5.x (see dev/outlier_explanations/embedding_checks.md). Use {fix}.")


def prepare_model(model, model_name, attention="default", eos="default"):
    """Log diagnostics, apply the requested (opt-in) fixes, and verify them.
    Returns (undo_function, settings_dict)."""
    report("Embedding diagnostics:")
    warn_if_known_affected(model_name, attention, eos)
    settings = {"versions": library_versions(), "attention_mode": attention, "eos_mode": eos}
    report(f"  versions: {settings['versions']}")
    settings["model"] = model_diagnostics(model)
    settings["tokenizer"] = tokenizer_check(model)
    if eos == "default" and settings["model"]["pooling_mode"] == "lasttoken" and not settings["tokenizer"]["ends_eos"]:
        report("WARNING: last-token pooling model, but the tokenizer does not append EOS. "
               "Check whether the model card requires EOS; if so use --eos add.")
    if eos != "default":
        set_eos(model, eos)
        settings["tokenizer_after_eos_fix"] = tokenizer_check(model, " (after --eos)")
    undo = set_attention_mode(model, attention)
    try:
        settings["attention_probe"] = probe_attention(model)
        verify_attention(settings["attention_probe"], attention)
    except Exception:
        undo()
        raise
    return undo, settings


def write_settings(settings, embs_path):
    path = embs_path.rstrip("/") + ".settings.json"
    with open(path, "w") as f:
        json.dump(settings, f, indent=2, default=str)
    report(f"Embedding settings written to {path}")
