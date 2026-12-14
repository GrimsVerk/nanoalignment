"""LoRA for Tier 2 post-training (tier2-1, 2026-12-14).

Base weights stay bf16 and frozen; adapters on every linear projection (not the output
head) are trained in fp32. Checkpoints are always saved merged, as plain weights with the
base model's names, so vLLM, the eval and the next stage load them like any checkpoint.
"""


def wrap(model, rank: int):
    """Return the peft model with fresh LoRA adapters (alpha = 2 x rank, no dropout)."""
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none", target_modules="all-linear")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(torch.float32)
    return model


def is_peft(model) -> bool:
    return hasattr(model, "merge_adapter") and hasattr(model, "get_base_model")


def merged_items(model):
    """Yield (name, tensor) of the plain merged weights under the base model's names, one at
    a time. Out of place: the frozen bf16 base is never modified (an in-place merge and
    unmerge at every sync would add bf16 rounding drift), and only one merged layer is
    materialised at a time."""
    import torch

    if not is_peft(model):
        yield from model.state_dict().items()
        return
    base = model.get_base_model()
    mods = dict(base.named_modules())
    with torch.no_grad():
        for k, v in base.state_dict().items():
            if "lora_" in k:
                continue
            if k.endswith(".base_layer.weight"):
                m = mods[k[: -len(".base_layer.weight")]]
                v = v + m.get_delta_weight("default").to(v.dtype)
            yield k.replace(".base_layer.", "."), v


def save(model, tok, out) -> None:
    """Save a checkpoint (merged if LoRA), ready to load with from_pretrained or vLLM."""
    base = model.get_base_model() if is_peft(model) else model
    base.config.use_cache = True
    if is_peft(model):
        sd = {k: v.detach().to("cpu", copy=True) for k, v in merged_items(model)}
        base.save_pretrained(out, state_dict=sd, safe_serialization=True)
    else:
        base.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    base.config.use_cache = False
