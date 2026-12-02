"""CPU-side comparisons for untimed P1 numerical and task checks."""

from __future__ import annotations


def compare_tensor(actual, expected, atol: float, rtol: float) -> dict:
    import torch

    a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
    if a.shape != b.shape:
        return {"passed": False, "reason": "shape mismatch"}
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    delta = a - b
    return {"passed": finite and bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
            "finite": finite, "max_abs_error": float(delta.abs().max()),
            "rmse": float(delta.square().mean().sqrt())}


def compare_execution(actual, expected, atol: float, rtol: float) -> dict:
    if not actual.layer_kv or len(actual.layer_kv) != len(expected.layer_kv):
        raise ValueError("exact validation requires per-layer KV snapshots")
    layers = [{"layer": i, "key": compare_tensor(a.key, b.key, atol, rtol),
               "value": compare_tensor(a.value, b.value, atol, rtol)}
              for i, (a, b) in enumerate(zip(actual.layer_kv, expected.layer_kv))]
    logits = compare_tensor(actual.logits, expected.logits, atol, rtol)
    greedy = int(actual.logits.argmax(-1).item()) == int(expected.logits.argmax(-1).item())
    return {"passed": logits["passed"] and greedy and all(
                v["key"]["passed"] and v["value"]["passed"] for v in layers),
            "logits": logits, "greedy_equal": greedy, "layers": layers,
            "atol": atol, "rtol": rtol}


def teacher_metrics(actual: list, expected: list) -> dict:
    import torch

    if not actual or len(actual) != len(expected):
        raise ValueError("teacher-forcing traces must have the same nonzero length")
    a = torch.cat([x.detach().float().cpu() for x in actual], dim=0)
    b = torch.cat([x.detach().float().cpu() for x in expected], dim=0)
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite or incompatible teacher-forcing logits")
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    kl = (log_b.exp() * (log_b - log_a)).sum(-1).clamp_min(0)
    return {"steps": len(actual), "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
            "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
            "max_abs_logit_error": float((a - b).abs().max()),
            "rmse": float((a - b).square().mean().sqrt()),
            "kl_direction": "KL(exact || selective) on the same teacher history"}
