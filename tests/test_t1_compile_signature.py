"""Regression for native T1 Dynamo failure before any generation (from PR #10)."""
import inspect
import torch


class Base(torch.nn.Module):
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, query_start_loc=None):
        return input_ids + positions if query_start_loc is None else input_ids + positions + query_start_loc


class Cached(Base):
    def __init__(self):
        super().__init__()
        self._base_fwd_params = frozenset(inspect.signature(Base.forward).parameters)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, query_start_loc=None):
        fwd_kw = {}
        if query_start_loc is not None and "query_start_loc" in self._base_fwd_params:
            fwd_kw["query_start_loc"] = query_start_loc
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fwd_kw)


def test_cached_signature_compiles_fullgraph_and_preserves_optional_forward():
    model = Cached()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    x = torch.arange(4)
    positions = x + 3
    assert torch.equal(compiled(x, positions), Base()(x, positions))
    assert torch.equal(compiled(x, positions, query_start_loc=x), Base()(x, positions, query_start_loc=x))
