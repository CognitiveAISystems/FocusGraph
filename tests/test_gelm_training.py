"""Small GeLM objective and projector checkpoint regression checks."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from focusgraph.selector.train_focusgraph_gelm import (
    FocusGraphGelmForTraining, GraphInputModule, contrastive_loss,
)


class FakeText(torch.nn.Module):
    def forward(self, inputs_embeds, **_):
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class FakeLanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4096))
        self.embeddings = torch.nn.Embedding(64, 4096)
        self.model = torch.nn.Module()
        self.model.language_model = FakeText()
        self.lm_head = torch.nn.Linear(4096, 64, bias=False)

    def get_input_embeddings(self):
        return self.embeddings

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, every_n_layers=1):
        self.checkpointing = (gradient_checkpointing_kwargs, every_n_layers)


def test_trainer_checkpointing_arguments_are_forwarded():
    model = FocusGraphGelmForTraining(
        FakeLanguageModel(), GraphInputModule(), list(range(10, 20)),
        d_gnd=32, d_proj=32, gnd_enc_layers=1)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}, every_n_layers=2)
    assert model.language_model.checkpointing == ({"use_reentrant": False}, 2)

def test_composite_forward_backward_and_loss_weighting():
    model = FocusGraphGelmForTraining(
        FakeLanguageModel(), GraphInputModule(), list(range(10, 20)),
        d_gnd=32, d_proj=32, gnd_enc_layers=1)
    counts = torch.zeros((1, 90), dtype=torch.long)
    counts[0, 0] = 1
    saliency = torch.zeros((1, 90)); saliency[0, 0] = 1
    evidence = torch.zeros((1, 5, 90)); evidence[0, 0, 0] = 1
    query_mask = torch.zeros((1, 5), dtype=torch.bool); query_mask[0, 0] = True
    result = model(
        prefix_ids=torch.tensor([[1, 2]]), prefix_lengths=torch.tensor([2]),
        suffix_ids=torch.tensor([[3]]), suffix_lengths=torch.tensor([1]),
        answer_ids=torch.tensor([[10, 4, 11, 2]]), answer_lengths=torch.tensor([4]),
        graph_features=torch.randn(1, 1, 1024, dtype=torch.float16),
        graph_lengths=torch.tensor([1]), window_triplet_counts=counts,
        saliency=saliency, evidence=evidence, query_mask=query_mask,
        sample_ids=["tiny"])
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert model.graph_input.adapter[0].weight.grad is not None
    assert all(np.isfinite(value) for value in model.last_losses.values())


def test_padded_query_has_zero_contrastive_contribution():
    image = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    query = torch.tensor([[[1.0, 0.0], [100.0, 100.0]]])
    evidence = torch.tensor([[[True, False], [False, False]]])
    padding = torch.tensor([[False, True]])
    loss = contrastive_loss(image, query, padding, evidence)
    logits = torch.tensor([1.0, 0.0]) / 0.07
    expected = (-logits[0] + torch.logsumexp(logits, dim=0)) / 2
    assert torch.allclose(loss, expected, atol=1e-5)
