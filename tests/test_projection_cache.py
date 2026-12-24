"""Small synthetic parity checks for projection, candidate scoring and decoding."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_evals
import bpc_eval
import diagnose
import sampling
import score_data
from sft import SFTBatches
from model import GPT, GPTConfig, KVCache


def tiny(**kwargs):
    torch.manual_seed(17)
    return GPT(GPTConfig(vocab_size=47, block_size=9, n_layer=2, n_head=2, n_embd=16,
                         dropout=0, qk_norm=True, qk_gain=1.3, softcap=2.5, **kwargs))


def test_hidden_and_suffix_bpc_match_all_logits():
    m = tiny(embed_bottleneck=8, backout=True, embed_norm=True).eval()
    ids = torch.randint(47, (23,))
    start, width = m.cfg.block_size // 2, m.cfg.block_size
    expected, count = 0.0, 0
    for i in range(0, len(ids) - width - 1, start):
        x = ids[i:i+width].unsqueeze(0)
        logits, _ = m(x, return_all_logits=True)
        suffix = logits[:, start:]
        torch.testing.assert_close(m.head(m.hidden(x)[:, start:]), suffix)
        expected += F.cross_entropy(suffix[0], ids[i+start+1:i+width+1], reduction="sum").item()
        count += width - start
    shapes = []
    m.lm_head.register_forward_pre_hook(lambda _, inputs: shapes.append(inputs[0].shape))
    nll, n = bpc_eval.score(m, ids.tolist(), "cpu", 10)
    assert n == count and nll == pytest.approx(expected, abs=1e-5)
    assert [s[1] for s in shapes] == [width - start]


@pytest.mark.parametrize("masked,chunk", [(True, 0), (False, 4), (True, 3)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal unavailable"))])
def test_loss_only_matches_all_gradients(masked, chunk, device):
    m = tiny(embed_bottleneck=8, parallel=True).to(device)
    x, y = torch.randint(47, (2, 3, 9)).to(device)
    y[0, :] = -1  # all ignored in the first two unmasked chunks
    y[1, 2::3] = -1
    _, ref = m(x, y)
    ref.backward()
    grads = {name: p.grad.clone() for name, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    sizes = []
    m.lm_head.register_forward_pre_hook(lambda _, inputs: sizes.append(inputs[0].shape[0]))
    actual = m.loss_only(x, y, masked_head=masked, head_chunk_size=chunk)
    assert sum(sizes) == ((y != -1).sum().item() if masked else y.numel())
    if chunk:
        assert max(sizes) <= chunk
    actual.backward()
    torch.testing.assert_close(actual, ref)
    for name, p in m.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], atol=1e-5, rtol=2e-4)
    with torch.no_grad():
        torch.testing.assert_close(m.loss_only(x, y, masked_head=masked, head_chunk_size=chunk), ref)


@pytest.mark.parametrize("aux", [dict(z_loss=.1), dict(mtp=2)])
def test_loss_only_preserves_auxiliary_losses(aux):
    m = tiny(**aux)
    x, y = torch.randint(47, (2, 2, 9))
    y[0, :4] = -1
    _, ref = m(x, y)
    actual = m.loss_only(x, y, masked_head=True, head_chunk_size=3)
    torch.testing.assert_close(ref, actual)
    actual.backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("prompt_length", [3, 9, 15])
@torch.no_grad()
def test_cache_matches_full_logits_across_window_shifts(prompt_length):
    m = tiny(recur="0-1x2", parallel=True, backout=True, embed_bottleneck=8).eval()
    original = set(m.state_dict())
    cache = KVCache(m.cfg.block_size)
    tokens = torch.randint(47, (2, prompt_length + 12))
    for i in range(prompt_length, tokens.size(1)):
        expected = m(tokens[:, max(0, i - m.cfg.block_size):i])[0]
        pos = max(0, i - cache.input_length)
        logits = m.decode_logits(tokens[:, pos:i], cache)
        torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
        assert torch.equal(logits.argmax(-1), expected.argmax(-1))
        if i < m.cfg.block_size:
            assert cache.input_length == 1 and len(cache.layers) == len(m.order)
    assert cache.input_length == m.cfg.block_size
    assert set(m.state_dict()) == original


def test_cached_generators_preserve_sampling_and_stop():
    m = tiny().eval()
    ids = [4, 7, 8]
    cfg = sampling.SamplerConfig.preset("dry")
    for generator in (
        lambda cache: m.generate(torch.tensor([ids]), 14, use_cache=cache),
        lambda cache: sampling.generate(m, ids, 14, cfg, use_cache=cache),
    ):
        torch.manual_seed(11)
        expected = list(generator(False))
        torch.manual_seed(11)
        assert list(generator(True)) == expected
    torch.manual_seed(11)
    assert list(sampling.generate(m, ids, 14, cfg, {expected[0]}, use_cache=True)) == [expected[0]]
    with pytest.raises(ValueError, match="eval"):
        list(m.train().generate(torch.tensor([ids]), 1, use_cache=True))


def test_grouped_attention_matches_repeated_dense_weights_and_compacts_cache():
    kwargs = dict(n_head=6, n_embd=24, block_size=12, vocab_size=47, n_layer=2, dropout=0,
                  qk_norm=True, qk_gain=1.4, recur="0-1x2", backout=True)
    m = GPT(GPTConfig(**kwargs, n_kv_head=2)).eval()
    ref = GPT(GPTConfig(**kwargs)).eval()
    state = m.state_dict()
    for name, weight in state.items():
        if name.endswith("qkv.weight"):
            q, k, v = weight.split((24, 8, 8))
            expanded = [t.view(2, 4, 24).repeat_interleave(3, 0).reshape(24, 24) for t in (k, v)]
            state[name] = torch.cat([q, *expanded])
    ref.load_state_dict(state)
    x, y = torch.randint(47, (2, 2, 9))
    logits, loss = m(x, y)
    dense_logits, dense_loss = ref(x, y)
    torch.testing.assert_close(logits, dense_logits)
    torch.testing.assert_close(diagnose.trace(m, x)[0], dense_logits)
    loss.backward()
    dense_loss.backward()
    for a, b in zip(m.blocks, ref.blocks):
        q, k, v = b.attn.qkv.weight.grad.chunk(3)
        grouped = [t.view(2, 3, 4, 24).sum(1).reshape(8, 24) for t in (k, v)]
        torch.testing.assert_close(a.attn.qkv.weight.grad, torch.cat([q, *grouped]), atol=1e-6, rtol=1e-5)
    compact, dense = KVCache(12), KVCache(12)
    for i in range(5, 10):
        got = m.decode_logits(x[:, :i], compact)
        torch.testing.assert_close(got, ref.decode_logits(x[:, :i], dense))
        torch.testing.assert_close(got, logits[:, i - 1:i])

    def storage(cache):
        return sum(t.numel() * t.element_size() for layer in cache.layers for t in layer)

    assert 0 < storage(compact) * 3 == storage(dense)
    with pytest.raises(ValueError, match="divisor"):
        GPT(GPTConfig(**kwargs, n_kv_head=4))


def test_sft_replays_validation_without_consuming_training_rng():
    ids = np.arange(64, dtype=np.uint16)
    mask = np.zeros(64, dtype=np.uint8)
    mask[9:14] = mask[21:50] = 1
    s = SFTBatches(ids, mask, np.asarray([[9, 13], [21, 49]]), 12, 16, "cpu")
    train, reference = np.random.RandomState(8), np.random.RandomState(8)
    s.get(np.random.RandomState(39))
    x, y = s.get(train)
    torch.testing.assert_close((x, y), s.get(reference))
    targets = x + 1
    targets[torch.from_numpy(mask)[targets] == 0] = -1
    torch.testing.assert_close(y, targets)


@pytest.mark.parametrize("prompt", [[2, 5], list(range(1, 12))])
@torch.no_grad()
def test_candidate_batch_keeps_per_choice_truncation(prompt):
    m = tiny().eval()
    choices = [[3], [7, 2, 4, 8, 1, 3], [9, 5], [3, 9, 4]]
    expected = []
    for c in choices:
        c = c[:m.cfg.block_size // 2]
        prefix = prompt[-(m.cfg.block_size - len(c)):]
        logits, _ = m(torch.tensor([prefix + c[:-1]]), return_all_logits=True)
        nll = F.cross_entropy(logits[0, -len(c):], torch.tensor(c), reduction="sum")
        expected.append((-nll.item(), len(c)))
    sizes = []
    m.lm_head.register_forward_pre_hook(lambda _, inputs: sizes.append(inputs[0].size(0)))
    got = agent_evals.candidate_logprobs(m, prompt, choices, "cpu")
    assert sizes == [sum(n for _, n in expected)]
    np.testing.assert_allclose(got, expected, rtol=1e-5)
    win = int(np.argmax([s/n for s, n in expected])) == 0
    assert agent_evals.choose(m, prompt, choices[0], choices[1:], "cpu") == win


@torch.no_grad()
def test_document_scoring_skips_padding_and_bounds_logits():
    m = tiny().eval()
    docs = [[3, 2, 0], [4, 0], [0], list(range(1, 23)) + [0]]
    ids = np.asarray(sum(docs, []), dtype=np.uint16)
    expected = []
    for doc in docs:
        nll = []
        for pos in range(0, len(doc) - 1, m.cfg.block_size):
            tokens = torch.tensor(doc[pos:pos + m.cfg.block_size + 1])
            logits, _ = m(tokens[:-1][None], return_all_logits=True)
            nll.extend(F.cross_entropy(logits[0], tokens[1:], reduction="none").tolist())
        expected.append(np.mean(nll) if nll else 0)
    sizes = []
    m.lm_head.register_forward_pre_hook(lambda _, inputs: sizes.append(inputs[0].size(0)))
    _, _, loss, _, counts = score_data.score_docs(m, ids, 0, 100, "cpu", batch=3, head_chunk_size=4)
    np.testing.assert_allclose(loss, expected, rtol=1e-5)
    assert counts.tolist() == [len(d) - 1 for d in docs]
    assert max(sizes) <= 4 and sum(sizes) == sum(counts)
