# -*- coding: utf-8 -*-

import pytest
import torch
from supar.modules.lstm import VariationalLSTM
from torch.nn.utils.rnn import pack_padded_sequence


@pytest.mark.parametrize('num_layers', [1, 2])
def test_native_inference_lstm(num_layers):
    source = VariationalLSTM(3, 5, num_layers, bidirectional=True, dropout=.2).double()
    with pytest.raises(RuntimeError):
        source.to_inference_lstm()
    source.eval()
    native = source.to_inference_lstm()
    assert not native.training
    assert set(native.parameters()) == set(source.parameters())
    packed = pack_padded_sequence(torch.randn(4, 3, 3, dtype=torch.double), [2, 4, 2], enforce_sorted=False)
    shape = (2 * num_layers, 3, 5)
    state = tuple(torch.randn(shape, dtype=torch.double) for _ in range(2))
    with torch.no_grad():
        expected, expected_state = source(packed, state)
        actual, actual_state = native(packed, state)
    torch.testing.assert_close(actual.data, expected.data)
    for key in ('batch_sizes', 'sorted_indices', 'unsorted_indices'):
        assert torch.equal(getattr(actual, key), getattr(expected, key))
    for a, b in zip(actual_state, expected_state):
        torch.testing.assert_close(a, b)
