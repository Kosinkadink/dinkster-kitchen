import pytest
import torch

from dinkster_kitchen.ulysses import heads_to_seq, seq_to_heads


def test_unequal_partitions_rejected():
    inputs = [torch.empty(1, 5, 3, 8)] * 2
    with pytest.raises(ValueError, match="equal Ulysses partitions"):
        seq_to_heads(inputs)
    with pytest.raises(ValueError, match="equal sequence counts"):
        heads_to_seq(inputs, [2, 3])


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.version.cuda or torch.cuda.device_count() < 2, reason="requires two CUDA devices"
)
def test_fused_qkv_peer_scatter():
    if not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)):
        pytest.skip("requires CUDA peer access")
    devices = [1, 0]
    streams = [torch.cuda.Stream(device=i) for i in devices]
    with torch.cuda.stream(streams[0]), torch.cuda.stream(streams[1]):
        # An odd row length and head width exercise partial launch blocks.
        fused = torch.randn(2, 2, 13, 3, 6, 7, dtype=torch.bfloat16)
        shards = [fused[i].to(device) for i, device in enumerate(devices)]
        checks = []
        for component in range(3):
            inputs = [shard[:, :, component] for shard in shards]
            heads = seq_to_heads(inputs)
            restored = heads_to_seq(heads, [13, 13])
            reference = torch.cat(list(fused[:, :, :, component]), dim=1)
            for rank, device in enumerate(devices):
                assert heads[rank].get_device() == restored[rank].get_device() == device
                checks.append((heads[rank].clone(), reference.chunk(2, dim=2)[rank]))
                checks.append((restored[rank].clone(), fused[rank, :, :, component]))
            del heads, restored
        for actual, expected in checks:
            assert torch.equal(actual.cpu(), expected)
