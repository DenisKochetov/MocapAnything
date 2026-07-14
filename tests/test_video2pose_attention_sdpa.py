import torch

from models.v2.video2pose.attention_processors import SimpleAttnProcessor
from models.v2.video2pose.sliding_window_attention import SlidingWindowAttention
from models.v2.pose2rot.graph_attention import GraphMultiHeadAttention


def test_sliding_window_sdpa_forward_backward_is_finite():
    batch, frames, joints, dim, heads = 2, 4, 5, 32, 4
    attention = SlidingWindowAttention(dim=dim, heads=heads)
    hidden = torch.randn(batch * frames, joints, dim, requires_grad=True)
    joint_mask = torch.ones(batch, frames, joints, dtype=torch.bool)
    joint_mask[:, :, -1] = False

    output = attention(
        hidden,
        att_frames=frames,
        att_slidwindow=3,
        joint_mask=joint_mask,
    )

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


def test_sliding_window_sdpa_cross_attention_is_finite():
    batch, frames, joints, tokens, dim, heads = 2, 4, 5, 7, 32, 4
    attention = SlidingWindowAttention(
        dim=dim,
        heads=heads,
        cross_attention_dim=dim,
    )
    hidden = torch.randn(batch * frames, joints, dim, requires_grad=True)
    encoder = torch.randn(batch * frames, tokens, dim, requires_grad=True)

    output = attention(
        hidden,
        encoder_hidden_states=encoder,
        att_frames=frames,
        att_slidwindow=3,
    )

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(hidden.grad).all()
    assert torch.isfinite(encoder.grad).all()


def test_simple_sdpa_all_masked_rows_stay_finite_and_zero():
    attention = SlidingWindowAttention(
        dim=32,
        heads=4,
        processor=SimpleAttnProcessor(),
    )
    hidden = torch.randn(2, 5, 32)
    joint_mask = torch.zeros(2, 5, dtype=torch.bool)

    output = attention(hidden, joint_mask=joint_mask)

    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output) == 0


def test_graph_sdpa_forward_backward_is_finite():
    batch, joints, dim, heads = 3, 11, 32, 4
    attention = GraphMultiHeadAttention(
        d_model=dim,
        nheads=heads,
        dropout=0.0,
        use_tree_mask=True,
    )
    hidden = torch.randn(batch, joints, dim, requires_grad=True)
    distance = torch.randint(0, 6, (batch, joints, joints))
    edge = torch.randint(0, 6, (batch, joints, joints))
    mask = torch.ones(batch, joints, dtype=torch.bool)
    mask[:, -1] = False
    tree_mask = torch.ones(batch, joints, joints, dtype=torch.bool)
    tree_mask[:, -1, :] = False

    output = attention(
        hidden,
        hidden,
        hidden,
        distance,
        edge,
        mask=mask,
        tree_mask=tree_mask,
    )

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(hidden.grad).all()


def test_graph_value_embedding_fallback_is_finite():
    batch, joints, dim, heads = 2, 7, 32, 4
    attention = GraphMultiHeadAttention(
        d_model=dim,
        nheads=heads,
        dropout=0.0,
        value_emb=True,
    )
    hidden = torch.randn(batch, joints, dim, requires_grad=True)
    distance = torch.randint(0, 6, (batch, joints, joints))
    edge = torch.randint(0, 6, (batch, joints, joints))

    output = attention(hidden, hidden, hidden, distance, edge)

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert torch.isfinite(hidden.grad).all()


def test_graph_sdpa_fp16_cuda_backward_is_finite():
    if not torch.cuda.is_available():
        return

    batch, joints, dim, heads = 2, 31, 64, 8
    attention = GraphMultiHeadAttention(
        d_model=dim,
        nheads=heads,
        dropout=0.0,
        use_tree_mask=True,
    ).cuda().half()
    hidden = torch.randn(
        batch, joints, dim, device="cuda", dtype=torch.float16, requires_grad=True
    )
    distance = torch.randint(0, 6, (batch, joints, joints), device="cuda")
    edge = torch.randint(0, 6, (batch, joints, joints), device="cuda")
    mask = torch.ones(batch, joints, dtype=torch.bool, device="cuda")
    mask[:, -1] = False
    tree_mask = torch.ones(batch, joints, joints, dtype=torch.bool, device="cuda")
    tree_mask[:, -1, :] = False

    output = attention(
        hidden,
        hidden,
        hidden,
        distance,
        edge,
        mask=mask,
        tree_mask=tree_mask,
    )
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    assert torch.isfinite(hidden.grad).all()
