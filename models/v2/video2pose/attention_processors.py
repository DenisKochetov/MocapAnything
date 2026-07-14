import torch
import torch.nn.functional as Func


# 1D rope
# copy from https://github.com/tairov/llama2.py/blob/6a102a5f71e50f868cd2d577724cefc7275b833c/model.py#L37C1-L79C50
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cos = torch.cos(freqs)  # real part
    freqs_sin = torch.sin(freqs)  # imaginary part
    return freqs_cos, freqs_sin


def apply_rotary_emb_1d_on_frame(
        x: torch.Tensor,  # [B, F, S, H, D]
        freqs_cos: torch.Tensor,  # [F, D]
        freqs_sin: torch.Tensor  # [F, D]
) -> torch.Tensor:
    """
    Apply RoPE (rotary positional encoding) along the frame dimension F.

    x: input tensor with shape [B, F, S, H, D]
    freqs_cos, freqs_sin: precomputed cosine and sine frequencies with shape [F, D]
    """
    # Check dimensions
    B, F, S, H, D = x.shape
    assert D % 2 == 0, "D must be even for complex rotary"

    # Split real and imaginary parts -> [B, F, S, H, D/2]
    x_r, x_i = x.float().reshape(B, F, S, H, D // 2, 2).unbind(-1)  # both [B, F, S, H, D/2]

    # reshape freqs for broadcasting: [1, F, 1, 1, D/2]
    freqs_cos = freqs_cos.view(1, F, 1, 1, D // 2)
    freqs_sin = freqs_sin.view(1, F, 1, 1, D // 2)

    # Apply RoPE rotation
    x_out_r = x_r * freqs_cos - x_i * freqs_sin
    x_out_i = x_r * freqs_sin + x_i * freqs_cos

    # Merge back to [B, F, S, H, D]
    x_out = torch.stack([x_out_r, x_out_i], dim=-1).flatten(-2)

    return x_out.type_as(x)  # keep original precision



class SlidingWindowAttnProcessor:
    def __init__(self, use_frame_rope=True):
        self.use_frame_rope = use_frame_rope

    def __call__(
            self,
            attn,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor = None,
            attention_mask: torch.Tensor = None,
            temb=None,
            att_frames: int = None,
            att_slidwindow: int = None,
            joint_mask=None,
    ):
        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        BF, joint_num, dim = query.shape
        heads = attn.heads
        head_dim = dim // heads
        query = query.view(BF, joint_num, heads, head_dim)
        key = key.view(BF, -1, heads, head_dim)
        value = value.view(BF, -1, heads, head_dim)

        if att_frames is not None:
            F = att_frames
            BF = query.shape[0]
            B = BF // F
            N = query.shape[1]
            query = query.view(B, F, N, heads, head_dim)
            key = key.view(B, F, -1, heads, head_dim)
            value = value.view(B, F, -1, heads, head_dim)

            if self.use_frame_rope:
                freqs_cos, freqs_sin = precompute_freqs_cis(head_dim, F)
                freqs_cos = freqs_cos.to(query.device)
                freqs_sin = freqs_sin.to(query.device)
                query = apply_rotary_emb_1d_on_frame(query, freqs_cos, freqs_sin)
                key = apply_rotary_emb_1d_on_frame(key, freqs_cos, freqs_sin)
            if att_slidwindow is not None:
                win = att_slidwindow
                pad = win // 2
                key_pad = Func.pad(key, (0, 0, 0, 0, 0, 0, pad, pad), value=0)
                value_pad = Func.pad(value, (0, 0, 0, 0, 0, 0, pad, pad), value=0)
                idx = torch.arange(F, device=key.device)
                win_idx = idx.unsqueeze(1) + torch.arange(win, device=key.device)
                key_win = key_pad[:, win_idx, :, :, :]
                value_win = value_pad[:, win_idx, :, :, :]
                key = key_win.reshape(B * F, win * key.shape[2], heads, head_dim)
                value = value_win.reshape(B * F, win * value.shape[2], heads, head_dim)
                query = query.reshape(B * F, N, heads, head_dim)
            else:
                key = key.reshape(B * F, -1, heads, head_dim)
                value = value.reshape(B * F, -1, heads, head_dim)
                query = query.reshape(B * F, N, heads, head_dim)
            BF, joint_num = B * F, N
        # else: 默认全局
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)
        sdpa_mask = None

        # === ✅ 加 joint_mask ===
        if joint_mask is not None and encoder_hidden_states is hidden_states:
            B, seq_len, J = joint_mask.shape  # [B, F, J]
            heads = attn.heads

            # === sliding window 模式 ===
            if att_slidwindow is not None:
                win = att_slidwindow
                pad = win // 2
                # === (1) pad joint_mask（保持与 key/value pad 对齐）
                joint_mask_pad = Func.pad(joint_mask, (0, 0, pad, pad), value=False)  # [B, F+2*pad, J]
                # === (2) 构造滑窗索引，与 key/value 一致
                idx = torch.arange(seq_len, device=joint_mask.device)
                win_idx = idx.unsqueeze(1) + torch.arange(win, device=joint_mask.device)  # win_idx: [F, win]
                # === (3) 提取窗口内的 joint_mask → [B, F, win, J]
                joint_mask_win = joint_mask_pad[:, win_idx, :]
                # === (4) 对窗口内 joint_mask
                sdpa_mask = joint_mask_win.reshape(B * F, 1, 1, win * J).bool()

            # === 普通（非滑窗）模式 ===
            else:
                # Broadcast the key mask over heads and query joints.
                sdpa_mask = joint_mask.reshape(B * seq_len, 1, 1, J).bool()

        # Use fused scaled dot-product attention instead of materializing the
        # full score and probability tensors. This preserves all trainable
        # parameters and attention semantics while reducing peak VRAM.
        attn_out = Func.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(BF, joint_num, heads * head_dim)
        attn_out = attn.to_out(attn_out)
        return attn_out



# processor
class SimpleAttnProcessor:
    """标准 attention（无 sliding window/RoPE），支持 joint_mask"""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 joint_mask=None, **kwargs):
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states if encoder_hidden_states is not None else hidden_states)
        value = attn.to_v(encoder_hidden_states if encoder_hidden_states is not None else hidden_states)

        B, N, D = query.shape
        heads = attn.heads
        head_dim = D // heads

        # 多头拆分:先 [B,N,heads,head_dim] 再 permute(与 lab 一致;
        # 旧写法 view(B,heads,N,head_dim) 打乱 N/heads 内存布局 → 与 lab ckpt 不匹配)
        query = query.view(B, N, heads, head_dim).permute(0, 2, 1, 3)
        key = key.view(B, -1, heads, head_dim).permute(0, 2, 1, 3)
        value = value.view(B, -1, heads, head_dim).permute(0, 2, 1, 3)

        sdpa_mask = None

        # === 加入 joint_mask（仅 self-attn,N=J）===
        if joint_mask is not None and encoder_hidden_states is None:
            sdpa_mask = joint_mask.unsqueeze(1).unsqueeze(2).bool()

        out = Func.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=False,
        )

        # query mask:无效 query 行归零(与 lab 一致)
        if joint_mask is not None and encoder_hidden_states is None:
            out = out * joint_mask.unsqueeze(1).unsqueeze(-1).to(out.dtype)
        out = out.permute(0, 2, 1, 3).reshape(B, N, D)
        return attn.to_out(out)
