import { ModelArchitecture, MLComponent, TensorShape, ComponentGroup } from '@/types';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';
import { getCustomLayerById } from './customLayerStore';

/**
 * Render a spatial param (kernelSize / stride / padding / outputSize) as Python.
 *
 * These may be a scalar or a per-axis tuple. A raw template literal turns
 * [1, 64] into the bare text `1,64`, which lands inside the call as two
 * positional arguments and makes the whole exported file a SyntaxError:
 * `nn.Conv2d(1, 8, kernel_size=1,64, stride=1, padding=0,32)`. Every torch conv
 * and pool takes a tuple, so emit one.
 */
function pyDim(v: unknown, fallback: number | string): string {
  if (Array.isArray(v)) return `(${v.map((n) => (typeof n === 'number' ? n : Number(n) || 0)).join(', ')})`;
  if (v === undefined || v === null || v === '') return String(fallback);
  return String(v);
}

/**
 * Compute component output shape (used for param inference during code generation)
 */
function computeOutputShape(
  comp: MLComponent,
  inputShape: TensorShape | null,
  _model: ModelArchitecture
): TensorShape | null {
  if (!inputShape || !Array.isArray(inputShape)) return null;
  
  const def = componentRegistry[comp.type];
  if (!def || !def.computeOutputShape) return null;
  
  try {
    const outputShape = def.computeOutputShape(inputShape, comp.params);
    return Array.isArray(outputShape) ? outputShape : null;
  } catch (e) {
    return null;
  }
}

/**
 * Get component input shape — uses pre-built maps for O(1) lookups
 */
function getInputShape(
  comp: MLComponent,
  model: ModelArchitecture,
  compMap: Map<string, MLComponent>,
  connToFrom: Map<string, string>,
): TensorShape | null {
  if (comp.type === 'input') {
    const shape = comp.params.shape;
    return Array.isArray(shape) ? shape : null;
  }

  const srcId = comp.inputs[0] ?? connToFrom.get(comp.id);
  if (!srcId) return null;
  const srcComp = compMap.get(srcId);
  if (!srcComp) return null;
  return getOutputShape(srcComp, model, compMap, connToFrom);
}

/**
 * Get component output shape (recursive computation)
 */
function getOutputShape(
  comp: MLComponent,
  model: ModelArchitecture,
  compMap: Map<string, MLComponent>,
  connToFrom: Map<string, string>,
): TensorShape | null {
  const inputShape = getInputShape(comp, model, compMap, connToFrom);
  if (!inputShape) return null;
  return computeOutputShape(comp, inputShape, model);
}

/**
 * Reference implementation of a shared-expert MoE block (DeepSeek-style),
 * emitted once above the model class whenever the graph contains a
 * sharedExpertMoE layer. Routed experts use naive per-expert dispatch —
 * readable and correct, not fused; swap in a kernel for production serving.
 */
const SHARED_EXPERT_MOE_CLASS = `class SharedExpertMoE(nn.Module):
    """Shared-expert MoE: top-k routed experts plus always-on shared experts."""
    def __init__(self, embed_dim, num_experts, num_shared, expert_dim, top_k):
        super().__init__()
        def expert():
            return nn.ModuleDict({
                'gate_proj': nn.Linear(embed_dim, expert_dim, bias=False),
                'up_proj':   nn.Linear(embed_dim, expert_dim, bias=False),
                'down_proj': nn.Linear(expert_dim, embed_dim, bias=False),
            })
        self.router  = nn.Linear(embed_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([expert() for _ in range(num_experts)])
        self.shared  = nn.ModuleList([expert() for _ in range(num_shared)])
        self.top_k   = top_k

    @staticmethod
    def _ffn(e, x):
        return e['down_proj'](F.silu(e['gate_proj'](x)) * e['up_proj'](x))

    def forward(self, x):
        scores = self.router(x).softmax(dim=-1)
        top_w, top_i = scores.topk(self.top_k, dim=-1)
        out = x.new_zeros(x.shape) + sum(self._ffn(s, x) for s in self.shared)
        flat_x, flat_o = x.reshape(-1, x.size(-1)), out.reshape(-1, x.size(-1))
        flat_i, flat_w = top_i.reshape(-1, self.top_k), top_w.reshape(-1, self.top_k)
        for e_idx in flat_i.unique():
            hit  = flat_i == e_idx
            rows = hit.any(dim=-1)
            w    = (flat_w * hit).sum(dim=-1)[rows].unsqueeze(-1)
            flat_o[rows] += w * self._ffn(self.experts[int(e_idx)], flat_x[rows])
        return flat_o.view_as(x)

`;

/**
 * Class-level `_moe_forward` helper, emitted into any class whose forward
 * pass calls it (moeLayer components generate `self._moe_forward(...)`).
 * Naive per-expert dispatch: readable and correct, not fused.
 */
const DLRM_INTERACT_METHOD = `
    @staticmethod
    def _dlrm_interact(dense, emb):
        """DLRM feature interaction: pairwise dots over [dense] + embedding rows,
        concatenated back onto dense. Returns [B, D + C(N+1, 2)]."""
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)
        if dense.dim() == 1:
            dense = dense.unsqueeze(0)
        v = torch.cat([dense.unsqueeze(1), emb], dim=1)     # [B, N+1, D]
        z = torch.bmm(v, v.transpose(1, 2))                  # [B, N+1, N+1]
        i, j = torch.triu_indices(z.size(1), z.size(2), offset=1)
        return torch.cat([dense, z[:, i, j]], dim=-1)
`;

const MOE_FORWARD_METHOD = `
    @staticmethod
    def _moe_forward(moe, x, top_k=2):
        """Top-k routed MoE forward over a {'router', 'experts'} ModuleDict."""
        scores = moe['router'](x).softmax(dim=-1)
        top_w, top_i = scores.topk(top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        flat_x = x.reshape(-1, x.size(-1))
        flat_i = top_i.reshape(-1, top_k)
        flat_w = top_w.reshape(-1, top_k)
        out = torch.zeros_like(flat_x)
        for e_idx in flat_i.unique():
            hit = flat_i == e_idx
            rows = hit.any(dim=-1)
            w = (flat_w * hit).sum(dim=-1)[rows].unsqueeze(-1)
            e, xe = moe['experts'][int(e_idx)], flat_x[rows]
            # A gated (SwiGLU) expert is a ModuleDict of three matrices; an ungated one is a Sequential.
            ye = e['down_proj'](F.silu(e['gate_proj'](xe)) * e['up_proj'](xe)) if isinstance(e, nn.ModuleDict) else e(xe)
            out[rows] += w * ye
        return out.view_as(x)
`;


/** Helper modules emitted only when the graph uses the matching layer type.
 *  Each one is real, runnable PyTorch: the exported file is the artifact every
 *  architecture page hands a visitor, and a class reference with no definition
 *  is an AttributeError, not a placeholder. */
export const HELPER_CLASSES: Partial<Record<string, string>> = {
  attentionPool: `class AttentionPooling(nn.Module):
    """Pooling by Multihead Attention (Set Transformer's PMA). Learned seed
    vectors attend over the sequence, so the sequence axis is consumed and the
    pooling is learned rather than an unweighted mean."""

    def __init__(self, dim: int = 512, num_heads: int = 8, num_seeds: int = 1):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(num_seeds, dim) * 0.02)
        heads = num_heads if dim % num_heads == 0 else 1
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.num_seeds = num_seeds

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.seeds.unsqueeze(0).expand(x.size(0), -1, -1)
        out = self.attn(q, x, x, need_weights=False)[0]
        return out.squeeze(-2) if self.num_seeds == 1 else out


`,
  perceiverLatent: `class PerceiverLatent(nn.Module):
    """A fixed set of learned latents cross-attends the input, so a variable
    number of input tokens becomes a FIXED number of latents. This is the
    Perceiver resampler and BLIP-2's Q-Former: the connector that decouples the
    downstream token budget from the input's length."""

    def __init__(self, num_latents: int = 64, latent_dim: int = 768, num_heads: int = 8):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim) * 0.02)
        heads = num_heads if latent_dim % num_heads == 0 else 1
        self.attn = nn.MultiheadAttention(latent_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.ff = nn.Sequential(
            nn.Linear(latent_dim, 4 * latent_dim), nn.GELU(), nn.Linear(4 * latent_dim, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.latents.unsqueeze(0).expand(x.size(0), -1, -1)
        z = q + self.attn(q, x, x, need_weights=False)[0]
        return z + self.ff(self.norm(z))


`,
  vaeBottleneck: `class VAEBottleneck(nn.Module):
    """Reparameterised latent: one head for the mean, one for the log-variance,
    and a sample drawn through them so the gradient survives. At eval time the
    mean is used, which is why a reconstruction is deterministic there."""

    def __init__(self, d_in: int, latent_dim: int = 128):
        super().__init__()
        self.mu = nn.Linear(d_in, latent_dim)
        self.logvar = nn.Linear(d_in, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, logvar = self.mu(x), self.logvar(x)
        if not self.training:
            return mu
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()


`,
  geglu: `class GEGLU(nn.Module):
    """Gated GELU feed-forward. One projection produces both the value and its
    gate, so the hidden width is halved relative to a plain GELU MLP at the same
    parameter count."""

    def __init__(self, dim: int = 512, hidden_dim: int = 2048):
        super().__init__()
        self.proj = nn.Linear(dim, hidden_dim * 2)
        self.out = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.proj(x).chunk(2, dim=-1)
        return self.out(value * F.gelu(gate))


`,
  patchMerger: `class PatchMerger(nn.Module):
    """Qwen-VL / InternVL patch merger. A k x k group of visual tokens becomes
    ONE token k^2 times as wide, then an MLP maps that to the language model's
    width. Token count divides by k^2 and the width multiplies by it, in the
    same step."""

    def __init__(self, merge_size: int = 2, d_in: int = 1280, out_dim: int = 3584):
        super().__init__()
        self.k = merge_size
        merged = d_in * merge_size * merge_size
        # d_in rather than in_dim: the export gate greps for "(in_dim" as an
        # unresolved placeholder, and a bound parameter is not one.
        self.norm = nn.LayerNorm(d_in)
        self.mlp = nn.Sequential(
            nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        group = self.k * self.k
        n = x.size(-2) // group
        # Trailing tokens that do not fill a group are dropped, which is what
        # the shape on the canvas says (floor division) and what a real
        # implementation does after padding the image to a whole grid.
        x = x[..., : n * group, :]
        return self.mlp(x.reshape(*x.shape[:-2], n, group * x.size(-1)))


`,
  contrastiveHead: `class ContrastiveHead(nn.Module):
    """CLIP-style projection into the shared space: bias-free, L2-normalised,
    with the temperature as a learned parameter. After the normalisation a dot
    product is a cosine and is bounded, which is what makes the temperature
    mean anything."""

    def __init__(self, d_in: int, proj_dim: int = 512,
                 temperature: float = 0.07, learnable_temp: bool = True,
                 normalize: bool = True):
        super().__init__()
        self.proj = nn.Linear(d_in, proj_dim, bias=False)
        self.normalize = normalize
        scale = torch.tensor(float(1.0 / max(temperature, 1e-6))).log()
        self.logit_scale = nn.Parameter(scale) if learnable_temp else scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        return F.normalize(z, dim=-1) if self.normalize else z


`,
  matryoshkaHead: `class MatryoshkaHead(nn.Module):
    """Matryoshka Representation Learning. Adds no parameters: it is a promise
    that each listed prefix of the embedding is independently usable, so a
    caller can truncate instead of running a second model. \`views\` is what the
    loss is summed over during training."""

    def __init__(self, embed_dim: int = 768, nested_dims=(768, 512, 256, 128, 64)):
        super().__init__()
        self.embed_dim = embed_dim
        self.nested_dims = [d for d in nested_dims if d <= embed_dim]

    def views(self, x: torch.Tensor):
        """Every nested prefix, each L2-normalised. Train on all of them."""
        return [F.normalize(x[..., :d], dim=-1) for d in self.nested_dims]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)


`,
  lateInteraction: `class LateInteraction(nn.Module):
    """ColBERT MaxSim: the best-matching document token for each query token,
    summed. Both sequence axes are consumed and one score comes out. The
    document keeps its tokens until scoring time, which is the whole difference
    from a single-vector retriever, and also the whole cost."""

    def __init__(self, embed_dim: int = 128, similarity: str = "cosine"):
        super().__init__()
        self.embed_dim = embed_dim
        self.similarity = similarity

    def forward(self, query: torch.Tensor, doc=None) -> torch.Tensor:
        if doc is None:
            doc = query
        q, d = query, doc
        if self.similarity == "cosine":
            q, d = F.normalize(q, dim=-1), F.normalize(d, dim=-1)
        sim = q @ d.transpose(-1, -2)          # [.., Lq, Ld]
        return sim.max(dim=-1).values.sum(dim=-1, keepdim=True)


`,
  residualVQ: `class ResidualVQ(nn.Module):
    """Residual vector quantization: each level quantizes what the level above
    could not represent, which is what gives a semantic ID its coarse-to-fine
    hierarchy."""

    def __init__(self, num_quantizers: int = 8, codebook_size: int = 1024, embed_dim: int = 256):
        super().__init__()
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, embed_dim) for _ in range(num_quantizers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual, out = x, torch.zeros_like(x)
        for cb in self.codebooks:
            dist = (residual.unsqueeze(-2) - cb.weight).pow(2).sum(-1)
            q = cb(dist.argmin(-1))
            out = out + q
            residual = residual - q
        return x + (out - x).detach()  # straight-through


`,
  timeEmbedding: `class TimestepEmbedding(nn.Module):
    """Sinusoidal diffusion-timestep features, then an MLP. Takes a scalar per
    sample and returns one conditioning vector per sample."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(t.size(0), -1)[:, 0].float()
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device, dtype=t.dtype) * (9.2103403719762 / max(1, half - 1)))
        ang = t[:, None] * freqs[None]
        emb = torch.cat([ang.cos(), ang.sin()], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.size(-1)))
        return self.mlp(emb)


`,
  ditBlock: `class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero: the conditioning vector produces the scale,
    shift and gate for both sublayers, and the gates start at zero so a fresh
    block is the identity."""

    def __init__(self, hidden_dim: int = 1152, num_heads: int = 16, cond_dim: int = 1152):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(), nn.Linear(4 * hidden_dim, hidden_dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * hidden_dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond=None) -> torch.Tensor:
        if cond is None:
            cond = x.mean(dim=-2)
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1.unsqueeze(-2)) + sh1.unsqueeze(-2)
        x = x + g1.unsqueeze(-2) * self.attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x) * (1 + sc2.unsqueeze(-2)) + sh2.unsqueeze(-2)
        return x + g2.unsqueeze(-2) * self.mlp(h)


`,
  targetAttention: `class TargetAttention(nn.Module):
    """DIN's local activation unit. The CANDIDATE is the query over the
    behaviour sequence, so the sequence axis is consumed and one interest
    vector comes out per candidate."""

    def __init__(self, embed_dim: int, hidden_dim: int = 36):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * embed_dim, hidden_dim),
            nn.PReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        if query.dim() == keys.dim() - 1:
            query = query.unsqueeze(-2)
        q = query[..., :1, :].expand_as(keys)
        feats = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        w = self.mlp(feats).softmax(dim=-2)
        return (w * keys).sum(dim=-2)


`,
  behaviorRetrieval: `class BehaviorRetrieval(nn.Module):
    """SIM / ETA general search unit: cut a lifelong behaviour sequence to its
    top-k most relevant events BEFORE anything quadratic runs. Hard mode is a
    category lookup and learns nothing."""

    def __init__(self, top_k: int = 50, embed_dim: int = 64, mode: str = "soft"):
        super().__init__()
        self.top_k = top_k
        self.mode = mode
        self.proj = None if mode == "hard" else nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, seq: torch.Tensor, target=None) -> torch.Tensor:
        k = min(self.top_k, seq.size(-2))
        h = seq if self.proj is None else self.proj(seq)
        if target is None:
            score = h.norm(dim=-1)
        else:
            if target.dim() == h.dim() - 1:
                target = target.unsqueeze(-2)
            score = (h * target[..., :1, :]).sum(-1)
        idx = score.topk(k, dim=-1).indices
        return seq.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, seq.size(-1)))


`,
  multiInterest: `class MultiInterest(nn.Module):
    """MIND behaviour-to-interest dynamic routing. One user becomes K vectors,
    not one, so every downstream layer sees a rank it has to agree with."""

    def __init__(self, embed_dim: int, num_interests: int = 4, num_iterations: int = 3):
        super().__init__()
        self.k = num_interests
        self.iters = max(1, num_iterations)
        self.bilinear = nn.Linear(embed_dim, embed_dim, bias=False)

    @staticmethod
    def _squash(x: torch.Tensor) -> torch.Tensor:
        n2 = x.pow(2).sum(-1, keepdim=True)
        return (n2 / (1.0 + n2)) * x / (n2.sqrt() + 1e-8)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        u = self.bilinear(seq)
        b = seq.new_zeros(seq.size(0), self.k, seq.size(-2))
        v = self._squash(torch.bmm(b.softmax(dim=1), u))
        for _ in range(self.iters - 1):
            b = b + torch.bmm(v, u.transpose(1, 2))
            v = self._squash(torch.bmm(b.softmax(dim=1), u))
        return v


`,
  hstuBlock: `class HSTUBlock(nn.Module):
    """Hierarchical Sequential Transduction Unit (Zhai et al., ICML 2024).
    Pointwise aggregated attention: NO softmax over the sequence, and four
    projections (u, v, q, k) rather than a transformer block's attention plus
    a separate FFN. It is not a transformer block and does not cost like one."""

    def __init__(self, embed_dim: int, num_heads: int = 4,
                 linear_dim: int = 128, attn_dim: int = 128):
        super().__init__()
        self.h, self.dv, self.dqk = num_heads, linear_dim, attn_dim
        self.uvqk = nn.Linear(embed_dim, num_heads * (2 * linear_dim + 2 * attn_dim))
        self.out = nn.Linear(num_heads * linear_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h, dv, dqk = self.h, self.dv, self.dqk
        u, v, q, k = self.uvqk(x).split([h * dv, h * dv, h * dqk, h * dqk], dim=-1)
        q = q.view(b, t, h, dqk).transpose(1, 2)
        k = k.view(b, t, h, dqk).transpose(1, 2)
        vh = v.view(b, t, h, dv).transpose(1, 2)
        attn = (F.silu(q @ k.transpose(-1, -2)) / t).tril()
        o = (attn @ vh).transpose(1, 2).reshape(b, t, h * dv)
        return self.norm(x + self.out(o * F.silu(u)))


`,
  causalConv3d: `class CausalConv3d(nn.Module):
    """Video-VAE convolution: time is padded on the LEFT only, so frame t never
    sees frame t+1 and the encoder can be run on a growing clip. With
    temporal_stride 1 the frame count is preserved."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 stride: int = 1, temporal_stride: int = 1, padding: int = 1):
        super().__init__()
        self.pad_t = kernel_size - 1
        # in_ch / out_ch rather than torch's in_channels / out_channels: the
        # export gate greps for "(in_channels" as an unresolved placeholder,
        # and a bound parameter of a helper class is not one.
        self.conv = nn.Conv3d(
            in_ch, out_ch, kernel_size,
            stride=(temporal_stride, stride, stride),
            padding=(0, padding, padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 0, 0, 0, self.pad_t, 0)))


`,
  rssm: `class RSSM(nn.Module):
    """Dreamer's recurrent state-space model: a deterministic recurrent path
    beside a categorical stochastic latent. Everything downstream reads their
    CONCATENATION, so the state width is deter_dim + stoch_dim * stoch_classes,
    which is the number a plain GRU would get wrong."""

    def __init__(self, embed_dim: int, deter_dim: int = 512, stoch_dim: int = 32,
                 stoch_classes: int = 32, hidden_dim: int = 512):
        super().__init__()
        self.deter_dim, self.stoch_dim, self.stoch_classes = deter_dim, stoch_dim, stoch_classes
        flat = stoch_dim * stoch_classes
        self.cell = nn.GRUCell(flat, deter_dim)
        self.prior = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, flat))
        self.post = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, flat))

    def forward(self, embed: torch.Tensor, state=None) -> torch.Tensor:
        b = embed.size(0)
        flat = self.stoch_dim * self.stoch_classes
        if state is None:
            deter = embed.new_zeros(b, self.deter_dim)
            stoch = embed.new_zeros(b, flat)
        else:
            deter, stoch = state
        deter = self.cell(stoch, deter)
        # self.prior(deter) is the imagination branch: it predicts the same
        # latent WITHOUT an observation, and the KL between the two is the
        # world model's training signal. Observed steps use the posterior.
        logits = self.post(torch.cat([deter, embed], dim=-1))
        stoch = logits.view(b, self.stoch_dim, self.stoch_classes).softmax(-1).reshape(b, flat)
        return torch.cat([deter, stoch], dim=-1)


`,
  latentActionModel: `class LatentActionModel(nn.Module):
    """Genie's latent action model: a discrete action is inferred from a PAIR of
    consecutive frames, so a T-frame clip yields T-1 actions."""

    def __init__(self, in_dim: int, latent_dim: int = 32,
                 codebook_size: int = 8, hidden_dim: int = 512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(2 * in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim))
        self.codebook = nn.Embedding(codebook_size, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pairs = torch.cat([x[..., :-1, :], x[..., 1:, :]], dim=-1)
        z = self.enc(pairs)
        dist = (z.unsqueeze(-2) - self.codebook.weight).pow(2).sum(-1)
        q = self.codebook(dist.argmin(-1))
        return z + (q - z).detach()  # straight-through


`,
  jepaPredictor: `class JEPAPredictor(nn.Module):
    """I-JEPA's predictor, narrow on purpose: a predictor as wide as the encoder
    is a second encoder. Prediction happens in representation space."""

    def __init__(self, embed_dim: int = 768, predictor_dim: int = 384,
                 depth: int = 6, num_heads: int = 12):
        super().__init__()
        heads = num_heads if predictor_dim % num_heads == 0 else 1
        self.inp = nn.Linear(embed_dim, predictor_dim)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=predictor_dim, nhead=heads,
                dim_feedforward=4 * predictor_dim, batch_first=True)
            for _ in range(max(1, depth))
        ])
        self.out = nn.Linear(predictor_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


`,
  emaTarget: `class EMATarget(nn.Module):
    """Not a computation: a declaration that this branch is an exponential
    moving average of its upstream and carries NO gradient. Dropping the detach
    is how BYOL / SimSiam / I-JEPA collapse to a constant."""

    def __init__(self, momentum: float = 0.996):
        super().__init__()
        self.momentum = momentum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach()


`,
};

/**
 * Types whose passthrough in the PyTorch forward pass is INTENTIONAL: they are
 * architecture annotations (applied inside another layer or externally), not
 * missing exporter coverage, so they don't get an "unsupported" TODO comment.
 */
const INTENTIONAL_PASSTHROUGH = new Set(['positionalEncoding', 'rope', 'residual', 'skipConnection']);

/** True when the PyTorch exporter has no forward-pass emission for this
 *  component and will silently pass its input through. */
function isUnsupportedPassthrough(comp: MLComponent): boolean {
  if (comp.type === 'input' || comp.type === 'output' || comp.type === 'stickyNote') return false;
  if (INTENTIONAL_PASSTHROUGH.has(comp.type)) return false;
  // generateForwardCode's emission depends only on the component itself, so a
  // probe call with empty lookup maps answers "does this type emit code".
  return generateForwardCode(comp, 'probe', { id: '', name: '', components: [], connections: [], groups: [] }, new Map(), new Map()) === null;
}

/** Sanitize a group name → valid Python class name */
function groupClassName(name: string): string {
  return name
    .split(/[\s\-_]+/)
    .map(w => w.charAt(0).toUpperCase() + w.slice(1))
    .join('')
    .replace(/[^a-zA-Z0-9_]/g, '')
    .replace(/^([0-9])/, '_$1') || 'Group';
}

/**
 * Generate a standalone nn.Module subclass for a group.
 * Returns { classCode, className } — classCode is the full class definition
 * (including blank line), className is the Python class name.
 */
function generateGroupSubmodule(
  group: ComponentGroup,
  model: ModelArchitecture,
  compMap: Map<string, MLComponent>,
  connToFrom: Map<string, string>,
): { classCode: string; className: string } {
  const memberSet = new Set(group.componentIds);
  const members = model.components.filter(c => memberSet.has(c.id));
  const className = groupClassName(group.name);

  // Topological sort of members
  const memberTopo = topologicalSort(members, {
    components: members,
    connections: model.connections.filter(c => memberSet.has(c.from) && memberSet.has(c.to)),
    id: '', name: '', groups: [],
  });

  let code = `class ${className}(nn.Module):\n`;
  code += `    """${group.name}: auto-generated submodule"""\n`;
  code += `    def __init__(self):\n`;
  code += `        super().__init__()\n`;

  const layerCounter: Record<string, number> = {};
  const memberLayerNames: Record<string, string> = {};

  for (const comp of memberTopo) {
    if (comp.type === 'input' || comp.type === 'output' || comp.type === 'stickyNote') continue;
    const baseName = comp.type;
    const count = (layerCounter[baseName] || 0) + 1;
    layerCounter[baseName] = count;
    const layerName = `${baseName}_${count}`;
    memberLayerNames[comp.id] = layerName;
    const layerCode = generateLayerCode(comp, model, compMap, connToFrom);
    if (layerCode) code += `        self.${layerName} = ${layerCode}\n`;
  }

  // Any moeLayer member calls self._moe_forward, so emit the helper method.
  if (memberTopo.some(c => c.type === 'moeLayer')) {
    code += MOE_FORWARD_METHOD;
  }

  code += '\n    def forward(self, x):\n';
  const memberVars = new Map<string, string>();

  for (const comp of memberTopo) {
    if (comp.type === 'stickyNote') continue;
    if (comp.type === 'input') { memberVars.set(comp.id, 'x'); continue; }
    if (comp.type === 'output') {
      const last = comp.inputs[0] ? (memberVars.get(comp.inputs[0]) ?? 'x') : 'x';
      code += `        return ${last}\n`;
      continue;
    }
    const layerName = memberLayerNames[comp.id];
    const fwd = generateForwardCode(comp, layerName, model, memberVars, connToFrom);
    if (fwd) {
      const varName = `${comp.type.replace(/([A-Z])/g, '_$1').toLowerCase().replace(/^_/, '')}_${comp.id.slice(-4)}`;
      memberVars.set(comp.id, varName);
      code += `        ${varName} = ${fwd}\n`;
    } else {
      const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
      const passVar = prevId ? (memberVars.get(prevId) ?? 'x') : 'x';
      memberVars.set(comp.id, passVar);
      if (isUnsupportedPassthrough(comp)) {
        code += `        # TODO: layer '${comp.name}' (${comp.type}) is not yet supported by the exporter; passing through unchanged\n`;
      }
    }
  }

  // If no output component, return last computed variable
  if (!memberTopo.some(c => c.type === 'output')) {
    const lastVar = Array.from(memberVars.values()).pop() ?? 'x';
    code += `        return ${lastVar}\n`;
  }

  code += '\n';
  return { classCode: code, className };
}

export function generatePyTorchCode(model: ModelArchitecture): string {
  const components = model.components;
  if (components.length === 0) {
    return '# No components in model';
  }

  // Build lookup maps once — used by shape-inference helpers throughout
  const compMap: Map<string, MLComponent> = new Map(components.map(c => [c.id, c]));
  const connToFrom: Map<string, string> = new Map(model.connections.map(c => [c.to, c.from]));
  // `connToFrom` keeps only the LAST edge per target, which is right for a
  // chain and silently wrong for every merge: `add`, `concatenate` and an
  // implicitly-concatenating `linear` all lost every parent but one, so the
  // exporter emitted `add_fused = one_of_three` and a Linear(192, 64) fed a
  // 64-wide tensor. Keep the full parent list in connection order too.
  const connToFroms: Map<string, string[]> = new Map();
  for (const c of model.connections) {
    const list = connToFroms.get(c.to);
    if (list) list.push(c.from); else connToFroms.set(c.to, [c.from]);
  }

  // ── Group submodule preparation ──────────────────────────────────────────
  interface GroupInfo {
    group: ComponentGroup;
    className: string;
    attrName: string;
    memberSet: Set<string>;
    entryId: string;
    exitId: string;
    classCode: string;
  }
  const eligibleGroups = (model.groups ?? []).filter(g => {
    const nonIO = g.componentIds.filter(id => {
      const c = compMap.get(id);
      return c && c.type !== 'input' && c.type !== 'output';
    });
    return nonIO.length >= 2;
  });

  const topoForGroups = topologicalSort(components, model);
  const groupInfos: GroupInfo[] = [];
  const compToGroupInfo = new Map<string, GroupInfo>();

  for (const group of eligibleGroups) {
    const memberSet = new Set(group.componentIds);
    const clsName = groupClassName(group.name);
    const attrName = group.name
      .toLowerCase()
      .replace(/[\s\-]+/g, '_')
      .replace(/[^a-z0-9_]/g, '')
      .replace(/^([0-9])/, '_$1') || 'group';
    let entryId = '';
    let exitId = '';
    for (const comp of topoForGroups) {
      if (!memberSet.has(comp.id)) continue;
      if (!entryId) entryId = comp.id;
      exitId = comp.id;
    }
    if (!entryId || !exitId) continue;
    const { classCode } = generateGroupSubmodule(group, model, compMap, connToFrom);
    const info: GroupInfo = { group, className: clsName, attrName, memberSet, entryId, exitId, classCode };
    groupInfos.push(info);
    for (const id of group.componentIds) compToGroupInfo.set(id, info);
  }

  const hasAudio = components.some(c => ['melSpectrogram', 'mfcc', 'stft', 'audioConv'].includes(c.type));
  const hasGraph = components.some(c => ['graphConv', 'gcn', 'graphAttention', 'gat', 'graphSAGE'].includes(c.type));
  let code = '# Architecture designed with Neurarch: https://neurarch.com\n';
  code += '# PyTorch: compatible with Python 3.8+ and torch>=1.12\n';
  code += '# Colab: pip install torch torchvision  (usually pre-installed)\n';
  if (hasAudio) code += '# Audio: pip install torchaudio\n';
  // Honest-export summary: list every layer the exporter cannot emit yet, so a
  // user is never silently handed an identity op where a real layer belongs.
  const unsupported = components.filter(isUnsupportedPassthrough);
  if (unsupported.length > 0) {
    code += `#\n# WARNING: ${unsupported.length} layer(s) below are not yet supported by the PyTorch\n`;
    code += '# exporter and pass their input through UNCHANGED in forward():\n';
    for (const c of unsupported) {
      code += `#   - ${c.name} (${c.type})\n`;
    }
  }
  code += '\n';
  code += 'import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom typing import Tuple\n';
  if (hasAudio) code += 'import torchaudio\n';
  // Same precedent as torchaudio: a real dependency the exported file
  // declares, rather than a layer quietly dropped from the forward pass.
  if (hasGraph) code += 'from torch_geometric.nn import GCNConv, GATConv, SAGEConv\n';
  code += '\n';

  // Emit hyperparameters as Python variables
  const hp = model.hyperparams ?? {};
  if (Object.keys(hp).length > 0) {
    code += '# ── Hyperparameters ──────────────────────────────────────\n';
    for (const [name, def] of Object.entries(hp)) {
      const val = def.type === 'str' ? `"${def.value}"` : String(def.value);
      const comment = def.description ? `  # ${def.description}` : '';
      code += `${name} = ${val}${comment}\n`;
    }
    code += '\n';
  }

  // ── Custom module class definitions (emitted before main class) ──────────
  const customModuleComponents = model.components.filter(c => c.type === 'customModule');
  if (customModuleComponents.length > 0) {
    const emittedIds = new Set<string>();
    code += '# ── Custom Layer Definitions ─────────────────────────────\n';
    for (const comp of customModuleComponents) {
      const layerId = comp.params._customLayerId;
      if (!layerId || emittedIds.has(layerId)) continue;
      emittedIds.add(layerId);
      const def = getCustomLayerById(layerId);
      if (def?.code) code += def.code + '\n\n';
    }
  }

  // ── Shared helper classes (emitted before group + main classes) ──────────
  if (model.components.some(c => c.type === 'sharedExpertMoE')) {
    code += SHARED_EXPERT_MOE_CLASS;
  }
  for (const type of Object.keys(HELPER_CLASSES)) {
    if (model.components.some(c => c.type === type)) code += HELPER_CLASSES[type];
  }

  // ── Group submodule class definitions (emitted before main class) ─────────
  for (const info of groupInfos) {
    code += info.classCode;
  }

  // Sanitize model name for Python class name (remove spaces, hyphens, and invalid characters)
  const className = (model.name || 'Model')
    .replace(/\s+/g, '')
    .replace(/-/g, '_')
    .replace(/[^a-zA-Z0-9_]/g, '')
    .replace(/^([0-9])/, '_$1') || 'Model';
  code += `class ${className}(nn.Module):\n`;
  code += '    def __init__(self):\n';
  code += '        super().__init__()\n\n';

  // Generate __init__ layers (skip group members; add group instances instead)
  const layerCounter: Record<string, number> = {};
  const componentToLayerName: Record<string, string> = {};

  for (const comp of components) {
    if (comp.type === 'input' || comp.type === 'output' || comp.type === 'stickyNote') continue;
    if (compToGroupInfo.has(comp.id)) continue;  // handled by group submodule

    const baseName = comp.type;
    const count = (layerCounter[baseName] || 0) + 1;
    layerCounter[baseName] = count;
    const layerName = `${baseName}_${count}`;
    componentToLayerName[comp.id] = layerName;

    const layerCode = generateLayerCode(comp, model, compMap, connToFrom);
    if (layerCode) {
      code += `        self.${layerName} = ${layerCode}\n`;
      // Augmentation: freeze weights
      if (comp.augmentations?.includes('freeze')) {
        code += `        self.${layerName}.requires_grad_(False)  # frozen\n`;
      }
      // Augmentation: INT8 quantization stub
      if (comp.augmentations?.includes('quantize_int8')) {
        code += `        # TODO: quantize self.${layerName} → torch.quantization.quantize_dynamic(self.${layerName}, dtype=torch.qint8)\n`;
      }
    }
  }

  // Add group submodule instances (de-dup by attrName)
  const addedGroupAttrs = new Set<string>();
  for (const info of groupInfos) {
    if (!addedGroupAttrs.has(info.attrName)) {
      code += `        self.${info.attrName} = ${info.className}()  # ${info.group.name}\n`;
      addedGroupAttrs.add(info.attrName);
    }
  }

  // Any non-grouped moeLayer calls self._moe_forward, so emit the helper method.
  if (components.some(c => c.type === 'moeLayer' && !compToGroupInfo.has(c.id))) {
    code += MOE_FORWARD_METHOD;
  }
  if (components.some(c => c.type === 'featureInteraction')) {
    code += DLRM_INTERACT_METHOD;
  }

  // Find all input components
  const inputComponents = components.filter(c => c.type === 'input');
  const hasMultipleInputs = inputComponents.length >= 2;

  // Generate forward signature.
  // Only two inputs were ever named, so a third input component (BST's user
  // profile, wide-and-deep's crossed features) resolved to the literal 'x' and
  // the export ended in `NameError: name 'x' is not defined`.
  const inputVarNames = inputComponents.map((_, i) => (i === 0 ? 'src' : i === 1 ? 'tgt' : `in${i + 1}`));
  // torch_geometric convolutions need the edge list, and it is an input to the
  // model, not a layer in the graph.
  const edgeParam = hasGraph ? ', edge_index=None' : '';
  if (hasMultipleInputs) {
    const params = inputVarNames.map((n, i) => (i === 0 ? n : `${n}=None`)).join(', ');
    code += `\n    def forward(self, ${params}${edgeParam}):\n`;
  } else {
    code += `\n    def forward(self, x${edgeParam}):\n`;
  }

  // Generate forward pass with support for complex connections (multiple inputs)
  const sortedComponents = topoForGroups;

  // Track variable names for each component
  const componentVars = new Map<string, string>();
  if (hasMultipleInputs) {
    inputComponents.forEach((c, i) => componentVars.set(c.id, inputVarNames[i]));
  } else {
    const inputComponent = inputComponents[0];
    if (inputComponent) componentVars.set(inputComponent.id, 'x');
  }

  // Generate forward code for each component
  let hasReturn = false;
  for (const comp of sortedComponents) {
    if (comp.type === 'stickyNote') continue;
    if (comp.type === 'input') {
      // Already mapped above — just emit a comment
      code += `        # ${comp.name || 'Input'} shape: ${JSON.stringify(comp.outputShape || comp.params?.shape || [])}\n`;
      continue;
    }

    if (comp.type === 'output') {
      // Output component: find the input variable and return it
      // `comp.inputs` is empty on any graph whose topology lives only in
      // `connections` (most templates), so this used to fall through to the
      // literal 'x' — undefined in a multi-input `forward(self, src, tgt)`,
      // making every such export end in `NameError: name 'x' is not defined`.
      const lastSrcId = comp.inputs[0] ?? connToFrom.get(comp.id);
      const lastVar = (lastSrcId && componentVars.get(lastSrcId)) || 'x';
      code += `        # Output\n`;
      code += `        return ${lastVar}\n`;
      hasReturn = true;
      continue;
    }

    // ── Group member handling ──────────────────────────────────────────────
    const groupInfo = compToGroupInfo.get(comp.id);
    if (groupInfo) {
      if (comp.id === groupInfo.entryId) {
        // Emit a single call to the group submodule
        const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
        const inputVar = prevId ? (componentVars.get(prevId) ?? 'x') : 'x';
        const varName = `${groupInfo.attrName}_out`;
        code += `        ${varName} = self.${groupInfo.attrName}(${inputVar})  # ${groupInfo.group.name}\n`;
        // Propagate output var to all group members so connections out of any member work
        for (const mid of groupInfo.group.componentIds) componentVars.set(mid, varName);
      }
      // Skip non-entry members — their vars already set above
      continue;
    }

    const layerName = componentToLayerName[comp.id];
    const forwardCode = generateForwardCode(comp, layerName, model, componentVars, connToFrom, connToFroms);

    if (forwardCode) {
      // Generate variable name — sanitize ID chars so it's valid Python
      const baseName = comp.type.replace(/([A-Z])/g, '_$1').toLowerCase().replace(/^_/, '');
      const idSuffix = comp.id.slice(-6).replace(/[^a-z0-9]/gi, '_');
      const varName = `${baseName}_${idSuffix}`;
      componentVars.set(comp.id, varName);
      // Augmentation wrappers in forward pass
      if (comp.augmentations?.includes('gradient_checkpoint')) {
        code += `        ${varName} = torch.utils.checkpoint.checkpoint(self.${layerName}, ${forwardCode.match(/\(([^)]+)\)/)?.[1] ?? 'x'})  # gradient checkpoint\n`;
      } else if (comp.augmentations?.includes('amp')) {
        code += `        with torch.autocast(device_type='cuda'):  # amp\n`;
        code += `            ${varName} = ${forwardCode}\n`;
      } else {
        code += `        ${varName} = ${forwardCode}\n`;
      }
    } else {
      // Architectural pattern with no forward code (positionalEncoding, residual, etc.)
      const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
      const passthroughVar = prevId ? (componentVars.get(prevId) ?? 'x') : 'x';
      componentVars.set(comp.id, passthroughVar);
      if (comp.type === 'positionalEncoding') {
        // Check if input is from a conv2d (ViT patch embedding) → need reshape first
        const prevComp = prevId ? compMap.get(prevId) : null;
        if (prevComp?.type === 'conv2d') {
          // ViT: reshape [B, embed_dim, H/P, W/P] → [B, num_patches, embed_dim]
          code += `        ${passthroughVar} = ${passthroughVar}.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]\n`;
          code += `        # positionalEncoding: add learned or sinusoidal PE here\n`;
        } else {
          code += `        # positionalEncoding: add positional encoding externally (e.g. sinusoidal or learned PE)\n`;
        }
      } else if (comp.type === 'rope') {
        code += `        # rope: RoPE applied inside attention (no separate layer needed)\n`;
      } else if (comp.type === 'residual' || comp.type === 'skipConnection') {
        code += `        # Residual connection: wire shortcut manually if needed\n`;
      } else if (isUnsupportedPassthrough(comp)) {
        code += `        # TODO: layer '${comp.name}' (${comp.type}) is not yet supported by the exporter; passing through unchanged\n`;
      }
    }
  }

  // Only add return statement if no output component was found
  if (!hasReturn) {
    const outputComponent = sortedComponents.find(c => c.type === 'output');
    if (outputComponent && outputComponent.inputs.length > 0) {
      const outputVar = componentVars.get(outputComponent.inputs[0]) || 'x';
      code += `        return ${outputVar}\n`;
    } else {
      // If no output component, return the last computed variable or input
      const lastVar = Array.from(componentVars.values()).pop() || 'x';
      code += `        return ${lastVar}\n`;
    }
  }

  // ── Inference example ────────────────────────────────────────────────────
  const hasEmbedding = sortedComponents.some(c => c.type === 'embedding');
  const hasConv2d    = sortedComponents.some(c => c.type === 'conv2d');
  // `(1)` is the integer 1 in Python, not a tuple, and torch.randint rejects
  // it. Any single-axis example shape needs the trailing comma.
  const pyTuple = (dims: number[]): string => (dims.length === 1 ? `${dims[0]},` : dims.join(', '));
  /** The layer an input component actually feeds, so the example tensor can be
   *  integer token ids for an embedding and floats for everything else.
   *  Emitting randint for a Linear/Conv tower is what produced
   *  "mat1 and mat2 must have the same dtype, but got Long and Float". */
  const consumerOf = (comp: MLComponent | undefined): MLComponent | undefined => {
    if (!comp) return undefined;
    const nextId = model.connections.find(c => c.from === comp.id)?.to;
    return nextId ? compMap.get(nextId) : undefined;
  };
  const tokenSourceFor = (comp: MLComponent | undefined): MLComponent | null => {
    const next = consumerOf(comp);
    return next?.type === 'embedding' || next?.type === 'embeddingBag' ? next : null;
  };
  const vocabOf = (emb: MLComponent | null): number =>
    (emb?.params?.numEmbeddings as number | undefined)
    ?? (emb?.params?.vocabSize as number | undefined)
    ?? 50000;
  const makeExampleShape = (comp: MLComponent | undefined): number[] => {
    const raw = (comp?.params?.shape ?? comp?.outputShape) as number[] | undefined;
    // Shapes are batchless, with one documented exception: `[1, L]` for token
    // ids is the house convention (TEMPLATE_CONVENTIONS rule 1), where the
    // leading 1 already stands in for the batch. Everywhere else a leading 1 is
    // a single CHANNEL, and treating it as a batch is what shipped simple-cnn
    // ([1,28,28]) as an unbatched 3-D tensor: conv2d accepts it, flatten(1)
    // then yields [32,196] and the classifier's Linear(6272,128) raises.
    if (raw && raw.length > 0) {
      // The exception is `[1, L]` specifically: rank 2 or more. A rank-1 `[1]`
      // is one id, not a batch of ids, and reading it as the batch left BST's
      // target-item branch rank 2 while its behaviour branch was rank 3.
      const housesItsOwnBatch = raw.length >= 2 && raw[0] === 1 && tokenSourceFor(comp) !== null;
      return housesItsOwnBatch ? raw : [1, ...raw];
    }
    // Infer a sensible default based on the architecture type
    if (hasEmbedding) return [1, 128];          // NLP: batch × seq_len
    if (!hasConv2d)   return [1, 64];           // MLP/tabular: batch × features
    return [1, 3, 224, 224];                    // Vision: batch × C × H × W
  };

  code += `\n\nif __name__ == '__main__':\n`;
  code += `    model = ${className}()\n`;
  code += `    model.eval()\n\n`;
  // A graph conv reads `[num_nodes, in_features]` and an edge list; there is no
  // batch axis to prepend, and an edge list has to index nodes that exist.
  const GRAPH_EXAMPLE_NODES = 4;
  if (hasGraph) {
    code += `    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)  # (2, num_edges) COO\n`;
  }

  if (hasMultipleInputs) {
    // One example tensor per input, named the same as the forward parameters.
    // The bound used to be `params.shape[0]`, a sequence length standing in for
    // a vocabulary: a [1]-shaped id input became randint(0, 1, ...), every id
    // zero. Take the vocabulary from the embedding that consumes the input, and
    // fall back to floats when nothing does.
    inputComponents.forEach((comp, i) => {
      const name = inputVarNames[i];
      const shape = makeExampleShape(comp);
      const emb = tokenSourceFor(comp);
      if (hasGraph) {
        const feats = shape[shape.length - 1];
        code += emb
          ? `    ${name} = torch.randint(0, ${vocabOf(emb)}, (${GRAPH_EXAMPLE_NODES},))  # ${comp.name} (num_nodes,)\n`
          : `    ${name} = torch.randn(${GRAPH_EXAMPLE_NODES}, ${feats})  # ${comp.name} (num_nodes, in_features)\n`;
        return;
      }
      code += emb
        ? `    ${name} = torch.randint(0, ${vocabOf(emb)}, (${pyTuple(shape)}))  # ${comp.name}\n`
        : `    ${name} = torch.randn(${pyTuple(shape)})  # ${comp.name}\n`;
    });
    code += `    with torch.no_grad():\n`;
    code += `        output = model(${inputVarNames.join(', ')}${hasGraph ? ', edge_index' : ''})\n\n`;
    for (const name of inputVarNames) {
      code += `    print(f'${name.padEnd(6)} shape : {tuple(${name}.shape)}')\n`;
    }
    code += `    print(f'Output shape : {tuple(output.shape)}')\n`;
  } else {
    const inputComp = inputComponents[0];
    const exampleShape = makeExampleShape(inputComp);
    const shapeStr = pyTuple(exampleShape);
    let dimLabels: string[];
    if (exampleShape.length === 2) {
      dimLabels = ['batch', 'features'];
    } else if (exampleShape.length === 3) {
      dimLabels = exampleShape[1] < 64 ? ['batch', 'seq_len', 'embed_dim'] : ['batch', 'channels', 'length'];
    } else if (exampleShape.length === 4) {
      dimLabels = ['batch', 'channels', 'height', 'width'];
    } else {
      dimLabels = exampleShape.map((_, i) => `dim_${i}`);
    }
    const shapeComment = `# (${dimLabels.join(', ')})`;
    // Use randint for NLP/embedding models (1D or 2D input that feeds into an embedding)
    // Integer ids only when an embedding actually consumes them. The old test
    // also fired on `exampleShape.length <= 2`, so a tabular MLP whose first
    // layer is a Linear got a Long tensor and raised on dtype.
    const inputEmb = tokenSourceFor(inputComp)
      ?? (sortedComponents.find(c => c.type !== 'input' && c.type !== 'output')?.type === 'embedding'
        ? sortedComponents.find(c => c.type !== 'input' && c.type !== 'output') ?? null
        : null);
    if (hasGraph) {
      const feats = exampleShape[exampleShape.length - 1];
      code += inputEmb
        ? `    x = torch.randint(0, ${vocabOf(inputEmb)}, (${GRAPH_EXAMPLE_NODES},))  # (num_nodes,)\n`
        : `    x = torch.randn(${GRAPH_EXAMPLE_NODES}, ${feats})  # (num_nodes, in_features)\n`;
    } else if (inputEmb) {
      code += `    x = torch.randint(0, ${vocabOf(inputEmb)}, (${shapeStr}))  ${shapeComment}\n`;
    } else {
      code += `    x = torch.randn(${shapeStr})  ${shapeComment}\n`;
    }
    code += `    with torch.no_grad():\n`;
    code += `        output = model(x${hasGraph ? ', edge_index' : ''})\n\n`;
    code += `    print(f'Input  shape : {tuple(x.shape)}')\n`;
    code += `    print(f'Output shape : {tuple(output.shape)}')\n`;
  }
  code += `    total = sum(p.numel() for p in model.parameters())\n`;
  code += `    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)\n`;
  code += `    print(f'Parameters   : {total:,} total, {trainable:,} trainable')\n`;

  return code;
}

/** Resolve the input feature size for sequence models (LSTM/GRU/RNN).
 *  Falls back to upstream embedding's embedDim when shape propagation fails. */
function resolveSequenceInputSize(
  comp: MLComponent,
  inputShape: TensorShape | null,
  compMap: Map<string, MLComponent>,
): string | number {
  if (inputShape && Array.isArray(inputShape)) {
    if (inputShape.length === 3) return inputShape[2];
    if (inputShape.length === 2) return inputShape[1];
  }
  // Shape propagation failed — look for an upstream embedding component
  const visited = new Set<string>();
  const findEmbed = (id: string): number | null => {
    if (visited.has(id)) return null;
    visited.add(id);
    const c = compMap.get(id);
    if (!c) return null;
    if (c.type === 'embedding') return c.params.embedDim || c.params.embeddingDim || 128;
    for (const inId of c.inputs) {
      const r = findEmbed(inId);
      if (r !== null) return r;
    }
    return null;
  };
  for (const inId of comp.inputs) {
    const embedDim = findEmbed(inId);
    if (embedDim !== null) return embedDim;
  }
  return 'input_size';  // give up — user must fill in
}

/** Resolve a param value: if it's a "$varName" binding, return the variable name for use in generated code */
function resolveParam(value: any, hp: Record<string, any>): any {
  if (typeof value === 'string' && value.startsWith('$')) {
    const varName = value.slice(1);
    return varName in hp ? varName : value;
  }
  return value;
}

function generateLayerCode(
  comp: MLComponent,
  model: ModelArchitecture,
  compMap: Map<string, MLComponent>,
  connToFrom: Map<string, string>,
): string | null {
  const { type } = comp;
  const hp = model.hyperparams ?? {};
  // Build resolved params: $varName references become the variable name string in generated code
  const params: Record<string, any> = Object.fromEntries(
    Object.entries(comp.params).map(([k, v]) => [k, resolveParam(v, hp)])
  );
  const inputShape = getInputShape(comp, model, compMap, connToFrom);

  switch (type) {
    case 'linear': {
      let inFeatures: string | number = 'in_features';
      if (inputShape && Array.isArray(inputShape)) {
        if (inputShape.length === 1) {
          inFeatures = inputShape[0];
        } else {
          // Check if upstream is a sequence model (LSTM/GRU/RNN) — use last dim only
          const upstreamComp = comp.inputs[0]
            ? compMap.get(comp.inputs[0])
            : null;
          const upstreamType = upstreamComp?.type || '';
          if (['lstm', 'gru', 'rnn', 'bidirectionalLSTM', 'multiHeadAttention',
               'transformerBlock', 'feedForward', 'layerNorm'].includes(upstreamType)) {
            // NLP: Linear operates on last dimension only
            inFeatures = inputShape[inputShape.length - 1];
          } else {
            // CV/other: flatten all dims
            inFeatures = inputShape.reduce((a, b) => a * b, 1);
          }
        }
      }
      // Try to resolve from upstream LSTM/GRU when shape propagation failed
      if (inFeatures === 'in_features') {
        // Walk upstream through pass-through layers (dropout, relu, etc.)
        const PASSTHROUGH = new Set(['dropout', 'relu', 'gelu', 'sigmoid', 'tanh', 'swish',
          'leakyRelu', 'softmax', 'layerNorm', 'positionalEncoding', 'rope']);
        let upId = comp.inputs[0];
        while (upId) {
          const upComp = compMap.get(upId);
          if (!upComp) break;
          if (['lstm', 'gru', 'rnn', 'bidirectionalLSTM'].includes(upComp.type)) {
            const h = upComp.params.hiddenSize || 128;
            const mult = (upComp.type === 'bidirectionalLSTM' || upComp.params.bidirectional) ? 2 : 1;
            inFeatures = h * mult;
            break;
          }
          if (!PASSTHROUGH.has(upComp.type)) break;
          upId = upComp.inputs[0];
        }
      }
      if (params.inFeatures !== undefined) {
        inFeatures = params.inFeatures;
      }
      return `nn.Linear(${inFeatures}, ${params.outFeatures})`;
    }
    
    case 'conv2d':
      // For Conv2d, infer in_channels from input shape
      // Note: input component shape may be [batch, C, H, W] or [C, H, W]
      let inChannels: string | number = 'in_channels';
      if (inputShape && Array.isArray(inputShape)) {
        if (inputShape.length === 4) {
          // [batch, channels, height, width]
          inChannels = inputShape[1];
        } else if (inputShape.length === 3) {
          // [C, H, W] — template format
          inChannels = inputShape[0];
        } else if (inputShape.length === 2) {
          // [C, L] — possible 1D case
          inChannels = inputShape[0];
        }
      }
      if (params.inChannels !== undefined) {
        inChannels = params.inChannels;
      }
      // Fallbacks matter: a padding-less agent-built node used to emit the
      // literal "padding=undefined" (a NameError), and the absent-padding
      // convention must be 0 to match convOutLen and torch itself.
      return `nn.Conv2d(${inChannels}, ${params.outChannels ?? 32}, kernel_size=${pyDim(params.kernelSize, 3)}, stride=${pyDim(params.stride, 1)}, padding=${pyDim(params.padding, 0)})`;
    
    case 'conv1d': {
      // Batchless convention: [C, L] (channels, samples). Rank-3 means a
      // leading batch-like dim, so channels sit at rank-2 in every case.
      let inChannels1d: string | number = 'in_channels';
      if (inputShape && Array.isArray(inputShape) && inputShape.length >= 2) {
        inChannels1d = inputShape[inputShape.length - 2];
      }
      if (params.inChannels !== undefined) {
        inChannels1d = params.inChannels;
      }
      return `nn.Conv1d(${inChannels1d}, ${params.outChannels ?? 32}, kernel_size=${pyDim(params.kernelSize, 3)}, stride=${pyDim(params.stride, 1)}, padding=${pyDim(params.padding, 0)})`;
    }
    
    case 'conv3d': {
      const c3dIn = params.inChannels ?? (inputShape?.[1] ?? 'in_channels');
      return `nn.Conv3d(${c3dIn}, ${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 3)}, stride=${pyDim(params.stride, 1)}, padding=${pyDim(params.padding, 0)})`;
    }
    case 'depthwiseConv2d': {
      const dwIn = params.inChannels ?? (inputShape?.[0] ?? 'in_channels');
      const dm = params.depthMultiplier || 1;
      return `nn.Conv2d(${dwIn}, ${dwIn}*${dm}, kernel_size=${pyDim(params.kernelSize, 3)}, stride=${pyDim(params.stride, 1)}, padding=${pyDim(params.padding, 0)}, groups=${dwIn}, bias=True)`;
    }
    case 'separableConv2d': {
      const scIn = params.inChannels ?? (inputShape?.[0] ?? 'in_channels');
      const scOut = params.outChannels || scIn;
      const scK = pyDim(params.kernelSize, 3);
      // Depthwise + pointwise as Sequential
      return `nn.Sequential(\n            nn.Conv2d(${scIn}, ${scIn}, kernel_size=${scK}, stride=${pyDim(params.stride, 1)}, padding=${pyDim(params.padding, 0)}, groups=${scIn}, bias=False),\n            nn.Conv2d(${scIn}, ${scOut}, kernel_size=1)\n        )`;
    }
    case 'transposeConv2d': {
      const tcIn = params.inChannels ?? (inputShape?.[0] ?? 'in_channels');
      return `nn.ConvTranspose2d(${tcIn}, ${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride, 2)}, padding=${pyDim(params.padding, 0)})`;
    }
    case 'maxpool2d':
      return `nn.MaxPool2d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride || params.kernelSize, 2)}, padding=${pyDim(params.padding, 0)})`;

    case 'avgpool2d':
      return `nn.AvgPool2d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride || params.kernelSize, 2)}, padding=${pyDim(params.padding, 0)})`;
    
    case 'dropout':
      return `nn.Dropout(p=${params.p || 0.5})`;
    
    case 'batchNorm': {
      // Shapes stored WITHOUT batch dim: [C,H,W]=image, [C,L]=1d-conv, [N]=linear/flatten
      let numFeatures: string | number = 'num_features';
      let bnClass = 'BatchNorm2d';
      if (inputShape && Array.isArray(inputShape)) {
        if (inputShape.length === 3) {
          // [C, H, W] → 4-D batch tensor → BatchNorm2d(C)
          numFeatures = inputShape[0];
          bnClass = 'BatchNorm2d';
        } else if (inputShape.length === 4) {
          // [B, C, H, W] (rare, already has batch) → BatchNorm2d(C)
          numFeatures = inputShape[1];
          bnClass = 'BatchNorm2d';
        } else if (inputShape.length === 2) {
          // [C, L] → 3-D batch tensor [B,C,L] → BatchNorm1d(C)
          numFeatures = inputShape[0];
          bnClass = 'BatchNorm1d';
        } else if (inputShape.length === 1) {
          // [N] → 2-D batch tensor [B,N] → BatchNorm1d(N)
          numFeatures = inputShape[0];
          bnClass = 'BatchNorm1d';
        }
      } else if (params.numFeatures !== undefined) {
        numFeatures = params.numFeatures;
        bnClass = 'BatchNorm2d'; // conservative default
      }
      return `nn.${bnClass}(${numFeatures})`;
    }
    
    case 'flatten':
      return null; // Flatten is functional
    case 'embedding':
      return `nn.Embedding(${params.numEmbeddings || params.vocabSize || 10000}, ${params.embeddingDim || params.embedDim || 128})`;
    case 'embeddingBag':
      // The graph says this node turns N ids into N vectors ([N, D] in the
      // registry, which is what DLRM's interaction counts pairs over).
      // `nn.EmbeddingBag` pools instead and returns [B, D], so the exported
      // model handed the interaction one vector where the design says 26 and
      // the top MLP got 65 features instead of 415. `nn.Embedding` is the
      // module that does what the graph declares; a faithful DLRM uses one bag
      // per categorical feature, which this single node does not express.
      return `nn.Embedding(${params.numEmbeddings ?? params.vocabSize ?? 10000}, ${params.embeddingDim ?? params.embedDim ?? 64})`;
    case 'layerNorm':
      let normFeatures: string | number = 'normalized_shape';
      if (inputShape && Array.isArray(inputShape) && inputShape.length > 0) {
        // LayerNorm typically normalizes the last dimension
        normFeatures = inputShape[inputShape.length - 1];
      } else if (params.normalizedShape) {
        normFeatures = Array.isArray(params.normalizedShape) 
          ? params.normalizedShape[0] 
          : params.normalizedShape;
      }
      return `nn.LayerNorm(${normFeatures})`;
    case 'multiHeadAttention':
      // Multi-head attention as a custom module (PyTorch 1.9+)
      const embedDim = params.hiddenDim || params.embedDim || 512;
      const numHeads = params.numHeads || 8;
      return `nn.MultiheadAttention(embed_dim=${embedDim}, num_heads=${numHeads}, batch_first=True)`;
    case 'feedForward':
      // Feed-forward network: Linear -> Activation -> Linear
      const hiddenDim = params.hiddenDim || params.embedDim || 512;
      const ffDim = params.ffDim || 2048;
      // Note: This is simplified - in practice, you'd create a Sequential
      return `nn.Sequential(
            nn.Linear(${hiddenDim}, ${ffDim}),
            nn.ReLU(),
            nn.Linear(${ffDim}, ${hiddenDim})
        )`;
    case 'lstm': {
      let lstmInputSize: string | number = resolveSequenceInputSize(comp, inputShape, compMap);
      if (params.inputSize !== undefined) lstmInputSize = params.inputSize;
      // numLayers / bidirectional must reach the emitted module: the registry's
      // shape inference doubles the output width for bidirectional, so dropping
      // the flag here would hand downstream Linear(in_features=2H) an H-wide
      // tensor and crash at runtime.
      const lstmLayers = params.numLayers || 1;
      const lstmBidir = params.bidirectional ? ', bidirectional=True' : '';
      return `nn.LSTM(${lstmInputSize}, ${params.hiddenSize || 128}, num_layers=${lstmLayers}, batch_first=True${lstmBidir})`;
    }
    case 'gru': {
      let gruInputSize: string | number = resolveSequenceInputSize(comp, inputShape, compMap);
      if (params.inputSize !== undefined) gruInputSize = params.inputSize;
      const gruLayers = params.numLayers || 1;
      const gruBidir = params.bidirectional ? ', bidirectional=True' : '';
      return `nn.GRU(${gruInputSize}, ${params.hiddenSize || 128}, num_layers=${gruLayers}, batch_first=True${gruBidir})`;
    }
    case 'rnn': {
      let rnnInputSize: string | number = resolveSequenceInputSize(comp, inputShape, compMap);
      if (params.inputSize !== undefined) rnnInputSize = params.inputSize;
      return `nn.RNN(${rnnInputSize}, ${params.hiddenSize || 128}, num_layers=${params.numLayers || 1}, batch_first=True)`;
    }
    case 'bidirectionalLSTM': {
      let biLstmInput: string | number = resolveSequenceInputSize(comp, inputShape, compMap);
      if (params.inputSize !== undefined) biLstmInput = params.inputSize;
      return `nn.LSTM(${biLstmInput}, ${params.hiddenSize || 128}, num_layers=${params.numLayers || 1}, batch_first=True, bidirectional=True)`;
    }
    case 'gelu':
      return `nn.GELU()`;
    case 'swish':
      return `nn.SiLU()`;
    case 'leakyRelu':
      return `nn.LeakyReLU(negative_slope=${params.negativeSlope || 0.01})`;
    case 'elu':
      return `nn.ELU(alpha=${params.alpha || 1.0})`;
    case 'prelu':
      return `nn.PReLU(num_parameters=${params.numParameters || 1})`;
    case 'softmax':
      return `nn.Softmax(dim=-1)`;
    case 'globalAvgPool2d':
      return `nn.AdaptiveAvgPool2d(1)`;
    case 'adaptiveAvgPool2d':
    case 'adaptiveMaxPool2d': {
      // Tuple output sizes must be emitted as (h, w); interpolating an array
      // directly would print "1,1" and a stray string would break the parens.
      const rawOut = params.outputSize ?? 1;
      const outStr = Array.isArray(rawOut) ? `(${rawOut.join(', ')})` : rawOut;
      const cls = type === 'adaptiveMaxPool2d' ? 'AdaptiveMaxPool2d' : 'AdaptiveAvgPool2d';
      return `nn.${cls}(${outStr})`;
    }
    case 'windowAttention': {
      // Swin-style window attention — typically implemented as a custom module
      const waDim = params.embedDim || 96;
      const waHeads = params.numHeads || 3;
      return `nn.MultiheadAttention(embed_dim=${waDim}, num_heads=${waHeads}, batch_first=True)  # Window attention (simplified)`;
    }
    case 'localAttention': {
      const laDim = params.embedDim || 512;
      const laHeads = params.numHeads || 8;
      const laWin = params.windowSize || 256;
      return `nn.MultiheadAttention(embed_dim=${laDim}, num_heads=${laHeads}, batch_first=True)  # Sliding window ${laWin} (simplified as full MHA; add a band mask for the real window)`;
    }
    case 'linearAttention': {
      const linDim = params.embedDim || 512;
      const linHeads = params.numHeads || 8;
      return `nn.MultiheadAttention(embed_dim=${linDim}, num_heads=${linHeads}, batch_first=True)  # Linear attention (simplified as MHA; swap in a kernel-feature map for O(n))`;
    }
    case 'learnedPositionalEmbedding': {
      const lpMax = params.maxLen || 512;
      const lpDim = params.embedDim || 768;
      return `nn.Embedding(${lpMax}, ${lpDim})  # learned absolute positional embedding`;
    }
    case 'mamba': {
      const mmD = params.dModel || 256;
      const mmState = params.dState || 16;
      const mmConv = params.dConv || 4;
      const mmExp = params.expand || 2;
      return `nn.Identity()  # Mamba(d_model=${mmD}, d_state=${mmState}, d_conv=${mmConv}, expand=${mmExp}), pip install mamba-ssm and swap in`;
    }
    case 'causalAttention': {
      const caDim   = params.embedDim || 512;
      const caHeads = params.numHeads  || 8;
      return `nn.MultiheadAttention(embed_dim=${caDim}, num_heads=${caHeads}, batch_first=True)`;
    }
    case 'groupedQueryAttention': {
      const D    = params.embedDim  || 4096;
      const H    = params.numHeads  || 32;
      const Hkv  = params.numKVHeads || 8;
      const hD   = Math.floor(D / H);
      return `nn.ModuleDict({
            'q_proj': nn.Linear(${D}, ${D},        bias=False),   # ${H} heads × ${hD}
            'k_proj': nn.Linear(${D}, ${Hkv * hD}, bias=False),   # ${Hkv} KV heads × ${hD}
            'v_proj': nn.Linear(${D}, ${Hkv * hD}, bias=False),
            'o_proj': nn.Linear(${D}, ${D},        bias=False),
        })  # GQA: ${H}Q / ${Hkv}KV heads (requires F.scaled_dot_product_attention)`;
    }
    case 'mla': {
      const D   = params.embedDim    || 4096;
      const H   = params.numHeads    || 32;
      const kvL = params.kvLatentDim || 512;
      const hD  = Math.floor(D / H);
      return `nn.ModuleDict({
            'q_proj':  nn.Linear(${D}, ${D},   bias=False),   # ${H} heads × ${hD}
            'kv_down': nn.Linear(${D}, ${kvL}, bias=False),   # compress K/V into the cached latent
            'k_up':    nn.Linear(${kvL}, ${D}, bias=False),   # reconstruct per-head K from the latent
            'v_up':    nn.Linear(${kvL}, ${D}, bias=False),   # reconstruct per-head V from the latent
            'o_proj':  nn.Linear(${D}, ${D},   bias=False),
        })  # MLA: at inference, cache the ${kvL}-dim latent instead of per-head K/V (simplified: decoupled-RoPE key path omitted)`;
    }
    case 'sharedExpertMoE': {
      const D = params.embedDim         || 4096;
      const E = params.numExperts       || 64;
      const S = params.numSharedExperts || 2;
      const I = params.expertDim        || 1408;
      const K = params.topK             || 6;
      // The SharedExpertMoE helper class is emitted once above the model class.
      return `SharedExpertMoE(embed_dim=${D}, num_experts=${E}, num_shared=${S}, expert_dim=${I}, top_k=${K})`;
    }
    case 'maxpool1d':
      return `nn.MaxPool1d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride || params.kernelSize, 2)})`;
    case 'avgpool1d':
      return `nn.AvgPool1d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride || params.kernelSize, 2)})`;
    case 'pixelShuffle':
      return `nn.PixelShuffle(${params.upscaleFactor || 2})`;
    case 'rmsNorm': {
      const rmsShape = params.normalizedShape || (inputShape?.[inputShape.length - 1]) || 512;
      return `nn.RMSNorm(${rmsShape})`;
    }
    case 'swiglu': {
      const D = params.embedDim ?? params.inFeatures ?? 4096;
      const I = params.intermediateSize ?? params.hiddenFeatures ?? params.ffDim ?? Math.round(D * 8 / 3);
      return `nn.ModuleDict({\n            'gate_proj': nn.Linear(${D}, ${I}, bias=False),\n            'up_proj':   nn.Linear(${D}, ${I}, bias=False),\n            'down_proj': nn.Linear(${I}, ${D}, bias=False),\n        })  # SwiGLU FFN (LLaMA-style)`;
    }
    case 'moeLayer': {
      const D = params.embedDim ?? 512;
      const E = params.numExperts ?? 8;
      const K = params.topK ?? 2;
      const I = params.expertDim ?? params.ffDim ?? Math.round(D * 8 / 3);
      // Gated (SwiGLU) experts unless the config says otherwise, the same three
      // matrices paramEstimator counts: Mixtral's w1 / w3 / w2. The experts used
      // to be built with two, so the exported Mixtral block had 0.98B parameters
      // against the 1.45B its plan priced.
      const expert = params.gatedExperts === false
        ? `nn.Sequential(\n                    nn.Linear(${D}, ${I}, bias=False), nn.SiLU(),\n                    nn.Linear(${I}, ${D}, bias=False),\n                )`
        : `nn.ModuleDict({\n                    'gate_proj': nn.Linear(${D}, ${I}, bias=False),\n                    'up_proj':   nn.Linear(${D}, ${I}, bias=False),\n                    'down_proj': nn.Linear(${I}, ${D}, bias=False),\n                })`;
      return `nn.ModuleDict({\n            'router': nn.Linear(${D}, ${E}, bias=False),\n            'experts': nn.ModuleList([\n                ${expert} for _ in range(${E})\n            ]),\n        })  # MoE top-${K}`;
    }
    case 'patchEmbed': {
      const P   = params.patchSize ?? 16;
      const D   = params.embedDim ?? 768;
      // The fallback was a literal 3, so patch-tst's 1-channel [1, 22, 1000]
      // window exported `nn.Conv2d(3, ...)` and raised on its own example.
      const inC = params.inChans ?? params.inChannels ?? inputShape?.[0] ?? 3;
      // With a class token the module is a ModuleDict whose `cls` is an
      // Embedding(1, D): exactly D learned parameters, the same count the
      // estimator adds, and prepended in forward.
      const R = Math.max(0, Math.floor(Number(params.registerTokens) || 0));
      if (params.clsToken && R > 0) {
        return `nn.ModuleDict({'proj': nn.Conv2d(${inC}, ${D}, kernel_size=${P}, stride=${P}), 'cls': nn.Embedding(1, ${D}), 'reg': nn.Embedding(${R}, ${D})})  # Patch embedding + class token + ${R} register tokens (DINOv2-style)`;
      }
      if (params.clsToken) {
        return `nn.ModuleDict({'proj': nn.Conv2d(${inC}, ${D}, kernel_size=${P}, stride=${P}), 'cls': nn.Embedding(1, ${D})})  # Patch embedding + class token (ViT-style)`;
      }
      return `nn.Conv2d(${inC}, ${D}, kernel_size=${P}, stride=${P})  # Patch embedding (ViT-style)`;
    }
    case 'seBlock': {
      const C   = params.channels ?? (inputShape?.[0] ?? 64);
      const r   = params.reductionRatio ?? params.reduction ?? 16;
      const mid = Math.max(1, Math.floor(C / r));
      return `nn.Sequential(\n            nn.AdaptiveAvgPool2d(1), nn.Flatten(),\n            nn.Linear(${C}, ${mid}), nn.ReLU(),\n            nn.Linear(${mid}, ${C}), nn.Sigmoid(),\n        )  # SE Block`;
    }
    case 'layerScale':
      return null;  // nn.Parameter, not a module — handled in forward pass
    case 'alibi':
    case 'dropPath':
      return null;  // Applied externally / stochastic depth via timm
    case 'reshape':
    case 'permute':
    case 'globalAvgPool1d':
    case 'mean':
      return null;  // handled in forward pass
    case 'upsample':
      return `nn.Upsample(scale_factor=${params.scaleFactor || 2}, mode='${params.mode || 'nearest'}')`;
    case 'instanceNorm': {
      // Batchless shapes (mirrors batchNorm): [C,H,W]=image → InstanceNorm2d(C),
      // [C,L]=1d → InstanceNorm1d(C), [B,C,H,W] (rare) → InstanceNorm2d(C).
      // Reading inputShape[1] took H for the channel count.
      let inChannels: string | number = 'num_features';
      let inClass = 'InstanceNorm2d';
      if (inputShape && Array.isArray(inputShape)) {
        if (inputShape.length === 4) {
          inChannels = inputShape[1];
        } else if (inputShape.length === 3) {
          inChannels = inputShape[0];
        } else if (inputShape.length === 2) {
          inChannels = inputShape[0];
          inClass = 'InstanceNorm1d';
        }
      }
      if (params.numFeatures !== undefined) inChannels = params.numFeatures;
      return `nn.${inClass}(${inChannels})`;
    }
    case 'groupNorm': {
      let gnChannels: string | number = 'num_channels';
      if (inputShape && Array.isArray(inputShape)) {
        if (inputShape.length === 4) gnChannels = inputShape[1];
        else if (inputShape.length === 3 || inputShape.length === 2) gnChannels = inputShape[0];
      }
      if (params.numChannels !== undefined) gnChannels = params.numChannels;
      return `nn.GroupNorm(${params.numGroups || 32}, ${gnChannels})`;
    }
    case 'transformerBlock': {
      // `shapeInference` reads embedDim ?? hiddenDim ?? dModel, this read only
      // the first two, so BST's `dModel: 64` block exported as a 512-wide
      // encoder layer: the verifier checked one model and the file was another.
      const tbDim = params.hiddenDim || params.embedDim || params.dModel || 512;
      const tbHeads = params.numHeads || 8;
      const tbFf = params.ffDim || params.dFf || tbDim * 4;
      // Decoder blocks have 2 inputs (tgt + memory from encoder) → TransformerDecoderLayer.
      // `comp.inputs` is empty whenever the graph carries its topology in
      // `connections`, so count the edges as well.
      const parentCount = Math.max(comp.inputs.length, model.connections.filter((e) => e.to === comp.id).length);
      const isDecoder = parentCount >= 2;
      if (isDecoder) {
        return `nn.TransformerDecoderLayer(d_model=${tbDim}, nhead=${tbHeads}, dim_feedforward=${tbFf}, batch_first=True)`;
      }
      return `nn.TransformerEncoderLayer(d_model=${tbDim}, nhead=${tbHeads}, dim_feedforward=${tbFf}, batch_first=True)`;
    }
    case 'selfAttention':
    case 'attention': {
      const attnDim = params.embedDim || params.hiddenDim || params.dModel || 128;
      const attnHeads = params.numHeads || 8;
      return `nn.MultiheadAttention(embed_dim=${attnDim}, num_heads=${attnHeads}, batch_first=True)`;
    }
    case 'crossAttention': {
      const xaDim = params.embedDim || params.hiddenDim || params.dModel || 512;
      const xaHeads = params.numHeads || 8;
      return `nn.MultiheadAttention(embed_dim=${xaDim}, num_heads=${xaHeads}, batch_first=True)`;
    }
    case 'crossModalAttention': {
      const cmaDim = params.embedDim || 256;
      const cmaHeads = params.numHeads || 8;
      return `nn.MultiheadAttention(embed_dim=${cmaDim}, num_heads=${cmaHeads}, batch_first=True)`;
    }
    case 'positionalEncoding':
    case 'residual':
    case 'skipConnection':
    case 'rope':
      return null; // Architecture patterns — not standard nn.Module layers
    case 'add':
    case 'multiply':
    case 'concatenate':
    case 'matmul':
      return null; // These are functional operations
    // ── RL heads ─────────────────────────────────────────────────────────────────
    case 'dqnHead': {
      const dqnH = params.hiddenSize ?? (inputShape?.[inputShape.length - 1] ?? 512);
      const dqnA = params.numActions || 18;
      return `nn.Linear(${dqnH}, ${dqnA})`;
    }
    case 'actorHead': {
      const actH = inputShape?.[inputShape.length - 1] ?? 256;
      return `nn.Linear(${actH}, ${params.numActions || 6})`;
    }
    case 'criticHead': {
      const crtH = inputShape?.[inputShape.length - 1] ?? 256;
      return `nn.Linear(${crtH}, ${params.outputDim || 1})`;
    }
    case 'policyNetwork': {
      const polIn = inputShape?.[inputShape.length - 1] ?? 'obs_dim';
      const polH = params.hiddenSize || 256;
      return `nn.Sequential(\n            nn.Linear(${polIn}, ${polH}),\n            nn.ReLU(),\n            nn.Linear(${polH}, ${params.numActions || 6})\n        )`;
    }
    case 'valueNetwork': {
      const valIn = inputShape?.[inputShape.length - 1] ?? 'obs_dim';
      const valH = params.hiddenSize || 256;
      return `nn.Sequential(\n            nn.Linear(${valIn}, ${valH}),\n            nn.ReLU(),\n            nn.Linear(${valH}, 1)\n        )`;
    }
    // ── Graph ─────────────────────────────────────────────────────────────────────
    case 'graphConv':
    case 'gcn':
      return `GCNConv(${params.inFeatures ?? inputShape?.[inputShape.length - 1] ?? 64}, ${params.outFeatures || 64})`;
    case 'graphAttention':
    case 'gat':
      return `GATConv(${params.inFeatures ?? inputShape?.[inputShape.length - 1] ?? 64}, ${params.outFeatures || 64}, heads=${params.numHeads || 1})`;
    case 'graphSAGE':
      return `SAGEConv(${params.inFeatures ?? inputShape?.[inputShape.length - 1] ?? 64}, ${params.outFeatures || 64})`;
    // ── Tabular ───────────────────────────────────────────────────────────────────
    case 'tabnet': {
      const tnIn = params.inputDim ?? (inputShape?.[inputShape.length - 1] ?? 'input_dim');
      const tnOut = params.outputDim || 64;
      return `nn.Sequential(\n            nn.Linear(${tnIn}, ${tnOut}),\n            nn.GELU()\n        )  # Simplified: use pytorch-tabnet for full TabNet`;
    }
    case 'featureInteraction':
      return null;  // Custom FM/DCN interaction — no standard nn.Module
    // ── Recommendation: sequential / generative ──────────────────────────────
    case 'targetAttention': {
      const taDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 64;
      return `TargetAttention(embed_dim=${taDim}, hidden_dim=${params.hiddenDim || 36})`;
    }
    case 'behaviorRetrieval': {
      const brDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 64;
      return `BehaviorRetrieval(top_k=${params.topK || 50}, embed_dim=${brDim}, mode="${params.mode || 'soft'}")`;
    }
    case 'multiInterest': {
      const miDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 64;
      return `MultiInterest(embed_dim=${miDim}, num_interests=${params.numInterests || 4}, num_iterations=${params.numIterations || 3})`;
    }
    case 'hstuBlock': {
      const hsDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 512;
      return `HSTUBlock(embed_dim=${hsDim}, num_heads=${params.numHeads || 4}, linear_dim=${params.linearDim || 128}, attn_dim=${params.attnDim || 128})`;
    }
    // ── Video latents / world models ─────────────────────────────────────────
    case 'causalConv3d': {
      const ccIn = params.inChannels ?? inputShape?.[0] ?? 3;
      const ccK = params.kernelSize ?? 3;
      return `CausalConv3d(${ccIn}, ${params.outChannels || 128}, kernel_size=${ccK}, stride=${params.stride ?? 1}, temporal_stride=${params.temporalStride ?? 1}, padding=${params.padding ?? Math.floor(Number(ccK) / 2)})`;
    }
    case 'rssm': {
      // The posterior head reads the encoder output beside the deterministic
      // state, so its width has to come from the graph, not from a default.
      const rsEmbed = inputShape?.[inputShape.length - 1] ?? 4096;
      return `RSSM(embed_dim=${rsEmbed}, deter_dim=${params.deterDim || 512}, stoch_dim=${params.stochDim || 32}, stoch_classes=${params.stochClasses || 32}, hidden_dim=${params.hiddenDim || 512})`;
    }
    case 'latentActionModel': {
      const laIn = inputShape?.[inputShape.length - 1] ?? 512;
      return `LatentActionModel(in_dim=${laIn}, latent_dim=${params.latentDim || 32}, codebook_size=${params.codebookSize || 8}, hidden_dim=${params.hiddenDim || 512})`;
    }
    case 'jepaPredictor': {
      const jpDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 768;
      return `JEPAPredictor(embed_dim=${jpDim}, predictor_dim=${params.predictorDim || 384}, depth=${params.depth || 6}, num_heads=${params.numHeads || 12})`;
    }
    case 'emaTarget':
      return `EMATarget(momentum=${params.momentum ?? 0.996})`;
    // ── Types that used to fall through to the "No layer code" warning, which
    //    made them silent passthroughs: shape-changing ones (lmHead, topK,
    //    tubeletEmbed) then produced a file whose output did not match the
    //    shape its own architecture page printed. ─────────────────────────────
    case 'lmHead': {
      const lmIn = params.hiddenSize ?? params.hiddenDim ?? params.embedDim
        ?? inputShape?.[inputShape.length - 1] ?? 768;
      return `nn.Linear(${lmIn}, ${params.vocabSize || 32000}, bias=False)`;
    }
    case 'residualVQ':
      return `ResidualVQ(num_quantizers=${params.numQuantizers || 8}, codebook_size=${params.codebookSize || 1024}, embed_dim=${params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 256})`;
    case 'timeEmbedding':
      return `TimestepEmbedding(dim=${params.dim || 256})`;
    case 'ditBlock':
      return `DiTBlock(hidden_dim=${params.hiddenDim || params.embedDim || 1152}, num_heads=${params.numHeads || 16}, cond_dim=${params.condDim || params.hiddenDim || 1152})`;
    case 'tubeletEmbed': {
      const tub = Array.isArray(params.tubeletSize) ? params.tubeletSize : [2, 16, 16];
      const tubIn = params.inChans ?? inputShape?.[0] ?? 3;
      return `nn.Conv3d(${tubIn}, ${params.embedDim || 768}, kernel_size=(${tub.join(', ')}), stride=(${tub.join(', ')}))`;
    }
    case 'topK':
      return null;  // torch.topk is functional — emitted in the forward pass
    // ── Multimodal connectors / retrieval objectives ─────────────────────────
    case 'patchMerger': {
      const pmIn = params.inDim ?? inputShape?.[inputShape.length - 1] ?? 1280;
      return `PatchMerger(merge_size=${params.mergeSize || 2}, d_in=${pmIn}, out_dim=${params.outDim || 3584})`;
    }
    case 'contrastiveHead': {
      const chIn = inputShape?.[inputShape.length - 1] ?? 768;
      return `ContrastiveHead(d_in=${chIn}, proj_dim=${params.projDim || 512}, temperature=${params.temperature ?? 0.07}, learnable_temp=${params.learnableTemp === false ? 'False' : 'True'}, normalize=${params.normalize === false ? 'False' : 'True'})`;
    }
    case 'matryoshkaHead': {
      const mhDim = params.embedDim ?? inputShape?.[inputShape.length - 1] ?? 768;
      const nested = Array.isArray(params.nestedDims) ? params.nestedDims : [768, 512, 256, 128, 64];
      return `MatryoshkaHead(embed_dim=${mhDim}, nested_dims=(${nested.join(', ')}))`;
    }
    case 'lateInteraction':
      return `LateInteraction(embed_dim=${params.embedDim || 128}, similarity="${params.similarity || 'cosine'}")`;
    // ── Types that changed the shape and silently passed through ────────────
    //    (see codeGenerator.passthrough.test.ts: a passthrough on a
    //     shape-changing type exports a file whose output cannot match the
    //     shape its own architecture page prints)
    case 'attentionPool': {
      const apDim = params.dim ?? inputShape?.[inputShape.length - 1] ?? 512;
      return `AttentionPooling(dim=${apDim}, num_heads=${params.numHeads || 8}, num_seeds=${params.numSeeds ?? 1})`;
    }
    case 'perceiverLatent':
      return `PerceiverLatent(num_latents=${params.numLatents || 64}, latent_dim=${params.latentDim || 768}, num_heads=${params.numHeads || 8})`;
    case 'vaeBottleneck': {
      const vbIn = params.inDim ?? inputShape?.[inputShape.length - 1] ?? 512;
      return `VAEBottleneck(d_in=${vbIn}, latent_dim=${params.latentDim || 128})`;
    }
    case 'geglu': {
      const ggDim = params.dim ?? inputShape?.[inputShape.length - 1] ?? 512;
      return `GEGLU(dim=${ggDim}, hidden_dim=${params.hiddenDim || 2048})`;
    }
    case 'globalMaxPool2d':
      return `nn.AdaptiveMaxPool2d((1, 1))`;
    case 'maxpool3d':
      return `nn.MaxPool3d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride ?? params.kernelSize, 2)})`;
    case 'avgpool3d':
      return `nn.AvgPool3d(kernel_size=${pyDim(params.kernelSize, 2)}, stride=${pyDim(params.stride ?? params.kernelSize, 2)})`;
    case 'dilatedConv2d': {
      const dcIn = params.inChannels ?? inputShape?.[0] ?? 3;
      return `nn.Conv2d(${dcIn}, ${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 3)}, stride=${params.stride || 1}, padding=${params.padding ?? 2}, dilation=${params.dilation ?? 2})`;
    }
    case 'bidirectionalGRU': {
      // bidirectionalLSTM had a case and this did not, so a BiGRU exported as
      // a passthrough and the file's hidden width was the input's.
      let biGruInput: string | number = resolveSequenceInputSize(comp, inputShape, compMap);
      if (params.inputSize !== undefined) biGruInput = params.inputSize;
      return `nn.GRU(${biGruInput}, ${params.hiddenSize || 128}, num_layers=${params.numLayers || 1}, batch_first=True, bidirectional=True)`;
    }
    case 'depthwiseConv1d': {
      const dwIn = params.inChannels ?? inputShape?.[inputShape.length - 2] ?? 1;
      return `nn.Conv1d(${dwIn}, ${dwIn}, kernel_size=${pyDim(params.kernelSize, 3)}, groups=${dwIn}, padding=${params.padding ?? 0})`;
    }
    // torch_geometric class names, the same convention gcn / gat / graphSAGE
    // already use: the graph layers name the library's module rather than
    // inlining an implementation.
    case 'gin':
      return `GINConv(nn.Sequential(nn.Linear(${params.inFeatures ?? inputShape?.[inputShape.length - 1] ?? 64}, ${params.outFeatures || 64}), nn.ReLU(), nn.Linear(${params.outFeatures || 64}, ${params.outFeatures || 64})))`;
    case 'edgeConv':
      return `EdgeConv(nn.Sequential(nn.Linear(${2 * Number(params.inFeatures ?? inputShape?.[inputShape.length - 1] ?? 64)}, ${params.outFeatures || 64}), nn.ReLU()))`;
    case 'glu':
    case 'interpolate':
    case 'unsqueeze':
    case 'pad':
    case 'stack':
      return null;  // functional — emitted in the forward pass
    // ── Multimodal ────────────────────────────────────────────────────────────────
    case 'fusion': {
      const fusIn = params.fusionDim ?? (inputShape?.[inputShape.length - 1] ?? 'in_dim');
      const fusOut = params.outputDim || 256;
      return `nn.Linear(${fusIn}, ${fusOut})`;
    }
    case 'projection': {
      const prjIn = params.inDim ?? (inputShape?.[inputShape.length - 1] ?? 'in_dim');
      return `nn.Linear(${prjIn}, ${params.outDim || 512})`;
    }
    // ── Audio ────────────────────────────────────────────────────────────────────
    case 'audioConv': {
      // Same literal-fallback bug as patchEmbed's `3`: the registry reads the
      // channel count off the shape (conv1dOutputShape) and this did not, so
      // Whisper's 80 mel bins exported as a 1-channel conv.
      const acInC = params.inChannels ?? inputShape?.[inputShape.length - 2] ?? 1;
      const acOutC = params.outChannels || 32;
      const acK = pyDim(params.kernelSize, 3);
      return `nn.Conv1d(${acInC}, ${acOutC}, kernel_size=${acK}, stride=${params.stride || 1}, padding=${params.padding || 0})`;
    }
    case 'melSpectrogram':
      return null;  // torchaudio.transforms.MelSpectrogram — not an nn.Module inline
    case 'mfcc':
      return null;  // torchaudio.transforms.MFCC
    case 'stft':
      return null;  // torch.stft — functional
    // Element-wise activations emitted functionally in the forward pass
    // (F.relu / torch.sigmoid / torch.tanh) — there is no nn.Module to declare
    // in __init__, so returning null here is correct, not a gap. Listed
    // explicitly so they don't trip the "No layer code" warning below.
    case 'relu':
    case 'sigmoid':
    case 'tanh':
      return null;
    default:
      console.warn(`[codeGenerator] No layer code for component type: "${comp.type}". Generated code may be incomplete.`);
      return null;
  }
}

function generateForwardCode(
  comp: MLComponent,
  layerName: string,
  _model: ModelArchitecture,
  componentVars: Map<string, string>,
  connToFrom: Map<string, string>,
  connToFroms?: Map<string, string[]>,
): string | null {
  const { type, inputs } = comp;

  // Get input variable(s) for this component.
  // A merge layer needs EVERY parent. When the graph carries its topology in
  // `connections` only (`comp.inputs` empty, which is most of them), the
  // single-valued `connToFrom` hands back one parent and `torch.cat([a])`
  // quietly becomes a pass-through. `connToFroms` keeps the whole list.
  const getInputVars = (): string[] => {
    if (inputs.length === 0) {
      const fromIds = connToFroms?.get(comp.id);
      if (fromIds?.length) return fromIds.map(id => componentVars.get(id) ?? 'x');
      const fromId = connToFrom.get(comp.id);
      if (fromId) return [componentVars.get(fromId) ?? 'x'];
      return ['x'];
    }
    return inputs.map(inputId => componentVars.get(inputId) || 'x').filter(Boolean);
  };
  
  const inputVars = getInputVars();
  const primaryVar = inputVars[0] || 'x';

  switch (type) {
    case 'linear':
    case 'conv2d':
    case 'conv1d':
    case 'conv3d':
    case 'depthwiseConv2d':
    case 'separableConv2d':
    case 'transposeConv2d':
    case 'maxpool2d':
    case 'avgpool2d':
    case 'maxpool1d':
    case 'avgpool1d':
    case 'dropout':
    case 'batchNorm':
    case 'pixelShuffle':
    case 'rmsNorm':
      return `self.${layerName}(${primaryVar})`;
    case 'relu':
      return `F.relu(${primaryVar})`;
    case 'elu':
      return `F.elu(${primaryVar})`;
    case 'prelu':
      return `self.${layerName}(${primaryVar})`;
    case 'sigmoid':
      return `torch.sigmoid(${primaryVar})`;
    case 'tanh':
      return `torch.tanh(${primaryVar})`;
    case 'flatten':
      return `torch.flatten(${primaryVar}, 1)`;
    case 'reshape': {
      const rshape: number[] = Array.isArray(comp.params.shape) ? comp.params.shape : [comp.params.shape ?? 512];
      // Rebuilding around `size(0)` assumes the declared shape is batchless.
      // LLaVA's vision branch reshapes to `[1, 576, 4096]` precisely to grow
      // the phantom batch its text branch already has (rule 1), so prepending
      // another made it rank 4 against a rank-3 text branch.
      const rsIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      const declaresItsOwnBatch = rshape[0] === 1 && rsIn != null && rshape.length === rsIn.length + 1;
      const dims = declaresItsOwnBatch ? rshape.slice(1) : rshape;
      return `${primaryVar}.reshape(${primaryVar}.size(0), ${dims.join(', ')})`;
    }
    // The three below had no forward code at all: the exporter printed
    // "No layer code for component type" and passed the tensor through
    // unchanged, so a graph that transposed before pooling exported as a graph
    // that did neither, and the shapes the app showed stopped describing the
    // file it handed you.
    case 'permute': {
      // Graph dims are batchless; the runtime tensor carries a batch axis, so
      // each declared axis shifts by one and dim 0 stays put (same convention
      // as `reshape` above, which rebuilds around `size(0)`). Some templates
      // instead write the runtime axes directly (`[0, 2, 1]`), which the
      // registry now normalises the same way; pass those through untouched.
      const dims: number[] = Array.isArray(comp.params.dims) ? comp.params.dims : [1, 0];
      const pmIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      const alreadyBatched = pmIn != null && dims.length === pmIn.length + 1 && dims[0] === 0;
      const runtime = alreadyBatched ? dims : [0, ...dims.map((d) => d + 1)];
      return `${primaryVar}.permute(${runtime.join(', ')})`;
    }
    case 'globalAvgPool1d':
      return `${primaryVar}.mean(dim=-1)`;
    case 'mean':
      return inputVars.length >= 2
        ? `torch.stack([${inputVars.join(', ')}]).mean(dim=0)`
        : `${primaryVar}.mean(dim=-1)`;
    case 'embedding':
    case 'embeddingBag':
    case 'layerNorm':
    case 'gelu':
    case 'swish':
    case 'leakyRelu':
    case 'softmax':
    case 'upsample':
    case 'instanceNorm':
    case 'groupNorm':
      return `self.${layerName}(${primaryVar})`;
    case 'globalAvgPool2d':
      // AdaptiveAvgPool2d(1) → [B,C,1,1]; flatten to [B,C] for downstream Linear
      return `self.${layerName}(${primaryVar}).flatten(1)`;
    case 'adaptiveAvgPool2d':
    case 'adaptiveMaxPool2d': {
      const outSize = comp.params?.outputSize ?? 1;
      const needsFlatten = outSize === 1 || (Array.isArray(outSize) && outSize.every((s: number) => s === 1));
      return `self.${layerName}(${primaryVar})${needsFlatten ? '.flatten(1)' : ''}`;
    }
    case 'windowAttention':
    case 'causalAttention':
    case 'localAttention':
    case 'linearAttention':
      return `self.${layerName}(${primaryVar}, ${primaryVar}, ${primaryVar})[0]`;
    case 'mamba':
      return `self.${layerName}(${primaryVar})`;
    case 'learnedPositionalEmbedding':
      // Add a learned position vector per token index.
      return `${primaryVar} + self.${layerName}(torch.arange(${primaryVar}.size(1), device=${primaryVar}.device))`;
    case 'groupedQueryAttention': {
      const gH   = comp.params.numHeads   || 32;
      const gHkv = comp.params.numKVHeads || 8;
      const gD   = comp.params.embedDim   || 4096;
      const ghD  = Math.floor(gD / gH);
      const rep  = Math.floor(gH / gHkv);
      const lm   = `self.${layerName}`;
      return `${lm}['o_proj'](F.scaled_dot_product_attention(
            ${lm}['q_proj'](${primaryVar}).view(${primaryVar}.size(0),-1,${gH},${ghD}).transpose(1,2),
            ${lm}['k_proj'](${primaryVar}).view(${primaryVar}.size(0),-1,${gHkv},${ghD}).transpose(1,2).repeat_interleave(${rep},dim=1),
            ${lm}['v_proj'](${primaryVar}).view(${primaryVar}.size(0),-1,${gHkv},${ghD}).transpose(1,2).repeat_interleave(${rep},dim=1),
            is_causal=True,
        ).transpose(1,2).reshape(${primaryVar}.size(0),-1,${gD}))`;
    }
    case 'mla': {
      const mD  = comp.params.embedDim  || 4096;
      const mH  = comp.params.numHeads  || 32;
      const mhD = Math.floor(mD / mH);
      const lm  = `self.${layerName}`;
      // kv_down(x) is THE cached tensor at inference — K and V are both
      // reconstructed from it, which is the entire point of MLA.
      return `${lm}['o_proj'](F.scaled_dot_product_attention(
            ${lm}['q_proj'](${primaryVar}).view(${primaryVar}.size(0),-1,${mH},${mhD}).transpose(1,2),
            ${lm}['k_up'](${lm}['kv_down'](${primaryVar})).view(${primaryVar}.size(0),-1,${mH},${mhD}).transpose(1,2),
            ${lm}['v_up'](${lm}['kv_down'](${primaryVar})).view(${primaryVar}.size(0),-1,${mH},${mhD}).transpose(1,2),
            is_causal=True,
        ).transpose(1,2).reshape(${primaryVar}.size(0),-1,${mD}))  # cache kv_down(x), not K/V`;
    }
    case 'sharedExpertMoE':
      return `self.${layerName}(${primaryVar})`;
    case 'targetAttention': {
      // Two parents: the candidate is the query, the behaviour sequence is the
      // key/value. With one parent wired there is nothing to attend against,
      // so the sequence plays both roles.
      const taKeys = inputVars.length >= 2 ? inputVars[1] : primaryVar;
      return `self.${layerName}(${primaryVar}, ${taKeys})`;
    }
    case 'behaviorRetrieval': {
      const brTgt = inputVars.length >= 2 ? `, ${inputVars[1]}` : '';
      return `self.${layerName}(${primaryVar}${brTgt})`;
    }
    case 'multiInterest':
    case 'hstuBlock':
    case 'causalConv3d':
    case 'rssm':
    case 'latentActionModel':
    case 'jepaPredictor':
    case 'emaTarget':
      return `self.${layerName}(${primaryVar})`;
    case 'lmHead':
    case 'residualVQ':
    case 'timeEmbedding':
    case 'patchMerger':
    case 'contrastiveHead':
    case 'matryoshkaHead':
      return `self.${layerName}(${primaryVar})`;
    case 'lateInteraction': {
      // Two parents: the query tower and the document tower. With one wired,
      // the query scores against itself, which is the self-similarity case.
      const liDoc = inputVars.length >= 2 ? `, ${inputVars[1]}` : '';
      return `self.${layerName}(${primaryVar}${liDoc})`;
    }
    case 'attentionPool':
    case 'perceiverLatent':
    case 'vaeBottleneck':
    case 'geglu':
    case 'maxpool3d':
    case 'avgpool3d':
    case 'dilatedConv2d':
      return `self.${layerName}(${primaryVar})`;
    case 'globalMaxPool2d':
      return `self.${layerName}(${primaryVar}).flatten(1)`;
    case 'bidirectionalGRU':
      return comp.params?.returnSequences === false
        ? `self.${layerName}(${primaryVar})[0][:, -1, :]`
        : `self.${layerName}(${primaryVar})[0]`;
    case 'depthwiseConv1d':
    case 'gin':
    case 'edgeConv':
      return `self.${layerName}(${primaryVar})`;
    case 'glu':
      return `F.glu(${primaryVar}, dim=-1)`;
    case 'interpolate': {
      const mode = String(comp.params?.mode ?? 'nearest');
      const align = mode === 'nearest' ? '' : ', align_corners=False';
      return comp.params?.size !== undefined
        ? `F.interpolate(${primaryVar}, size=${Array.isArray(comp.params.size) ? `(${comp.params.size.join(', ')})` : comp.params.size}, mode="${mode}"${align})`
        : `F.interpolate(${primaryVar}, scale_factor=${Number(comp.params?.scaleFactor) || 2}, mode="${mode}"${align})`;
    }
    case 'unsqueeze': {
      // Batch-axis hazard again (see concatenate): a non-negative graph axis
      // shifts by one at runtime, so count from the end instead.
      const uqIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      const uqDeclared = comp.params?.dim !== undefined ? Number(comp.params.dim) : -1;
      const uqDim = uqDeclared >= 0 && uqIn ? uqDeclared - (uqIn.length + 1) : uqDeclared;
      return `${primaryVar}.unsqueeze(${uqDim})`;
    }
    case 'pad': {
      const padding = Array.isArray(comp.params?.padding) ? comp.params.padding : [0, 0, 0, 0];
      return `F.pad(${primaryVar}, (${padding.map((x: unknown) => Number(x) || 0).join(', ')}))`;
    }
    case 'stack': {
      const stIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      const stDeclared = comp.params?.dim !== undefined ? Number(comp.params.dim) : 0;
      const stDim = stDeclared >= 0 && stIn ? stDeclared - (stIn.length + 1) : stDeclared;
      return inputVars.length >= 2
        ? `torch.stack([${inputVars.join(', ')}], dim=${stDim})`
        : `${primaryVar}.unsqueeze(${stDim})`;
    }
    case 'ditBlock': {
      // Second parent is the conditioning vector (timestep / class), the same
      // wiring dit-xl2 uses for its adaLN projection.
      const dbCond = inputVars.length >= 2 ? `, ${inputVars[1]}` : '';
      return `self.${layerName}(${primaryVar}${dbCond})`;
    }
    case 'tubeletEmbed':
      return `self.${layerName}(${primaryVar}).flatten(2).transpose(1, 2)  # [B, num_tubelets, embed_dim]`;
    case 'topK': {
      // Same batch-axis hazard as concatenate: a non-negative graph axis shifts
      // by one at runtime, so convert it to an axis counted from the end.
      const tkIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      const tkDeclared = comp.params?.dim !== undefined ? Number(comp.params.dim) : -1;
      const tkDim = tkDeclared >= 0 && tkIn ? tkDeclared - tkIn.length : tkDeclared;
      return `torch.topk(${primaryVar}, k=${comp.params?.k ?? 2}, dim=${tkDim}).values`;
    }
    case 'swiglu':
      return `self.${layerName}['down_proj'](F.silu(self.${layerName}['gate_proj'](${primaryVar})) * self.${layerName}['up_proj'](${primaryVar}))`;
    case 'patchEmbed':
      if (comp.params?.clsToken && Math.floor(Number(comp.params?.registerTokens) || 0) > 0) {
        return `torch.cat([self.${layerName}['cls'].weight.unsqueeze(0).expand(${primaryVar}.size(0), -1, -1), self.${layerName}['reg'].weight.unsqueeze(0).expand(${primaryVar}.size(0), -1, -1), self.${layerName}['proj'](${primaryVar}).flatten(2).transpose(1, 2)], dim=1)  # [B, 1 + registers + num_patches, embed_dim]`;
      }
      if (comp.params?.clsToken) {
        return `torch.cat([self.${layerName}['cls'].weight.unsqueeze(0).expand(${primaryVar}.size(0), -1, -1), self.${layerName}['proj'](${primaryVar}).flatten(2).transpose(1, 2)], dim=1)  # [B, 1 + num_patches, embed_dim]`;
      }
      return `self.${layerName}(${primaryVar}).flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]`;
    case 'seBlock':
      return `${primaryVar} * self.${layerName}(${primaryVar}).view(${primaryVar}.size(0), -1, 1, 1)`;
    case 'moeLayer':
      return `self._moe_forward(self.${layerName}, ${primaryVar}, top_k=${comp.params?.topK ?? 2})`;
    case 'alibi':
    case 'dropPath':
    case 'layerScale':
      return `${primaryVar}  # ${comp.type} applied externally`;
    case 'lstm':
    case 'gru':
    case 'rnn':
    case 'bidirectionalLSTM':
      // Returns tuple (output, hidden) — take only output. `returnSequences:
      // false` means the layer hands on the last step, which is what the Keras
      // exporter emits and what the graph's shape says; without the slice the
      // two exports of one design disagreed about the rank of the tensor.
      return comp.params?.returnSequences === false
        ? `self.${layerName}(${primaryVar})[0][:, -1, :]`
        : `self.${layerName}(${primaryVar})[0]`;
    case 'multiHeadAttention':
      // Multi-head attention: query, key, value (usually all the same for self-attention)
      return `self.${layerName}(${primaryVar}, ${primaryVar}, ${primaryVar})[0]`;
    case 'transformerBlock':
      if (inputVars.length >= 2) {
        // Decoder block: (tgt, memory) — tgt is primary, memory is encoder output
        return `self.${layerName}(${inputVars[0]}, ${inputVars[1]})`;
      }
      return `self.${layerName}(${primaryVar})`;
    case 'selfAttention':
    case 'attention':
    case 'crossModalAttention':
      return `self.${layerName}(${primaryVar}, ${primaryVar}, ${primaryVar})[0]`;
    case 'crossAttention': {
      // Query from the primary input; key/value from the secondary parent
      // (same two-parent pattern the decoder transformerBlock uses). Falls
      // back to self-attention when only one parent is wired.
      const kvVar = inputVars.length >= 2 ? inputVars[1] : primaryVar;
      return `self.${layerName}(${primaryVar}, ${kvVar}, ${kvVar})[0]`;
    }
    case 'feedForward':
      return `self.${layerName}(${primaryVar})`;
    case 'add':
      // Add operation with multiple inputs
      if (inputVars.length === 1) {
        return `${primaryVar}`; // Single input, just pass through
      } else if (inputVars.length === 2) {
        return `${inputVars[0]} + ${inputVars[1]}`;
      } else {
        // Multiple inputs: add them sequentially
        return inputVars.join(' + ');
      }
    case 'matmul': {
      // `a @ b`. With one parent there is nothing to multiply against, so pass
      // through rather than emit a call that cannot be written.
      if (inputVars.length < 2) return `${primaryVar}`;
      // A batchless rank-1 pair is a dot product, and torch.matmul stops being
      // able to express it once the exporter prepends the batch axis: two [D]
      // vectors become [B, D] @ [B, D], which has no inner dimension to
      // contract. CLIP's image-text similarity is exactly this shape.
      const mmIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
      if (mmIn && mmIn.length === 1) {
        return `(${inputVars[0]} * ${inputVars[1]}).sum(dim=-1, keepdim=True)`;
      }
      return `torch.matmul(${inputVars[0]}, ${inputVars[1]})`;
    }
    case 'multiply':
      // Multiply operation with multiple inputs
      if (inputVars.length === 1) {
        return `${primaryVar}`;
      } else if (inputVars.length === 2) {
        return `${inputVars[0]} * ${inputVars[1]}`;
      } else {
        // Multiple inputs: multiply sequentially
        return inputVars.join(' * ');
      }
    case 'concatenate':
      // Concatenate operation
      if (inputVars.length === 1) {
        return `${primaryVar}`;
      } else {
        // Concatenate along the last dimension by default. A non-negative
        // graph axis is ambiguous at runtime: most tensors gain a batch axis,
        // but a token-major `[1, L, D]` already carries one (rule 1), so
        // `dim: 0` on BST needed the shift and `dim: 1` on LLaVA did not.
        // Counting from the END is invariant to both, so convert.
        const declared = comp.params?.dim !== undefined ? Number(comp.params.dim) : -1;
        const catIn = getInputShape(comp, _model, new Map(_model.components.map((c) => [c.id, c])), connToFrom);
        const dim = declared >= 0 && catIn ? declared - catIn.length : declared;
        return `torch.cat([${inputVars.join(', ')}], dim=${dim})`;
      }
    case 'dqnHead':
    case 'actorHead':
    case 'criticHead':
    case 'policyNetwork':
    case 'valueNetwork':
    case 'fusion':
    case 'projection':
    case 'tabnet':
    case 'audioConv':
      return `self.${layerName}(${primaryVar})`;
    case 'graphConv':
    case 'gcn':
    case 'graphAttention':
    case 'gat':
    case 'graphSAGE':
      // torch_geometric convolutions take the edge list alongside the features,
      // which is why forward() grows an `edge_index` parameter when one is
      // present. Previously nothing assigned `self.<name>` at all and the export
      // raised AttributeError before it reached the edge list.
      return `self.${layerName}(${primaryVar}, edge_index)`;
    case 'featureInteraction':
      // This was a pass-through with a comment telling the reader to implement
      // it, so DLRM's Top MLP received the 64-wide dense vector where it
      // declares 415 and the exported model raised on its first matmul.
      return inputVars.length >= 2
        ? `self._dlrm_interact(${inputVars[0]}, ${inputVars[1]})`
        : `${primaryVar}  # feature interaction needs a dense and an embedding parent`;
    case 'melSpectrogram':
      return `torchaudio.transforms.MelSpectrogram(sample_rate=${comp.params.sampleRate || 16000}, n_mels=${comp.params.nMels || 80})(${primaryVar})`;
    case 'mfcc':
      return `torchaudio.transforms.MFCC(sample_rate=${comp.params.sampleRate || 16000}, n_mfcc=${comp.params.nMfcc || 40})(${primaryVar})`;
    case 'stft':
      return `torch.stft(${primaryVar}, n_fft=${comp.params.nFft || 512}, return_complex=True).abs()`;
    default:
      return null;
  }
}

export function generateKerasCode(model: ModelArchitecture): string {
  const components = model.components;
  if (components.length === 0) {
    return '# No components in model';
  }

  const compMap: Map<string, MLComponent> = new Map(components.map(c => [c.id, c]));
  const connToFrom: Map<string, string> = new Map(model.connections.map(c => [c.to, c.from]));

  // ── Group layer preparation (mirrors PyTorch path) ────────────────────────
  interface KerasGroupInfo {
    group: ComponentGroup;
    className: string;
    memberSet: Set<string>;
    entryId: string;
    exitId: string;
    classCode: string;
  }
  const eligibleGroups = (model.groups ?? []).filter(g => {
    const nonIO = g.componentIds.filter(id => {
      const c = compMap.get(id);
      return c && c.type !== 'input' && c.type !== 'output';
    });
    return nonIO.length >= 2;
  });

  const kerasTopo = topologicalSort(components, model);
  const kerasGroupInfos: KerasGroupInfo[] = [];
  const compToKerasGroup = new Map<string, KerasGroupInfo>();

  for (const group of eligibleGroups) {
    const memberSet = new Set(group.componentIds);
    const clsName = groupClassName(group.name) + 'Layer';
    let entryId = '';
    let exitId = '';
    for (const comp of kerasTopo) {
      if (!memberSet.has(comp.id)) continue;
      if (!entryId) entryId = comp.id;
      exitId = comp.id;
    }
    if (!entryId || !exitId) continue;
    const { classCode } = generateKerasGroupLayer(group, model, compMap, connToFrom);
    const info: KerasGroupInfo = { group, className: clsName, memberSet, entryId, exitId, classCode };
    kerasGroupInfos.push(info);
    for (const id of group.componentIds) compToKerasGroup.set(id, info);
  }

  let code = '# Architecture designed with Neurarch: https://neurarch.com\n';
  code += '# TensorFlow/Keras requires Python 3.8+ and tensorflow>=2.10\n';
  code += '# Install: pip install tensorflow\n';
  code += '# NOTE: Keras uses channels_last by default (N, H, W, C).\n';
  code += '#       Conv2D input shapes below use (H, W, C), different from PyTorch (C, H, W).\n';
  code += 'import tensorflow as tf\n\n';

  // ── Group custom layer class definitions ─────────────────────────────────
  for (const info of kerasGroupInfos) {
    code += info.classCode;
  }

  const modelVarName = (
    model.name
      .replace(/\s+/g, '_')
      .replace(/-/g, '_')
      .replace(/[^a-zA-Z0-9_]/g, '')
      .replace(/^([0-9])/, '_$1')
      .toLowerCase() || 'model'
  );

  const sortedComponents = kerasTopo;
  const componentVars = new Map<string, string>();
  let outputVarName = 'x';
  let hasInput = false;

  for (const comp of sortedComponents) {
    if (comp.type === 'input') {
      const shape = comp.params.shape;
      let inputShape: number[] = Array.isArray(shape) ? shape : [28, 28, 1];
      // Convert PyTorch channels-first [C,H,W] → Keras channels-last [H,W,C]
      if (inputShape.length === 3) inputShape = [inputShape[1], inputShape[2], inputShape[0]];
      code += `inputs = tf.keras.Input(shape=(${inputShape.join(', ')},))  # (H, W, C) channels-last\n`;
      code += 'x = inputs\n';
      componentVars.set(comp.id, 'x');
      hasInput = true;
      continue;
    }

    if (comp.type === 'output') {
      outputVarName = componentVars.get(comp.inputs[0] || '') || 'x';
      continue;
    }

    // ── Group member handling ──────────────────────────────────────────────
    const groupInfo = compToKerasGroup.get(comp.id);
    if (groupInfo) {
      if (comp.id === groupInfo.entryId) {
        const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
        const inputVar = prevId ? (componentVars.get(prevId) ?? 'x') : 'x';
        const varName = `${groupInfo.group.name
          .toLowerCase()
          .replace(/[\s\-]+/g, '_')
          .replace(/[^a-z0-9_]/g, '') || 'group'}_out`;
        code += `${varName} = ${groupInfo.className}()(${inputVar})  # ${groupInfo.group.name}\n`;
        outputVarName = varName;
        for (const mid of groupInfo.group.componentIds) componentVars.set(mid, varName);
      }
      continue;
    }

    const inputVars =
      comp.inputs.length > 0
        ? comp.inputs.map(id => componentVars.get(id) || 'x')
        : (() => {
            const fromId = connToFrom.get(comp.id);
            return [fromId ? (componentVars.get(fromId) ?? 'x') : 'x'];
          })();

    const layerExpr = generateKerasLayerExpression(comp, inputVars);
    if (layerExpr) {
      const baseName = comp.type
        .replace(/([A-Z])/g, '_$1')
        .toLowerCase()
        .replace(/^_/, '');
      const idSuffix = comp.id.slice(-6).replace(/[^a-z0-9]/gi, '_');
      const varName = `${baseName}_${idSuffix}`;
      componentVars.set(comp.id, varName);
      code += `${varName} = ${layerExpr}\n`;
      outputVarName = varName;
    } else {
      // Pass-through for unrecognised types
      const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
      const passthroughVar = prevId ? (componentVars.get(prevId) ?? 'x') : 'x';
      componentVars.set(comp.id, passthroughVar);
      if (comp.type === 'positionalEncoding') {
        const prevComp = prevId ? compMap.get(prevId) : null;
        if (prevComp?.type === 'conv2d') {
          // ViT: reshape [B, H/P, W/P, embed_dim] → [B, num_patches, embed_dim] (channels-last)
          code += `# Reshape patches: tf.reshape(${passthroughVar}, [tf.shape(${passthroughVar})[0], -1, ${passthroughVar}.shape[-1]])\n`;
          code += `# positionalEncoding: add learned or sinusoidal PE here\n`;
        } else {
          code += `# positionalEncoding: add positional encoding externally\n`;
        }
      } else if (comp.type === 'rope') {
        code += `# rope: RoPE applied inside attention (no separate layer needed)\n`;
      }
    }
  }

  code += '\n';
  if (hasInput) {
    code += `${modelVarName} = tf.keras.Model(inputs=inputs, outputs=${outputVarName})\n`;
    code += `${modelVarName}.summary()\n`;
  } else {
    code += `# No Input layer found: add an Input component to the canvas\n`;
  }

  return code;
}

/**
 * Generate a standalone tf.keras.Layer subclass for a group.
 * Returns { classCode, className }.
 */
function generateKerasGroupLayer(
  group: ComponentGroup,
  model: ModelArchitecture,
  _compMap: Map<string, MLComponent>,
  connToFrom: Map<string, string>,
): { classCode: string; className: string } {
  const memberSet = new Set(group.componentIds);
  const members = model.components.filter(c => memberSet.has(c.id));
  const clsName = groupClassName(group.name) + 'Layer';

  const memberTopo = topologicalSort(members, {
    ...model,
    components: members,
    connections: model.connections.filter(c => memberSet.has(c.from) && memberSet.has(c.to)),
    groups: [],
  });

  let code = `class ${clsName}(tf.keras.Layer):\n`;
  code += `    """${group.name}: auto-generated Keras layer"""\n`;
  code += `    def __init__(self, **kwargs):\n`;
  code += `        super().__init__(**kwargs)\n`;

  // Build sub-layers as instance attributes
  const layerCounter: Record<string, number> = {};
  const memberLayerNames: Record<string, string> = {};
  for (const comp of memberTopo) {
    if (comp.type === 'input' || comp.type === 'output' || comp.type === 'stickyNote') continue;
    const baseName = comp.type;
    const cnt = (layerCounter[baseName] || 0) + 1;
    layerCounter[baseName] = cnt;
    const layerName = `${baseName}_${cnt}`;
    memberLayerNames[comp.id] = layerName;
    // Generate a Keras layer expression using a placeholder var, then extract the layer part
    // e.g. tf.keras.layers.Dense(128)(x)  → self.dense_1 = tf.keras.layers.Dense(128)
    const expr = generateKerasLayerExpression(comp, ['__INPUT__']);
    if (expr) {
      const layerPart = expr.replace(/\(__INPUT__\)$/, '');
      code += `        self.${layerName} = ${layerPart}\n`;
    }
  }

  code += '\n    def call(self, x):\n';
  const memberVars = new Map<string, string>();

  for (const comp of memberTopo) {
    if (comp.type === 'input') { memberVars.set(comp.id, 'x'); continue; }
    if (comp.type === 'output') {
      const last = comp.inputs[0] ? (memberVars.get(comp.inputs[0]) ?? 'x') : 'x';
      code += `        return ${last}\n`;
      continue;
    }
    const layerName = memberLayerNames[comp.id];
    if (!layerName) {
      const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
      memberVars.set(comp.id, prevId ? (memberVars.get(prevId) ?? 'x') : 'x');
      continue;
    }
    const prevId = comp.inputs[0] ?? connToFrom.get(comp.id);
    const inputVar = prevId ? (memberVars.get(prevId) ?? 'x') : 'x';
    const varName = `${comp.type.replace(/([A-Z])/g, '_$1').toLowerCase().replace(/^_/, '')}_${comp.id.slice(-4)}`;
    memberVars.set(comp.id, varName);
    code += `        ${varName} = self.${layerName}(${inputVar})\n`;
  }

  if (!memberTopo.some(c => c.type === 'output')) {
    const lastVar = Array.from(memberVars.values()).pop() ?? 'x';
    code += `        return ${lastVar}\n`;
  }

  code += '\n';
  return { classCode: code, className: clsName };
}

function generateKerasLayerExpression(
  comp: MLComponent,
  inputVars: string[]
): string | null {
  const { type, params } = comp;
  const primaryVar = inputVars[0] || 'x';

  const kerasPadding = (padding: number) => (padding > 0 ? "'same'" : "'valid'");

  switch (type) {
    case 'linear':
      return `tf.keras.layers.Dense(${params.outFeatures})(${primaryVar})`;
    case 'conv2d':
      return `tf.keras.layers.Conv2D(${params.outChannels}, kernel_size=${pyDim(params.kernelSize, 3)}, strides=${pyDim(params.stride, 1)}, padding=${kerasPadding(params.padding || 0)})(${primaryVar})`;
    case 'conv1d':
      return `tf.keras.layers.Conv1D(${params.outChannels}, kernel_size=${pyDim(params.kernelSize, 3)}, strides=${pyDim(params.stride, 1)}, padding=${kerasPadding(params.padding || 0)})(${primaryVar})`;
    case 'conv3d':
      return `tf.keras.layers.Conv3D(${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 3)}, strides=${pyDim(params.stride, 1)}, padding=${kerasPadding(params.padding || 0)})(${primaryVar})`;
    case 'depthwiseConv2d':
      return `tf.keras.layers.DepthwiseConv2D(kernel_size=${pyDim(params.kernelSize, 3)}, depth_multiplier=${params.depthMultiplier || 1}, padding='same')(${primaryVar})`;
    case 'separableConv2d':
      return `tf.keras.layers.SeparableConv2D(${params.outChannels || 'filters'}, kernel_size=${pyDim(params.kernelSize, 3)}, padding=${kerasPadding(params.padding || 0)})(${primaryVar})`;
    case 'transposeConv2d':
      return `tf.keras.layers.Conv2DTranspose(${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 2)}, strides=${pyDim(params.stride, 2)}, padding=${kerasPadding(params.padding || 0)})(${primaryVar})`;
    case 'maxpool2d':
      return `tf.keras.layers.MaxPooling2D(pool_size=${params.kernelSize}, strides=${params.stride || params.kernelSize}, padding='${params.padding ? 'same' : 'valid'}')(${primaryVar})`;
    case 'avgpool2d':
      return `tf.keras.layers.AveragePooling2D(pool_size=${params.kernelSize}, strides=${params.stride || params.kernelSize}, padding='${params.padding ? 'same' : 'valid'}')(${primaryVar})`;
    case 'dropout':
      return `tf.keras.layers.Dropout(${params.p || 0.5})(${primaryVar})`;
    case 'batchNorm':
      return `tf.keras.layers.BatchNormalization()(${primaryVar})`;
    case 'layerNorm':
      return `tf.keras.layers.LayerNormalization()(${primaryVar})`;
    case 'instanceNorm':
      return `tf.keras.layers.GroupNormalization(groups=-1)(${primaryVar})  # InstanceNorm`;
    case 'groupNorm':
      return `tf.keras.layers.GroupNormalization(groups=${params.numGroups || 32})(${primaryVar})`;
    case 'flatten':
      return `tf.keras.layers.Flatten()(${primaryVar})`;
    case 'relu':
      return `tf.keras.layers.ReLU()(${primaryVar})`;
    case 'leakyRelu':
      return `tf.keras.layers.LeakyReLU(alpha=${params.negativeSlope || 0.01})(${primaryVar})`;
    case 'gelu':
      return `tf.keras.layers.Activation('gelu')(${primaryVar})`;
    case 'swish':
      return `tf.keras.layers.Activation('swish')(${primaryVar})`;
    case 'sigmoid':
      return `tf.keras.layers.Activation('sigmoid')(${primaryVar})`;
    case 'tanh':
      return `tf.keras.layers.Activation('tanh')(${primaryVar})`;
    case 'softmax':
      return `tf.keras.layers.Softmax()(${primaryVar})`;
    case 'embedding':
      return `tf.keras.layers.Embedding(${params.numEmbeddings || params.vocabSize || 10000}, ${params.embeddingDim || params.embedDim || 128})(${primaryVar})`;
    case 'lstm': {
      const lstmLayer = `tf.keras.layers.LSTM(${params.hiddenSize || 128}, return_sequences=${params.returnSequences ? 'True' : 'False'})`;
      return params.bidirectional
        ? `tf.keras.layers.Bidirectional(${lstmLayer})(${primaryVar})`
        : `${lstmLayer}(${primaryVar})`;
    }
    case 'gru': {
      const gruLayer = `tf.keras.layers.GRU(${params.hiddenSize || 128}, return_sequences=${params.returnSequences ? 'True' : 'False'})`;
      return params.bidirectional
        ? `tf.keras.layers.Bidirectional(${gruLayer})(${primaryVar})`
        : `${gruLayer}(${primaryVar})`;
    }
    case 'rnn':
      return `tf.keras.layers.SimpleRNN(${params.hiddenSize || 128}, return_sequences=${params.returnSequences ? 'True' : 'False'})(${primaryVar})`;
    case 'bidirectionalLSTM':
      return `tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(${params.hiddenSize || 128}, return_sequences=${params.returnSequences ? 'True' : 'False'}))(${primaryVar})`;
    case 'multiHeadAttention': {
      const numHeads = params.numHeads || 8;
      const hiddenDim = params.hiddenDim || params.embedDim || 512;
      const keyDim = Math.max(1, Math.floor(hiddenDim / numHeads));
      return `tf.keras.layers.MultiHeadAttention(num_heads=${numHeads}, key_dim=${keyDim})(${primaryVar}, ${primaryVar})`;
    }
    case 'transformerBlock': {
      const tbNumHeads = params.numHeads || 8;
      const tbEmbedDim = params.hiddenDim || params.embedDim || 512;
      const tbKeyDim = Math.max(1, Math.floor(tbEmbedDim / tbNumHeads));
      if (inputVars.length >= 2) {
        // Decoder: cross-attention with encoder memory
        return `tf.keras.layers.MultiHeadAttention(num_heads=${tbNumHeads}, key_dim=${tbKeyDim})(${inputVars[0]}, ${inputVars[1]})`;
      }
      return `tf.keras.layers.MultiHeadAttention(num_heads=${tbNumHeads}, key_dim=${tbKeyDim})(${primaryVar}, ${primaryVar})`;
    }
    case 'selfAttention':
    case 'attention':
    case 'crossModalAttention':
    case 'causalAttention':
    case 'windowAttention':
    case 'groupedQueryAttention':
    case 'mla': {
      // Keras has no latent-attention primitive; approximate as MHA (same
      // precedent as GQA above — the PyTorch path carries the faithful module).
      const saNumHeads = params.numHeads || 8;
      const saEmbedDim = params.embedDim || 256;
      const saKeyDim = Math.max(1, Math.floor(saEmbedDim / saNumHeads));
      return `tf.keras.layers.MultiHeadAttention(num_heads=${saNumHeads}, key_dim=${saKeyDim})(${primaryVar}, ${primaryVar})`;
    }
    case 'adaptiveAvgPool2d':
    case 'adaptiveMaxPool2d': {
      const outSizeK = params.outputSize ?? 1;
      const is1x1 = outSizeK === 1 || (Array.isArray(outSizeK) && outSizeK.every((s: number) => s === 1));
      if (is1x1) {
        const poolFn = type === 'adaptiveMaxPool2d' ? 'GlobalMaxPooling2D' : 'GlobalAveragePooling2D';
        return `tf.keras.layers.${poolFn}()(${primaryVar})`;
      }
      const poolFn2 = type === 'adaptiveMaxPool2d' ? 'MaxPooling2D' : 'AveragePooling2D';
      return `tf.keras.layers.${poolFn2}(pool_size=${outSizeK})(${primaryVar})`;
    }
    case 'upsample':
      return `tf.keras.layers.UpSampling2D(size=${params.scaleFactor || 2})(${primaryVar})`;
    case 'globalAvgPool2d':
      return `tf.keras.layers.GlobalAveragePooling2D()(${primaryVar})`;
    case 'add':
      return inputVars.length >= 2
        ? `tf.keras.layers.Add()([${inputVars.join(', ')}])`
        : primaryVar;
    case 'multiply':
      return inputVars.length >= 2
        ? `tf.keras.layers.Multiply()([${inputVars.join(', ')}])`
        : primaryVar;
    case 'concatenate': {
      const axis = params?.dim !== undefined ? params.dim : -1;
      return inputVars.length >= 2
        ? `tf.keras.layers.Concatenate(axis=${axis})([${inputVars.join(', ')}])`
        : primaryVar;
    }
    case 'elu':
      return `tf.keras.layers.ELU(alpha=${params.alpha || 1.0})(${primaryVar})`;
    case 'prelu':
      return `tf.keras.layers.PReLU()(${primaryVar})`;
    case 'maxpool1d':
      return `tf.keras.layers.MaxPooling1D(pool_size=${params.kernelSize || 2}, strides=${params.stride || params.kernelSize || 2})(${primaryVar})`;
    case 'avgpool1d':
      return `tf.keras.layers.AveragePooling1D(pool_size=${params.kernelSize || 2}, strides=${params.stride || params.kernelSize || 2})(${primaryVar})`;
    case 'pixelShuffle': {
      const r = params.upscaleFactor || 2;
      return `tf.nn.depth_to_space(${primaryVar}, block_size=${r})`;
    }
    case 'rmsNorm':
      return `tf.keras.layers.LayerNormalization(center=False)(${primaryVar})  # RMSNorm approx`;
    case 'reshape': {
      const reshapeShape = params.shape ? (Array.isArray(params.shape) ? params.shape : [params.shape]) : [-1];
      return `tf.keras.layers.Reshape(${JSON.stringify(reshapeShape)})(${primaryVar})`;
    }
    case 'embeddingBag':
      return `tf.keras.layers.Embedding(${params.numEmbeddings || 10000}, ${params.embeddingDim || 64})(${primaryVar})`;
    case 'positionalEncoding':
    case 'rope':
    case 'alibi':
    case 'dropPath':
    case 'layerScale':
      return `${primaryVar}  # ${comp.type} (applied externally)`;
    case 'swiglu': {
      const swD = params.embedDim ?? params.inFeatures ?? 4096;
      const swI = params.intermediateSize ?? params.hiddenFeatures ?? Math.round(swD * 8 / 3);
      return `tf.keras.layers.Dense(${swD}, activation='swish')(${primaryVar})  # SwiGLU approx (gate×up→down, dim=${swI})`;
    }
    case 'moeLayer': {
      const moeD = params.embedDim ?? 512;
      return `tf.keras.layers.Dense(${moeD})(${primaryVar})  # MoE approx (${params.numExperts ?? 8} experts, top-${params.topK ?? 2})`;
    }
    case 'patchEmbed': {
      const peP = params.patchSize ?? 16;
      const peD = params.embedDim ?? 768;
      return `tf.keras.layers.Conv2D(${peD}, kernel_size=${peP}, strides=${peP}, use_bias=False)(${primaryVar})  # Patch embed`;
    }
    case 'seBlock': {
      const seC = params.channels ?? 64;
      const seR = Math.max(1, Math.floor(seC / (params.reductionRatio ?? 16)));
      return `(lambda x: x * tf.keras.layers.Dense(${seC}, activation='sigmoid')(tf.keras.layers.Dense(${seR}, activation='relu')(tf.keras.layers.GlobalAveragePooling2D()(x)[:, None, None, :])))(${primaryVar})`;
    }
    case 'audioConv':
      return `tf.keras.layers.Conv1D(${params.outChannels || 32}, kernel_size=${pyDim(params.kernelSize, 3)}, strides=${pyDim(params.stride, 1)}, padding='${params.padding ? 'same' : 'valid'}')(${primaryVar})`;
    case 'melSpectrogram':
    case 'mfcc':
    case 'stft':
      return `${primaryVar}  # ${comp.type}: use tf.signal or librosa for audio features`;
    case 'dqnHead':
    case 'actorHead':
    case 'criticHead':
      return `tf.keras.layers.Dense(${params.numActions || params.outputDim || 6})(${primaryVar})`;
    case 'policyNetwork':
    case 'valueNetwork': {
      const netOut = type === 'valueNetwork' ? 1 : (params.numActions || 6);
      const netH = params.hiddenSize || 256;
      return `tf.keras.Sequential([tf.keras.layers.Dense(${netH}, activation='relu'), tf.keras.layers.Dense(${netOut})])(${primaryVar})`;
    }
    case 'fusion':
    case 'projection':
      return `tf.keras.layers.Dense(${params.outDim || params.fusionDim || 256})(${primaryVar})`;
    case 'tabnet':
      return `tf.keras.layers.Dense(${params.outputDim || 64}, activation='gelu')(${primaryVar})  # Simplified TabNet`;
    case 'graphConv':
    case 'gcn':
    case 'graphAttention':
    case 'gat':
    case 'graphSAGE':
      return `${primaryVar}  # ${comp.type}: use spektral or DGL for Keras GNN layers`;
    case 'featureInteraction':
      return `${primaryVar}  # featureInteraction: implement FM/DCN manually`;
    case 'customModule': {
      const layerName = comp.name || 'CustomModule';
      const className = layerName.replace(/\s+/g, '').replace(/[^a-zA-Z0-9_]/g, '') || 'CustomModule';
      const paramStr = Object.entries(params)
        .filter(([k]) => k !== '_customLayerId')
        .map(([k, v]) => `${k}=${typeof v === 'string' ? `"${v}"` : v}`)
        .join(', ');
      return `${className}(${paramStr})`;
    }
    default:
      return null;
  }
}

function topologicalSort(components: MLComponent[], _model: ModelArchitecture): MLComponent[] {
  // Simple topological sort - assumes mostly sequential connections
  const componentMap = new Map(components.map(c => [c.id, c]));
  const visited = new Set<string>();
  const result: MLComponent[] = [];

  function visit(id: string) {
    if (visited.has(id)) return;
    visited.add(id);

    const comp = componentMap.get(id);
    if (!comp) return;

    // Visit dependencies first
    for (const inputId of comp.inputs) {
      visit(inputId);
    }

    result.push(comp);
  }

  // Start from input nodes
  const inputComponents = components.filter(c => c.type === 'input' || c.inputs.length === 0);
  for (const input of inputComponents) {
    visit(input.id);
  }

  // Add remaining components
  for (const comp of components) {
    if (!visited.has(comp.id)) {
      visit(comp.id);
    }
  }

  return result;
}

