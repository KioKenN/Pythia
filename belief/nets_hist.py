"""Flax models for the Milestone-3 history-encoder belief.

``HistBelief`` maps one observation position to the behavioral adjustment
``delta[k, z] = M*[k, z] - M0[k, z]`` (34 tile types x 4 hidden regions),
which the trainer regresses and ``model_gbm.ipf_balance`` projects back onto
the exact conservation constraints -- the identical label definition, loss
family and metric pipeline as the M2 LightGBM baseline.

Inputs (built by ``hist_tokens`` / ``features``):

* ``events`` (B, 160, 9) int16 -- observer-relative public event tokens;
* ``ev_mask`` (B, 160) -- validity (padding/truncation are masked out);
* ``X`` (B, 34, 84) float32 -- the M2 static per-tile features.

Architecture (config-driven for the ablations):

* **event embedder** -- summed per-column embeddings -> linear to ``d``,
  dropout;
* **history encoder** -- ``layers`` x pre-LN Transformer blocks (``heads``
  heads, ``ff`` feed-forward), key-padding masked, dropout throughout,
  ``nn.remat`` per block, bf16 compute / fp32 params;
* **pooling** -- masked mean pool plus one pooled token per seat (0 = self,
  1..3 = shimocha/toimen/kamicha) -> projected context added to every tile
  token (a cheap pooling fusion);
* **tile tokens** -- learned 34-type embedding (+ linear projection of the
  static features when ``use_features``);
* optional single **cross-attention** block tile-tokens -> history tokens
  (``cross_attn``);
* **head** -- per-tile MLP to 4 region adjustments; rows with ``r_k == 0``
  are masked out in the loss (the model may still emit numbers there);
* optional **next-discard auxiliary head** (``aux_weight > 0``): from the
  target actor's seat-pooled token, a 34-way folded-type softmax plus a
  tsumogiri bit -- the free behavior-pretraining labels of the dataset.

Style: linen modules, a ``deterministic`` flag instead of a global train mode,
``dtype`` for compute precision, and ``make_model`` from a config dict.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax.linen as nn
import jax
import jax.numpy as jnp

from .features import FEATURE_NAMES
from .hist_tokens import COL_RANGES, HIST_LEN, N_COLS  # noqa: F401

#: column of the observer's own hand inside the 84 static per-tile features
_OWN_CNT_I = int(FEATURE_NAMES.index("own_cnt"))

__all__ = ["HistBelief", "make_model", "DEFAULT_CONFIG"]


DEFAULT_CONFIG = dict(
    d=256, layers=4, heads=8, ff=1024, dropout=0.1,
    use_features=True, use_history=True, cross_attn=False,
    aux_weight=0.0,
    use_concepts=False, residual_dim=0,   # Milestone-4 flags (off = M3)
    use_waits=False,                      # Milestone-6 (off = M4 checkpoint)
    use_wait_prior=False,                 # M6.1: suji prior + learned residual
    use_payments=False,                   # Milestone-7 payment grid/aux heads
    n_grid=24, n_yaku=12, pay_ctx_dim=2,
    use_plans=False, n_plans=21,          # Milestone-8.6 Phase C plan head
    deterministic=False, dtype=jnp.bfloat16,
)


class _MHA(nn.Module):
    """Multi-head attention returning the context (no output projection)."""
    heads: int
    d: int
    dtype: jnp.dtype

    @nn.compact
    def __call__(self, q, kv, kv_mask=None):
        h, dh = self.heads, self.d // self.heads
        qh = nn.Dense(self.d, use_bias=False, dtype=self.dtype,
                      param_dtype=jnp.float32, name="q")(q)
        kh = nn.Dense(self.d, use_bias=False, dtype=self.dtype,
                      param_dtype=jnp.float32, name="k")(kv)
        vh = nn.Dense(self.d, use_bias=False, dtype=self.dtype,
                      param_dtype=jnp.float32, name="v")(kv)
        shape = lambda x: x.reshape(x.shape[0], x.shape[1], h, dh).transpose(
            0, 2, 1, 3)  # (B, h, T, dh)
        bias = 0.0 if kv_mask is None else \
            (1.0 - kv_mask[:, None, None, :]) * -1e9
        att = jax.nn.softmax(
            shape(qh) @ shape(kh).transpose(0, 1, 3, 2) / jnp.sqrt(dh) + bias,
            axis=-1)
        return (att @ shape(vh)).transpose(0, 2, 1, 3).reshape(
            q.shape[0], q.shape[1], self.d)


class _Block(nn.Module):
    """Pre-LN Transformer encoder block (key-padding mask on attention)."""
    heads: int
    ff: int
    dropout: float
    dtype: jnp.dtype
    det: bool = False

    @nn.compact
    def __call__(self, x, pad_mask):
        x = x + nn.Dropout(self.dropout, deterministic=self.det)(
            _MHA(self.heads, x.shape[-1], self.dtype)(
                nn.LayerNorm(dtype=jnp.float32)(x), x, pad_mask))
        y = nn.LayerNorm(dtype=jnp.float32)(x)
        y = nn.Dense(self.ff, dtype=self.dtype, param_dtype=jnp.float32)(y)
        y = nn.gelu(y)
        y = nn.Dense(x.shape[-1], dtype=self.dtype, param_dtype=jnp.float32)(y)
        return x + nn.Dropout(self.dropout, deterministic=self.det)(y)

class HistBelief(nn.Module):
    d: int = 256
    layers: int = 4
    heads: int = 8
    ff: int = 1024
    dropout: float = 0.1
    use_features: bool = True
    use_history: bool = True
    cross_attn: bool = False
    aux_weight: float = 0.0
    use_concepts: bool = False
    residual_dim: int = 0
    use_waits: bool = False
    use_wait_prior: bool = False
    use_payments: bool = False            # Milestone-7 payment heads
    n_grid: int = 24                      # payments.N_GRID (han, fu) classes
    n_yaku: int = 12                      # auxiliary yaku-card width
    pay_ctx_dim: int = 2                  # [is_dealer, is_ippatsu]
    use_plans: bool = False               # Milestone-8.6 Phase C plan head
    n_plans: int = 21                     # yaku_potential.PLAN_FAMILIES
    deterministic: bool = False
    dtype: jnp.dtype = jnp.bfloat16

    # ------------------------------------------------------------------ #
    def _embed_events(self, events, ev_mask):
        """(B, T, 9) int16 -> (B, T, d) with zeroed padding rows."""
        x = 0
        for i, n in enumerate(COL_RANGES):
            x = x + nn.Embed(n, self.d, name=f"e{i}")(
                events[..., i].astype(jnp.int32))
        x = nn.Dense(self.d, dtype=self.dtype, param_dtype=jnp.float32,
                     name="ev_proj")(x)
        x = nn.Dropout(self.dropout, deterministic=self.deterministic)(x)
        return x * ev_mask[..., None]

    @nn.compact
    def _encode_history(self, events, ev_mask):
        """(B, T, 9), (B, T) -> (pooled context (B, 5, d), tokens (B, T, d))."""
        h = self._embed_events(events, ev_mask)
        h = nn.LayerNorm(dtype=jnp.float32, name="h_ln0")(h)
        for i in range(self.layers):
            h = nn.remat(_Block)(self.heads, self.ff, self.dropout,
                                 self.dtype, self.deterministic,
                                 name=f"blk{i}")(h, ev_mask)
        h = nn.LayerNorm(dtype=jnp.float32, name="h_ln")(h)
        seats = events[..., 1]                                   # (B, T)
        glob = (h * ev_mask[..., None]).sum(1) / jnp.maximum(
            ev_mask.sum(1), 1)[:, None]
        pools = [glob]
        for s in range(1, 5):
            m = ev_mask * (seats == s).astype(jnp.float32)
            pools.append((h * m[..., None]).sum(1)
                         / jnp.maximum(m.sum(1), 1)[:, None])
        return jnp.stack(pools, axis=1), h                       # (B, 5, d)

    # ------------------------------------------------------------------ #
    def _concept_head(self, ctx):
        """Per-opponent named-concept predictions from the seat pools.

        ``ctx`` (B, 5, d): pools[1..3] are the observer-relative seats
        (+1/+2/+3) = hidden regions z = 0..2.  BCE heads emit *logits*
        (sigmoid applied only where the value feeds the bottleneck
        vector); ``suit``/``termhonor`` emit probabilities in [0, 1].
        Output keys, aligned with ``concepts.CONCEPT_NAMES``:
        cpt_tenpai (B,3), cpt_shanten (B,3,6), cpt_chiitoi, cpt_toitoi,
        cpt_toitoi_ok, cpt_suit, cpt_honitsu, cpt_chinitsu, cpt_termhonor,
        cpt_yakuhai (each (B,3)).
        """
        x = ctx[:, 1:4]                                          # (B, 3, d)
        y = nn.Dense(self.d, dtype=self.dtype, param_dtype=jnp.float32,
                     name="cpt_hid")(nn.LayerNorm(dtype=jnp.float32)(x))
        y = nn.gelu(y)

        def head(n, name):
            h = nn.Dense(n, dtype=jnp.float32, param_dtype=jnp.float32,
                         name=name)(y)
            return h if n > 1 else h[..., 0]

        return {
            "cpt_tenpai": head(1, "cpt_tenpai"),                 # logit
            "cpt_shanten": head(6, "cpt_shanten"),               # logits
            "cpt_chiitoi": head(1, "cpt_chiitoi"),               # regression
            "cpt_toitoi": head(1, "cpt_toitoi"),                 # regression
            "cpt_toitoi_ok": head(1, "cpt_toitoi_ok"),           # logit
            "cpt_suit": jax.nn.sigmoid(head(1, "cpt_suit")),     # [0,1]
            "cpt_honitsu": head(1, "cpt_honitsu"),               # logit
            "cpt_chinitsu": head(1, "cpt_chinitsu"),             # logit
            "cpt_termhonor": jax.nn.sigmoid(head(1, "cpt_termhonor")),
            "cpt_yakuhai": head(1, "cpt_yakuhai"),               # logit
        }

    @nn.compact
    def __call__(self, batch):
        det = self.deterministic
        events = batch["events"]                                 # (B, T, 9)
        ev_mask = batch["ev_mask"].astype(jnp.float32)           # (B, T)
        B = events.shape[0]

        if self.use_history:
            ctx, h = self._encode_history(events, ev_mask)
        else:
            ctx = jnp.zeros((B, 5, self.d), dtype=jnp.float32)
            h = None

        out = {}

        # named-concept heads + residual latent (Milestone 4) ------------- #
        cond = [ctx.reshape(B, -1)]
        if self.use_concepts:
            cpt = self._concept_head(ctx)
            out.update(cpt)
            # the interpretable bottleneck vector: predicted concept values
            # (probabilities/regressions), 15 numbers per opponent
            cpt_vec = jnp.concatenate(
                [cpt["cpt_tenpai"][:, :, None],
                 jax.nn.softmax(cpt["cpt_shanten"], axis=-1),
                 cpt["cpt_chiitoi"][:, :, None],
                 cpt["cpt_toitoi"][:, :, None],
                 jax.nn.sigmoid(cpt["cpt_toitoi_ok"])[:, :, None],
                 cpt["cpt_suit"][:, :, None],
                 jax.nn.sigmoid(cpt["cpt_honitsu"])[:, :, None],
                 jax.nn.sigmoid(cpt["cpt_chinitsu"])[:, :, None],
                 cpt["cpt_termhonor"][:, :, None],
                 jax.nn.sigmoid(cpt["cpt_yakuhai"])[:, :, None]],
                axis=-1)                                      # (B, 3, 15)
            # Milestone-5 concept intervention: an externally supplied
            # bottleneck vector (same layout) replaces the predicted one.
            # No parameters are involved, so existing checkpoints load
            # unchanged; the training path never passes this key.
            override = batch.get("concept_override") \
                if isinstance(batch, dict) else None
            if override is not None:
                cpt_vec = jnp.asarray(override, dtype=jnp.float32)
            cond.append(cpt_vec.reshape(B, -1))
        if self.residual_dim > 0:
            eps = nn.Dense(self.residual_dim, dtype=jnp.float32,
                           param_dtype=jnp.float32, name="eps")(ctx[:, 0])
            out["eps"] = eps                                  # (B, r)
            cond.append(eps)

        # tile tokens ---------------------------------------------------- #
        k = jnp.arange(34)
        tok = nn.Embed(34, self.d, name="ttype")(k)              # (34, d)
        if self.use_features:
            tok = tok[None] + nn.Dense(
                self.d, dtype=jnp.float32, param_dtype=jnp.float32,
                name="tfeat")(batch["X"].astype(jnp.float32))
        tok = nn.Dropout(self.dropout, deterministic=det)(tok)
        tok = tok + nn.Dense(self.d, dtype=self.dtype,
                             param_dtype=jnp.float32, name="ctx_proj")(
            jnp.concatenate(cond, axis=-1))[:, None, :]
        tok = nn.LayerNorm(dtype=jnp.float32, name="t_ln")(tok)

        # optional tile -> history cross-attention ----------------------- #
        if self.cross_attn and self.use_history:
            att = _MHA(self.heads, self.d, self.dtype)(
                nn.LayerNorm(dtype=jnp.float32)(tok), h, ev_mask)
            tok = tok + nn.Dense(self.d, dtype=self.dtype,
                                 param_dtype=jnp.float32,
                                 name="xattn_out")(att)
            tok = nn.LayerNorm(dtype=jnp.float32, name="t_ln2")(tok)

        # head ----------------------------------------------------------- #
        y = nn.Dense(self.d, dtype=self.dtype, param_dtype=jnp.float32,
                     name="head_hid")(tok)
        y = nn.gelu(y)
        delta = nn.Dense(4, dtype=jnp.float32, param_dtype=jnp.float32,
                         name="head_out")(y)                     # (B, 34, 4)
        out["delta"] = delta

        # optional Milestone-6 wait / legal-ron heads -------------------- #
        opp = ctx[:, 1:4]                                       # (B, 3, d)
        if self.use_waits:
            def _opp_logits(tag):
                q = nn.Dense(self.d, dtype=self.dtype,
                             param_dtype=jnp.float32,
                             name=f"{tag}_hid")(nn.gelu(
                                 nn.Dense(self.d, dtype=self.dtype,
                                          param_dtype=jnp.float32,
                                          name=f"{tag}_in")(
                                     nn.LayerNorm(dtype=jnp.float32,
                                                  name=f"{tag}_ln")(opp))))
                # with a suji prior the wait head must start *at* the prior, so
                # its residual output is zero-initialised (gradients still flow;
                # the model only moves away from suji as far as the data says)
                zero = (tag == "wait" and self.use_wait_prior)
                q = nn.Dense(self.d, dtype=jnp.float32,
                             param_dtype=jnp.float32, name=f"{tag}_q",
                             kernel_init=(nn.initializers.zeros if zero
                                          else nn.initializers.lecun_normal())
                             )(q)
                logits = jnp.einsum("bzd,bkd->bzk", q, tok) / jnp.sqrt(
                    jnp.float32(self.d))
                logits = logits + nn.Dense(
                    1, dtype=jnp.float32, param_dtype=jnp.float32,
                    name=f"{tag}_opp_bias",
                    kernel_init=(nn.initializers.zeros if zero
                                 else nn.initializers.lecun_normal()))(opp)
                tb = self.param(f"{tag}_tile_bias", nn.initializers.zeros,
                                (34,))
                return logits + tb[None, None, :]

            out["wait_logits"] = _opp_logits("wait")            # (B, 3, 34)
            out["ron_logits"] = _opp_logits("ron")              # (B, 3, 34)

            # M6.1: the wait head learns a *residual* on top of the classical
            # suji prior (river-derived two-sided wait distribution, already
            # normalised to 1.65 waits per hand).  This keeps the factor
            # meaningful on every cell instead of only on the training support
            # (true-tenpai hands) and makes "how much do we beat suji counting?"
            # a measurable quantity.
            if self.use_wait_prior and self.use_waits:
                prior = jnp.clip(batch["suji"].astype(jnp.float32),
                                 1e-4, 1.0 - 1e-4)                # (B, 3, 34)
                out["wait_logits"] = out["wait_logits"] + jnp.log(prior) \
                    - jnp.log1p(-prior)
                out["wait_prior"] = prior

        # optional Milestone-7 payment heads ----------------------------- #
        # The value model is a *conditional* (han, fu) grid over the cells
        # where a legal ron exists (the loss is masked on that support), built
        # from the same bilinear seat x tile form as the wait/ron heads but
        # factorised over a learned class axis:
        #
        #     logits[b,z,k,c] = <h[b,z,:] + cls[c,:], tok[b,k,:]> / sqrt(d)
        #                       + tile_bias[k,c] + opp_bias[b,z,c]
        #
        # so the head costs ~75k parameters instead of the 1.6M a
        # Dense(d * n_grid) query would.  ``pay_ctx`` = [is_dealer, is_ippatsu]
        # only; honba is a public fact applied at inference and never an input,
        # and neither is the dealer multiplier (the grid target is honba-free).
        if self.use_payments:
            tokf = tok.astype(jnp.float32)
            # pay_ctx = [is_dealer, is_ippatsu] per opponent.  Callers that do
            # not consume the grid head (the delta/concept paths, the ablation
            # and timeline utilities) may omit it: zeros are substituted, which
            # leaves every other output bit-identical.
            pc = batch.get("pay_ctx") if isinstance(batch, dict) else None
            if pc is None:
                pc = jnp.zeros((B, 3, 2), dtype=jnp.float32)
            pc = pc.astype(jnp.float32)
            h = nn.Dense(self.d, dtype=jnp.float32,
                         param_dtype=jnp.float32, name="pay_in")(
                nn.LayerNorm(dtype=jnp.float32, name="pay_ln")(opp))
            h = nn.gelu(nn.Dense(self.d, dtype=jnp.float32,
                                 param_dtype=jnp.float32,
                                 name="pay_hid")(h))
            h = h + nn.Dense(self.d, dtype=jnp.float32,
                             param_dtype=jnp.float32,
                             name="pay_ctx_proj")(pc)
            scale = jnp.sqrt(jnp.float32(self.d))

            def _tile_class_logits(tag, n_cls):
                cls = self.param(f"{tag}_cls", nn.initializers.normal(0.02),
                                 (n_cls, self.d))
                q = h[:, :, None, :] + cls[None, None, :, :]     # (B,3,C,d)
                lg = jnp.einsum("bzcd,bkd->bzkc", q, tokf) / scale
                tb = self.param(f"{tag}_tile_bias", nn.initializers.zeros,
                                (34, n_cls))
                ob = nn.Dense(n_cls, dtype=jnp.float32,
                              param_dtype=jnp.float32,
                              name=f"{tag}_opp_bias",
                              kernel_init=nn.initializers.zeros)(h)
                return lg + tb[None, None] + ob[:, :, None, :]

            out["grid_logits"] = _tile_class_logits("grid", self.n_grid)
            out["yaku_logits"] = _tile_class_logits("yaku", self.n_yaku)
            out["pay_counts"] = jax.nn.softplus(
                _tile_class_logits("cnt", 3))                    # dora/aka/ura

        # optional Milestone-8.6 Phase C plan head ----------------------- #
        # The observer's *own* hand's yaku-plan distribution: which plan
        # families are present in the winning card if this hand wins.  The
        # input is the observer's own hand (``own_cnt`` of the 84 static
        # per-tile features) plus the self seat pool; no opponent information
        # and no future event is used, so the labels are the only supervision
        # on the outcome.
        if self.use_plans:
            own = batch["X"][..., _OWN_CNT_I].astype(jnp.float32)  # (B, 34)
            h_self = nn.LayerNorm(dtype=jnp.float32, name="plan_ln")(ctx[:, 0])
            h_own = nn.Dense(self.d, dtype=jnp.float32,
                             param_dtype=jnp.float32, name="plan_own")(own)
            h = jnp.concatenate([h_self, h_own], axis=-1)
            h = nn.gelu(nn.Dense(self.d, dtype=jnp.float32,
                                 param_dtype=jnp.float32,
                                 name="plan_hid")(h))
            out["plan_logits"] = nn.Dense(
                self.n_plans, dtype=jnp.float32, param_dtype=jnp.float32,
                name="plan_out")(h)                        # (B, n_plans)

        # optional next-discard auxiliary head --------------------------- #
        if self.aux_weight > 0:
            seat = batch["target_seat"].astype(jnp.int32)        # (B,) 0..3
            seat_tok = ctx[jnp.arange(B), seat]                  # (B, d)
            y2 = nn.Dense(self.d, dtype=self.dtype,
                          param_dtype=jnp.float32, name="aux_hid")(seat_tok)
            y2 = nn.gelu(y2)
            out["aux_type"] = nn.Dense(
                34, dtype=jnp.float32, param_dtype=jnp.float32,
                name="aux_type")(y2)                             # (B, 34)
            out["aux_tg"] = nn.Dense(
                1, dtype=jnp.float32, param_dtype=jnp.float32,
                name="aux_tg")(y2)[..., 0]                       # (B,)
        return out


def make_model(cfg: dict) -> HistBelief:
    """Build a HistBelief from a config dict (unknown keys ignored)."""
    merged = dict(DEFAULT_CONFIG)
    merged.update({k: cfg[k] for k in DEFAULT_CONFIG if k in cfg})
    return HistBelief(**merged)


def config_from_json(cfg: dict) -> dict:
    """Parse a JSON config dict (dtype name -> jnp.dtype)."""
    out = dict(cfg)
    if isinstance(out.get("dtype"), str):
        out["dtype"] = getattr(jnp, out["dtype"])
    return out
