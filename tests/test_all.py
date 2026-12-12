"""stateswap unit tests.

纯 CPU 的测试（分词器 / 数据 / 算术 / 会话锁语义）总是运行；
依赖 GPU 和本地模型权重的重测试标记为 slow，CI 上自动跳过：
    pytest -m "not slow"
"""

from pathlib import Path

import pytest
import torch

from stateswap.arithmetic import add, interpolate

VOCAB = Path(__file__).resolve().parents[1] / "vendor" / "rwkv_vocab_v20230424.txt"
MODEL = Path(__file__).resolve().parents[1] / "models" / "rwkv7-0.4b-world-hf"

has_vocab = VOCAB.exists()
has_model = MODEL.exists() and (MODEL / "model.safetensors").exists()

slow = pytest.mark.slow


# ---------- tokenizer ----------

@pytest.fixture(scope="module")
def tok():
    from stateswap.tokenizer import WorldTokenizer

    return WorldTokenizer(VOCAB)


@pytest.mark.skipif(not has_vocab, reason="vocab file not present")
class TestTokenizer:
    def test_vocab_sanity(self, tok):
        # World 词表文件实际 65530 条；模型 embedding 有 65536 行（尾部留空）
        assert tok.vocab_size == 65530
        assert len(tok.id_to_bytes) == tok.vocab_size
        assert tok.vocab_size <= 65536

    def test_roundtrip_ascii(self, tok):
        assert tok.decode(tok.encode("Hello, world!")) == "Hello, world!"

    def test_roundtrip_multibyte(self, tok):
        # 多字节 CJK / emoji / 颜文字：正是流式增量解码要保护的内容
        texts = [
            "你好，世界。今天的月亮又圆又亮。",
            "喵呜~（ฅ^•ﻌ•^ฅ）小鱼干！",
            "混合 mix 123 🐱 emoji ✨",
        ]
        for t in texts:
            assert tok.decode(tok.encode(t)) == t

    def test_ids_in_range(self, tok):
        ids = tok.encode("任意一段文本 mixed with English 🚀")
        assert all(0 <= i < tok.vocab_size for i in ids)
        assert ids

    def test_unknown_byte_does_not_crash(self, tok):
        # 编码端只接受合法 utf-8；解码端对未知 id 应为空串而非崩溃
        assert tok.decode([tok.vocab_size + 5]) == ""


# ---------- data pipeline ----------

def test_build_example_masking():
    from stateswap.data import build_example
    from stateswap.tokenizer import WorldTokenizer

    tok = WorldTokenizer(VOCAB)
    ex = build_example(tok, "早上好呀", "喵呜~主人早安喵！")
    assert ex.prompt_len > 0
    assert all(lb == -100 for lb in ex.labels[: ex.prompt_len])
    supervised = ex.labels[ex.prompt_len :]
    assert supervised and all(lb != -100 for lb in supervised)
    assert ex.input_ids[ex.prompt_len :] == supervised


def test_build_example_truncation_keeps_tail():
    from stateswap.data import build_example
    from stateswap.tokenizer import WorldTokenizer

    tok = WorldTokenizer(VOCAB)
    long_out = "喵" * 900
    ex = build_example(tok, "打个招呼", long_out, ctx=128)
    assert len(ex.input_ids) <= 128


def test_build_multiturn_masks_all_assistant_spans():
    from stateswap.data import build_multiturn_example, build_prompt
    from stateswap.tokenizer import WorldTokenizer

    tok = WorldTokenizer(VOCAB)
    turns = [("早上好", "喵呜~主人早安！"), ("讲个笑话", "小鱼干走进了酒吧…喵！"), ("晚安", "好梦喵~")]
    ex = build_multiturn_example(tok, turns, ctx=1024)
    labels = ex.labels
    assert len(labels) == len(ex.input_ids)
    # 每个 Assistant 段都被监督（含结尾 \n\n），User 段全部掩码
    pos = 0
    for instruction, output in turns:
        p_len = len(tok.encode(build_prompt(instruction)))
        c_ids = tok.encode(output + "\n\n")
        assert all(lb == -100 for lb in labels[pos : pos + p_len])
        assert labels[pos + p_len : pos + p_len + len(c_ids)] == c_ids
        pos += p_len + len(c_ids)
    assert pos == len(ex.input_ids)


def test_build_multiturn_truncation_keeps_alignment():
    from stateswap.data import build_multiturn_example
    from stateswap.tokenizer import WorldTokenizer

    tok = WorldTokenizer(VOCAB)
    turns = [("你好", "喵" * 200), ("继续", "呜" * 200)]
    ex = build_multiturn_example(tok, turns, ctx=128)
    assert len(ex.input_ids) == len(ex.labels) <= 128
    # 截断后尾部仍是被监督的 Assistant 内容
    assert ex.labels[-1] != -100


def test_dataset_multiturn_chain_packing():
    from stateswap.data import S0Dataset
    from stateswap.tokenizer import WorldTokenizer

    tok = WorldTokenizer(VOCAB)
    data = [{"instruction": f"问题{i}", "output": f"回答{i}喵"} for i in range(9)]
    import json
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f, ensure_ascii=False)
        path = f.name
    ds = S0Dataset(tok, path, ctx=1024, turns=3)
    assert len(ds) == 3  # 9 对 → 3 条三轮链
    for ex in ds.examples:
        assert len(ex.input_ids) == len(ex.labels) <= 1024


# ---------- state arithmetic ----------

def test_interpolate_endpoints():
    import torch

    a, b = torch.zeros(2, 3, 4), torch.ones(2, 3, 4)
    assert torch.equal(interpolate(a, b, 1.0), a)
    assert torch.equal(interpolate(a, b, 0.0), b)


def test_interpolate_midpoint():
    import torch

    a, b = torch.zeros(2, 3, 4), torch.ones(2, 3, 4)
    m = interpolate(a, b, 0.5)
    assert torch.allclose(m, torch.full_like(a, 0.5))


def test_add_scale():
    import torch

    a, b = torch.zeros(2, 2), torch.ones(2, 2)
    assert torch.allclose(add(a, b, 0.5), torch.full_like(a, 0.5))


# ---------- sampling（纯 CPU，_sample 不依赖 self 的模型状态） ----------

def _sample(logits, recent, no_repeat_ngram, temperature=0.0):
    from stateswap.engine import Engine

    return Engine._sample(None, logits, temperature, 1.0, recent, 1.0, no_repeat_ngram)


def test_sample_ngram_ban_blocks_token():
    # no_repeat_ngram=2：recent 中 0 后面总是跟 1 → 候选 1 被封禁，
    # 即使它的 logit 最大也应落到次优的 2
    logits = torch.tensor([1.0, 5.0, 2.0, 0.5])
    recent = [0, 1, 0, 1, 0]
    assert _sample(logits, recent, no_repeat_ngram=2) == 2


def test_sample_ngram_all_banned_fallback():
    # 回归：模型 logits 本身含 -inf（如 bf16 溢出），n-gram 封禁盖住其余全部
    # 有限项时，必须回退到封禁前的 logits，而不是在全是 -inf 上 argmax 恒取 0
    logits = torch.tensor([float("-inf"), float("-inf"), 1.0, 2.0])
    recent = [0, 2, 0, 3, 0]  # 封禁 {2, 3} → 封后全 -inf → 回退 → argmax 取 3
    assert _sample(logits, recent, no_repeat_ngram=2) == 3


def test_recurrent_4d_normalizes_both_cache_shapes():
    """0 轮会话的初始态 (H,64,64) 与聊过之后的 (1,H,64,64) 必须统一——
    回归：🧬 监视器在 0 轮会话上形状冲突崩溃、柱子消失。"""
    from stateswap.engine import _recurrent_4d

    three_d = torch.randn(32, 64, 64)
    four_d = torch.randn(1, 32, 64, 64)
    assert _recurrent_4d(three_d).shape == (1, 32, 64, 64)
    assert _recurrent_4d(four_d).shape == (1, 32, 64, 64)
    assert torch.equal(_recurrent_4d(four_d), four_d)


def test_is_degenerate_reply_detects_silence():
    """沉默型退化：空/纯空白回复必须触发护栏（纯任务人格会坍缩到这种状态）。"""
    from stateswap.engine import is_degenerate_reply

    assert is_degenerate_reply("") is True
    assert is_degenerate_reply("   \n\n  ") is True
    assert is_degenerate_reply("喵") is False
    assert is_degenerate_reply("主人主人" * 100) is True   # 长复读（超过 200 字符长度门槛）
    assert is_degenerate_reply("今天天气不错，我们出去走走。") is False


def test_unique_4gram_ratio_detects_repetition():
    # 退化护栏的检测器：复读模板循环 → 低唯一率；正常文本 → 接近 1
    from stateswap.engine import _unique_4gram_ratio

    varied = "今天天气很好，我们一起去公园散步，聊了很多有趣的事情，还喝了咖啡。"
    repetitive = "主人...主人...(突然用爪子挠主人的手)号主人..." * 12
    assert _unique_4gram_ratio(varied) > 0.95
    assert _unique_4gram_ratio(repetitive) < 0.65
    assert _unique_4gram_ratio("短文本") == 1.0


def test_lowrank_roundtrip_and_rank():
    from stateswap.lowrank import lowrank_reconstruct, svd_truncate

    # 真实秩 r 的矩阵：rank-k ≥ r 截断应近乎无损，rank-k < r 误差 ≈ 尾部能量
    L, H = 2, 3
    a = torch.randn(L * H, 64, 10)
    s0 = (a @ a.transpose(1, 2)).reshape(L, H, 64, 64)  # 秩 ≤ 10
    rec = lowrank_reconstruct(svd_truncate(s0, 12))
    assert rec.shape == s0.shape
    assert torch.allclose(rec, s0, atol=1e-3)
    rec4 = lowrank_reconstruct(svd_truncate(s0, 4))
    err = float((rec4 - s0).norm() / s0.norm())
    assert 0.0 < err < 0.9  # 截断有损失但保留主方向


# ---------- persona factory ----------


def _write_card(tmp_path, **overrides):
    import json

    card = {
        "name": "test-neko",
        "description": "测试人格",
        "style_markers": ["喵"],
        "seed_dialogs": [{"instruction": "你好", "output": "喵～"}],
        "topics": ["闲聊"],
    }
    card.update(overrides)
    p = tmp_path / "card.json"
    p.write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
    return p


def test_load_card_defaults(tmp_path):
    from stateswap.factory import load_card

    card = load_card(_write_card(tmp_path))
    assert (card.n_pairs, card.turns) == (400, 2)
    assert (card.style_min, card.correct_min) == (0.75, 0.5)


def test_load_card_rejects_missing_and_bad_name(tmp_path):
    from stateswap.factory import load_card

    with pytest.raises(ValueError):
        load_card(_write_card(tmp_path, style_markers=[]))
    with pytest.raises(ValueError):
        load_card(_write_card(tmp_path, seed_dialogs=[{"instruction": "只有一半"}]))
    with pytest.raises(ValueError):
        load_card(_write_card(tmp_path, name="../路径穿越"))


def test_extract_json_array_variants():
    from stateswap.factory import extract_json_array

    items = [{"instruction": "a", "output": "b"}]
    assert extract_json_array('```json\n[{"instruction": "a", "output": "b"}]\n```') == items
    assert extract_json_array('好的，结果如下：\n[{"instruction": "a", "output": "b"}] 完毕') == items
    # 字符串内含 ] / \" 的括号配对边界
    tricky = '[{"instruction": "数组[1]结束]\\"", "output": "含\\"引号"}]'
    assert extract_json_array(tricky) == [
        {"instruction": '数组[1]结束]"', "output": '含"引号'}
    ]
    assert extract_json_array("没有任何 JSON") == []
    assert extract_json_array("[1, 2,") == []  # 截断


def test_clean_pair_normalization():
    from stateswap.factory import clean_pair

    assert clean_pair({"instruction": "User: 你好", "output": "Assistant: 喵～"}) == {
        "instruction": "你好",
        "output": "喵～",
    }
    assert clean_pair({"instruction": "x", "output": None}) is None
    assert clean_pair({"instruction": "a" * 500, "output": "b"}) is None  # 超长
    assert clean_pair(["not", "a", "dict"]) is None


def test_style_probes_and_scoring():
    from stateswap.factory import build_style_probes, neutral_correct, style_hit

    probes = build_style_probes(["Python", "Git", "SQL"], n=8)
    assert len(probes) == 8  # topic 不足 n 时循环补足，不越界
    assert any("Python" in p for p in probes)
    assert style_hit("喵呜～本喵来啦", ["喵", "本喵"])
    assert not style_hit("正常回答", ["喵"])
    assert neutral_correct("巴黎是法国的首都喵～", "巴黎")
    assert neutral_correct("H2O，也就是水", "h2o")  # 大小写不敏感
    assert not neutral_correct("不知道喵", "巴黎")
    assert neutral_correct("一年有 365 天", "365")
    assert not neutral_correct("一年有 36500 天喵", "365")  # 数字须独立成词


def test_llm_config_env_priority(monkeypatch):
    from stateswap import factory

    file_cfg = {
        "STATESWAP_LLM_BASE_URL": "https://from-file/v1",
        "STATESWAP_LLM_API_KEY": "sk-file",
        "STATESWAP_LLM_MODEL": "m-file",
    }
    monkeypatch.setattr(factory, "load_dotenv", lambda *a, **k: dict(file_cfg))
    for k in factory.ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    assert factory.llm_config()["model"] == "m-file"
    monkeypatch.setenv("STATESWAP_LLM_MODEL", "m-env")
    assert factory.llm_config()["model"] == "m-env"  # 环境变量优先于 .env
    monkeypatch.setattr(factory, "load_dotenv", lambda *a, **k: {})
    assert factory.llm_config() is None  # 三项不全 → 未配置


def test_load_dotenv_parsing(tmp_path):
    from stateswap.factory import load_dotenv

    f = tmp_path / "env"
    f.write_text(
        "# comment\nA = 'x y'\nB=\"z\"\nBAD LINE\nC=1\n", encoding="utf-8"
    )
    assert load_dotenv(f) == {"A": "x y", "B": "z", "C": "1"}
    assert load_dotenv(tmp_path / "nonexistent") == {}


def test_load_s0_payload_three_formats():
    from stateswap.lowrank import svd_truncate
    from stateswap.quant import quantize_int8
    from stateswap.s0 import load_s0_payload

    # svd_truncate 按 head_dim=64 硬编码 reshape，测试矩阵也用 64×64
    s0 = torch.randn(2, 3, 64, 64)
    assert torch.allclose(load_s0_payload({"s0": s0}), s0)
    # int8：逐 (L,H) 对称量化，误差 ≤ amax/254
    rec = load_s0_payload(quantize_int8(s0))
    assert rec.shape == s0.shape
    assert (rec - s0).abs().max() < 0.02
    # 低秩：构造真实秩 4 的矩阵，rank-4 截断近无损
    a = torch.randn(2 * 3, 64, 4)
    lowrank = (a @ a.transpose(1, 2)).reshape(2, 3, 64, 64)
    rec2 = load_s0_payload(svd_truncate(lowrank, 4))
    assert torch.allclose(rec2, lowrank, atol=1e-3)


# ---------- S0 editing ----------


def _orthonormal_pair(n, count, generator):
    """count 个相互正交的单位向量（QR）。"""
    a = torch.randn(n, count, generator=generator)
    q, _ = torch.linalg.qr(a)
    return q


def test_remove_subspace_kills_reference_component():
    from stateswap.editing import remove_subspace

    # 构造逐头 rank-1 的 N（u1v1ᵀ）与 Z（u2v2ᵀ），u2⊥u1、v2⊥v1：
    # 切除 ref=N 的 top-1 子空间应精确留下 Z
    g = torch.Generator().manual_seed(0)
    L, H, n = 2, 3, 64
    u = _orthonormal_pair(n, 2, g).reshape(1, 1, n, 2).expand(L, H, n, 2)
    v = _orthonormal_pair(n, 2, g).reshape(1, 1, n, 2).expand(L, H, n, 2)
    u1, u2 = u[..., 0], u[..., 1]
    v1, v2 = v[..., 0], v[..., 1]
    N = u1[..., None] @ v1[..., None, :]
    Z = u2[..., None] @ v2[..., None, :]
    out = remove_subspace(N + Z, N, k=1)
    assert torch.allclose(out, Z, atol=1e-4)


def test_remove_subspace_full_rank_zeroes():
    from stateswap.editing import remove_subspace

    g = torch.Generator().manual_seed(1)
    N = torch.randn(2, 2, 64, 64, generator=g)
    M = N + torch.randn(2, 2, 64, 64, generator=g)
    # k=64：ref 的奇异空间铺满全空间 → 切除后应为 0
    out = remove_subspace(M, N, k=64)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-3)


def test_inject_rank_and_scale():
    from stateswap.editing import inject, rank_k

    d = torch.randn(2, 2, 64, 64)
    out = inject(torch.zeros(2, 2, 64, 64), d, lam=2.0, k=3)
    assert torch.allclose(out, 2.0 * rank_k(d, 3), atol=1e-5)
    sv = torch.linalg.svdvals(out.reshape(4, 64, 64))
    assert torch.all(sv[:, 3:] < 1e-4)  # 注入部分秩 ≤ 3


def test_rank_k_truncation():
    from stateswap.editing import rank_k

    a = torch.randn(1, 1, 64, 64)
    assert torch.allclose(rank_k(a, 64), a, atol=1e-4)  # 全秩截断 = 原矩阵
    sv = torch.linalg.svdvals(rank_k(a, 2).reshape(1, 64, 64))[0]
    assert sv[2:].abs().max() < 1e-5


# ---------- model-dependent (GPU) ----------

requires_model = pytest.mark.skipif(
    not (has_model and VOCAB.exists()), reason="converted model weights not present"
)


@pytest.fixture(scope="module")
def engine():
    from stateswap.engine import Engine

    return Engine(str(MODEL), str(VOCAB))


@slow
@requires_model
class TestEngineHeavy:
    def test_s0_gradient_finite(self, engine):
        """Preen 教训：梯度非零且有限才算通——防止静默断裂回归。"""
        from stateswap.s0 import S0, make_cache

        model = engine.model
        model.train()
        s0 = S0(model).to("cuda")
        tok = engine.tok
        ex_ids = tok.encode("User: 你好\n\nAssistant: 喵！\n\n")
        ids = torch.tensor([ex_ids], device="cuda")
        cache = make_cache(model, s0, batch_size=1, detach_states=False)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        loss = out.logits.float().mean()
        loss.backward()
        norms = [float(p.grad.float().norm()) for p in s0.states]
        assert all(n == n and 0 < abs(n) < float("inf") for n in norms)

    def test_chat_no_mojibake_and_state_memory(self, engine):
        """流式增量解码：多字节字符不允许出现 U+FFFD；会话状态恒定。"""
        # 夹具底座是 0.4B，人格必须与底座同规格（见形状守卫）
        persona = "personas-legacy/neko-0.4b-v2/s0.pt"
        if not Path(persona).exists():
            pytest.skip("legacy 0.4B persona not present")
        engine.register_persona("test-neko", persona)
        session = engine.new_session("test-neko")
        try:
            result = engine.chat(session.session_id, "早上好呀！", max_new_tokens=64, temperature=0.0)
            assert "\ufffd" not in result["reply"]
            assert result["session_memory_mb"] > 0
        finally:
            engine.drop_session(session.session_id)

    def test_seed_session_invisible_init(self, engine):
        """吸引子种子：种子交换只写状态，不进 history/轮数。"""
        persona = "personas-legacy/neko-0.4b-v2/s0.pt"
        if not Path(persona).exists():
            pytest.skip("legacy 0.4B persona not present")
        engine.register_persona("seed-neko", persona)
        session = engine.new_session("seed-neko", seed="喵呜~早呀主人！")
        assert session.history == []
        assert session.turns == 0
        result = engine.chat(session.session_id, "在吗？", max_new_tokens=48, temperature=0.0)
        assert result["reply"] != ""

    def test_swap_keep_context_no_degeneration(self, engine):
        """回归：keep_context 换人格后 conv/ffn 必须重置——旧行为在对话中途
        swap 会产生 "AssAss…" 模板碎片。"""
        persona = "personas-legacy/neko-0.4b-v2/s0.pt"
        if not Path(persona).exists():
            pytest.skip("legacy 0.4B persona not present")
        engine.register_persona("swap-neko", persona)
        s = engine.new_session("swap-neko", context_replay=0)
        try:
            engine.chat(s.session_id, "早上好呀！", max_new_tokens=48, temperature=0.0)
            engine.chat(s.session_id, "今天的月亮又圆又亮。", max_new_tokens=48, temperature=0.0)
            engine.swap_persona(s.session_id, "none", keep_context=True)
            r1 = engine.chat(s.session_id, "早上好呀！", max_new_tokens=48, temperature=0.0)
            r2 = engine.chat(s.session_id, "讲个笑话", max_new_tokens=48, temperature=0.0)
            assert r1["reply"] and r2["reply"]
            from stateswap.engine import _unique_4gram_ratio

            assert _unique_4gram_ratio(r1["reply"]) > 0.5
        finally:
            engine.drop_session(s.session_id)

    def test_session_busy_lock(self, engine):
        from stateswap.engine import SessionBusy

        session = engine.new_session("none")
        assert session.lock.acquire(blocking=False)
        try:
            with pytest.raises(SessionBusy):
                engine.swap_persona(session.session_id, "test-neko")
        finally:
            session.lock.release()
        engine.drop_session(session.session_id)


# ---------- 安全护栏（纯逻辑，无模型）----------

from stateswap.safety import (  # noqa: E402
    content_disposition,
    safe_join,
    validate_id,
    validate_name,
)


@pytest.mark.parametrize("bad", ["../evil", "..", "", "a b", "猫娘", ".hidden", "x" * 80])
def test_validate_name_rejects_traversal_and_non_ascii(bad):
    """人格名会拼成 personas/<name> 目录：路径穿越与非 ASCII 一律拒绝
    （前者能写到任意路径，后者会让 Content-Disposition 无法编码）。"""
    with pytest.raises(ValueError):
        validate_name(bad)


def test_validate_name_accepts_repo_names():
    for name in ("neko-1.5b", "neko-1.5b.int8", "mem-100-fix", "none"):
        assert validate_name(name) == name


def test_validate_id_rejects_backslash_and_dotdot():
    with pytest.raises(ValueError):
        validate_id("..\\victim")
    with pytest.raises(ValueError):
        validate_id("../victim")
    assert validate_id("0e5dd9af7c") == "0e5dd9af7c"


def test_safe_join_containment(tmp_path):
    assert safe_join(tmp_path, "neko") == (tmp_path / "neko").resolve()
    with pytest.raises(ValueError):
        safe_join(tmp_path, "../../evil")


def test_content_disposition_rfc5987():
    """中文名/引号必须走 filename*：直接插值会 latin-1 编码失败（500）或
    破坏 header。ASCII 名保持可读的 filename="..."。"""
    assert content_disposition("neko.persona.zip").startswith('attachment; filename="neko')
    cd = content_disposition("猫娘.persona.zip")
    assert "filename*=utf-8''" in cd and "猫娘" not in cd
    assert content_disposition('a"b.zip').startswith("attachment; filename*=utf-8''")


def test_optimizer_payload_is_weights_only_loadable(tmp_path):
    """人格/优化器存档必须能被 weights_only=True 读取——否则只能退回
    可执行任意代码的 pickle 反序列化。"""
    from stateswap.s0 import load_persona_file

    s0 = torch.randn(2, 3, 64, 64)
    path = tmp_path / "s0.pt"
    torch.save({"s0": s0, "meta": {"data": "x"}}, path)
    payload = load_persona_file(path)
    assert torch.equal(payload["s0"], s0)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(3))])
    torch.save(opt.state_dict(), tmp_path / "optimizer.pt")
    torch.load(tmp_path / "optimizer.pt", weights_only=True)  # 不抛即通过


def test_build_transcript_roles_and_terminator():
    """无会话 OpenAI 路径的 prompt：历史各轮带角色前缀，末轮以 Assistant: 收尾。
    回归：旧实现把拼好的整段历史再交给 chat()，得到
    `User: User: 你好 ... 喵~主人好`（双 User、assistant 无前缀）。"""
    from stateswap.engine import build_transcript

    msgs = [
        {"role": "system", "content": "忽略我"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "喵~主人好"},
        {"role": "user", "content": "今天天气怎么样"},
    ]
    text = build_transcript(msgs)
    assert text == (
        "User: 你好\n\nAssistant: 喵~主人好\n\nUser: 今天天气怎么样\n\nAssistant: "
    )
    assert text.count("User: ") == 2  # 最后一个 user 只出现一次
    assert text.count("Assistant: ") == 2  # 一条历史 + 末尾空 Assistant
    assert "忽略我" not in text  # system 不参与 World 模板


def test_stream_prompt_truncated_flag():
    """触到 max_new_tokens 时必须标记 truncated（OpenAI finish_reason=length），
    正常停轮则是 stop。"""
    from stateswap.engine import _stream_truncated

    assert _stream_truncated(8, 8) is True
    assert _stream_truncated(8, 3) is False


def test_remove_subspace_layer_mask_preserves_other_layers():
    """layer mask：未选中层必须逐位保留——这是"只在前层动手"的前提，
    也是与均匀切除对照的唯一变量。"""
    from stateswap.editing import remove_subspace

    g = torch.Generator().manual_seed(3)
    L, H, n = 6, 2, 64
    s0 = torch.randn(L, H, n, n, generator=g)
    ref = torch.randn(L, H, n, n, generator=g)
    full = remove_subspace(s0, ref, k=4)
    masked = remove_subspace(s0, ref, k=4, layers=(0, 3))
    assert torch.equal(masked[0:3], full[0:3])     # 选中层等价于均匀切除
    assert torch.equal(masked[3:], s0[3:])         # 未选中层原样


def test_remove_subspace_beta_soft_removal():
    """beta=1 是硬投影，beta→0 趋近不切除；中间值应落在两者之间。"""
    from stateswap.editing import remove_subspace

    g = torch.Generator().manual_seed(4)
    L, H, n = 2, 2, 64
    s0 = torch.randn(L, H, n, n, generator=g)
    ref = torch.randn(L, H, n, n, generator=g)
    hard = remove_subspace(s0, ref, k=8)
    soft = remove_subspace(s0, ref, k=8, beta=0.5)
    tiny = remove_subspace(s0, ref, k=8, beta=1e-6)
    assert torch.allclose(tiny, s0, atol=2e-3)      # 几乎不切
    d_hard = (hard - s0).norm()
    d_soft = (soft - s0).norm()
    assert d_soft < d_hard                           # 软切除动得更少


def test_remove_subspace_rejects_bad_beta_and_layers():
    from stateswap.editing import remove_subspace

    s0 = torch.randn(4, 2, 64, 64)
    ref = torch.randn(4, 2, 64, 64)
    with pytest.raises(ValueError):
        remove_subspace(s0, ref, k=2, beta=0.0)
    with pytest.raises(ValueError):
        remove_subspace(s0, ref, k=2, beta=1.5)
    with pytest.raises(ValueError):
        remove_subspace(s0, ref, k=2, layers=(2, 2))
    with pytest.raises(ValueError):
        remove_subspace(s0, ref, k=2, layers=(0, 9))
    with pytest.raises(ValueError):
        remove_subspace(s0, torch.randn(2, 2, 64, 64), k=2)
    with pytest.raises(ValueError):
        remove_subspace(s0, ref, k=-1)


# ---------- 回归测试：本次修复的边界与状态 bug ----------


def test_sample_no_repeat_unigram():
    """回归：no_repeat_ngram=1 此前因 recent[-0:] == recent[0:] 而静默失效。"""
    logits = torch.tensor([5.0, 4.0, 2.0, 0.5])
    recent = [0, 1]
    assert _sample(logits, recent, no_repeat_ngram=1) == 2


def test_lowrank_non_64_head_dim_and_validation():
    """回归：svd_truncate 不再硬编码 head_dim=64，且校验 k>=1。"""
    from stateswap.lowrank import lowrank_reconstruct, svd_truncate

    s0 = torch.randn(2, 3, 16, 16)
    rec = lowrank_reconstruct(svd_truncate(s0, 32))  # k > D 自动夹到 D=16
    assert rec.shape == s0.shape
    assert torch.allclose(rec, s0, atol=1e-4)
    with pytest.raises(ValueError):
        svd_truncate(s0, 0)


def test_load_card_rejects_dotdot_and_non_ascii(tmp_path):
    """回归：factory.load_card 与 safety.validate_name 对齐，拒绝 '..' 与非 ASCII 名。"""
    from stateswap.factory import load_card

    for bad in ("..", "a..b", ".hidden", "猫娘"):
        with pytest.raises(ValueError):
            load_card(_write_card(tmp_path, name=bad))


def test_generate_corpus_terminates_on_repeated_llm_errors(tmp_path, monkeypatch):
    """回归：LLM 持续失败/不可解析时 generate_corpus 必须在 max_calls 内退出而非死循环。"""
    from stateswap import factory

    card = factory.load_card(_write_card(tmp_path, n_pairs=50, topics=["t1", "t2"]))
    monkeypatch.setattr(factory, "llm_config", lambda: {
        "base_url": "http://127.0.0.1:9", "api_key": "sk-test", "model": "dummy",
    })
    attempts = {"n": 0}

    def failing_chat(self, messages, **kw):
        attempts["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(factory.OpenAICompat, "chat", failing_chat)
    with pytest.raises(SystemExit):
        factory.generate_corpus(card, batch_size=25, log=lambda *a, **k: None)
    assert attempts["n"] > 0


def test_parse_train_layers():
    from stateswap.train import _parse_train_layers

    assert _parse_train_layers(None) is None
    assert _parse_train_layers("0:8") == (0, 8)
    with pytest.raises(ValueError):
        _parse_train_layers("8")
    with pytest.raises(ValueError):
        _parse_train_layers("0:4:8")


def _make_stub_engine(token_seq: list[int], vocab_bytes: list[bytes]):
    """构造不依赖真实权重/GPU 的最小 Engine 桩，用于单测流式与批量解码逻辑。"""
    from types import SimpleNamespace

    from fla.models.utils import Cache

    from stateswap.engine import Engine, Persona, Session

    eng = object.__new__(Engine)
    eng.device = "cpu"
    eng.personas_root = None
    eng.personas = {}
    eng.sessions = {}
    import threading
    eng._lock = threading.Lock()

    class StubTok:
        def __init__(self):
            self.id_to_bytes = vocab_bytes
            self.vocab_size = len(vocab_bytes)

        def encode(self, text: str) -> list[int]:
            return [1, 2]

        def decode(self, ids: list[int]) -> str:
            return b"".join(self.id_to_bytes[i] for i in ids if 0 < i < self.vocab_size).decode(
                "utf-8", errors="replace"
            )

    class StubModel:
        def __init__(self):
            self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=8, head_dim=4)
            self.step = 0

        def __call__(self, input_ids, past_key_values, use_cache=True):
            B, T = input_ids.shape
            cur = past_key_values[0]
            # 模拟 fla Cache：每次前向用全新张量覆盖 recurrent_state（而非原地改外部 dict）
            rec = cur["recurrent_state"]
            if rec.dim() == 3:
                rec = rec.unsqueeze(0)
            past_key_values.update(
                recurrent_state=rec + 1.0,
                conv_state=cur["conv_state"] + 1.0,
                ffn_state=cur["ffn_state"] + 1.0,
                layer_idx=0,
                offset=T,
            )
            logits = torch.full((B, T, len(vocab_bytes)), -10.0)
            nxt = token_seq[min(self.step, len(token_seq) - 1)]
            logits[:, -1, nxt] = 10.0
            self.step += 1
            return SimpleNamespace(logits=logits)

    eng.tok = StubTok()
    eng.model = StubModel()
    eng.personas["none"] = Persona("none", torch.zeros(1, 2, 4, 4))

    def _new_sess(sid: str) -> Session:
        c = Cache()
        c.update(
            recurrent_state=torch.zeros(1, 2, 4, 4),
            conv_state=torch.zeros(1, 8),
            ffn_state=torch.zeros(1, 8),
            layer_idx=0,
            offset=0,
        )
        s = Session(session_id=sid, persona_name="none", cache=c, context_replay=0)
        eng.sessions[sid] = s
        return s

    return eng, _new_sess


def test_stream_prompt_emits_prefix_before_double_newline():
    """回归：单个 token 解码为 '喵~\\n\\n' 时，停轮前的正文 '喵~' 必须通过 delta 发出。"""
    vocab = [b"", b"a", b"b", "喵~\n\n".encode("utf-8")]
    eng, new_sess = _make_stub_engine([3], vocab)
    sess = new_sess("s1")
    chunks = list(eng.chat_stream(sess.session_id, "hi", max_new_tokens=4, temperature=0.0, guard=False))
    deltas = "".join(c["delta"] for c in chunks if "delta" in c)
    assert deltas == "喵~"
    assert chunks[-1]["reply"] == "喵~"


def test_batch_chat_writes_back_updated_cache_and_handles_empty():
    """回归：batch_chat 必须从实时 stacked_cache 写回解码后的状态，且空列表安全返回。"""
    vocab = [b"", b"a", b"b", "喵".encode("utf-8"), b"\n\n"]
    eng, new_sess = _make_stub_engine([3, 3, 4], vocab)
    assert eng.batch_chat([], []) == []
    s1, s2 = new_sess("b1"), new_sess("b2")
    res = eng.batch_chat([s1.session_id, s2.session_id], ["hi", "hello"], max_new_tokens=4)
    assert len(res) == 2
    # prefill(+1) 之后又跑了至少 1 步 batch decode(+1)，所以写回后的 recurrent_state 必须 >= 2.0
    # 旧 bug 读的是 decode 前的 stacked dict，数值卡在 1.0。
    assert float(s1.cache[0]["recurrent_state"].min()) >= 2.0
    assert float(s2.cache[0]["recurrent_state"].min()) >= 2.0


def test_stream_prompt_deep_rollback_reverts_history_and_turns():
    """回归：连续退化触发多级回滚（levels > 1）时，history 与 turns 同步回退。"""
    vocab = [b"", b"a", b"b", "好".encode("utf-8"), b"\n\n"]
    eng, new_sess = _make_stub_engine([3, 4], vocab)
    sess = new_sess("r1")
    # 第 1 轮正常对话
    r1 = eng.chat(sess.session_id, "第一轮", max_new_tokens=4, temperature=0.0, guard=True)
    assert r1["degenerated"] is False
    assert sess.turns == 1 and len(sess.history) == 2

    # 切到空回复（沉默型退化）连发两轮：第 1 次 streak=1 回滚本轮，第 2 次 streak=2 回滚前 1 轮
    eng.model.step = 0
    eng, _ = _make_stub_engine([4], vocab)
    eng.sessions["r1"] = sess
    d1 = eng.chat("r1", "退化1", max_new_tokens=4, temperature=0.0, guard=True)
    assert d1["degenerated"] is True
    assert sess.turns == 1 and len(sess.history) == 2
    d2 = eng.chat("r1", "退化2", max_new_tokens=4, temperature=0.0, guard=True)
    assert d2["degenerated"] is True
    assert sess.turns == 0 and sess.history == []
