"""Writes the tokenizer folder that Strata's server reads, from the GGUF alone (no tekken.json needed).

Adapted from Makdok/antchonk rtx/tokenizer_from_gguf.py for the upstream Strata v0.2.47 Terminal:
upstream's serve.nemochonk_dialect has no is_gguf_template(), so the template hash check is
inlined here and a template mismatch warns instead of aborting (upstream's server uses the
GGUF's chat_template.jinja as-is).

  python -X utf8 -I -B tokenizer_from_gguf.py MODEL.gguf OUTPUT_FOLDER
"""
import hashlib
import json
import sys
import time
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1] / "terminal"
sys.dont_write_bytecode = True
sys.path[:0] = [str(TERMINAL), str(TERMINAL / "tools")]

import nemochonk_tokenizer as NT  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from strata_control import nemochonk_family as fam  # noqa: E402

GGUF_TEMPLATE_SHA256 = "6088f7246d94a7207936f1e64ee1ebd4d983ef25d559d752f4f64ea2e60fd2eb"

# texts whose round trip breaks easily: digit groups, accents, white space, emoji, control bytes
SAMPLES = ("Hello, 1234567 tokens at 12.5%!", "def f(x):\n\treturn x ** 2  # square\n\n\n",
           "Été 中文 नमस्ते é \U0001f469‍\U0001f4bb",
           "[INST] is only text here, <SPECIAL_20> too", " \t \r\n  end\x00\x01")


def main(model, out):
    t = time.time()
    md = GGUFFile(Path(model)).metadata
    kind, pre = md.get("tokenizer.ggml.model"), md.get("tokenizer.ggml.pre")
    if (kind, pre) != ("gpt2", "tekken-num3"):
        raise SystemExit(f"unexpected tokenizer in {Path(model).name}: {kind} / {pre} (gpt2 / tekken-num3 expected). Is this a file of Mistral 5 Nano 95B-A7B?")
    tokens, merges = list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"])
    # the empty slots (<SPECIAL_20> and so on) are plain text for Strata: a message that spells one stays text
    types = [3 if g == 3 and not NT._PLACEHOLDER.fullmatch(s) else 1 for s, g in zip(tokens, md["tokenizer.ggml.token_type"])]
    for i, name in fam.TOKEN_TEXTS.items():
        if tokens[i] != name:
            raise SystemExit(f"token {i} is {tokens[i]!r} in the GGUF, {name!r} expected")
    bos, eos = md["tokenizer.ggml.bos_token_id"], md["tokenizer.ggml.eos_token_id"]
    if (bos, eos) != (NT.BOS_ID, NT.EOS_ID):
        raise SystemExit(f"first and last tokens are {bos} and {eos}, {NT.BOS_ID} and {NT.EOS_ID} expected")
    template = md["tokenizer.chat_template"]
    digest = hashlib.sha256(str(template or "").replace("\r\n", "\n").rstrip("\n").encode("utf-8")).hexdigest()
    if digest != GGUF_TEMPLATE_SHA256:
        print(f"[tokenizer] note: GGUF chat template differs from pinned ({digest[:12]}); using upstream's pinned template for API tool compatibility", file=sys.stderr)
    pinned = TERMINAL / "data" / "nemochonk-chat_template.jinja"
    template = pinned.read_text(encoding="utf-8")
    out = Path(out)
    old = out / "tokenizer.json"            # the one of an earlier run says "model": "gpt2"; a Hugging Face file has a table there
    if old.is_file() and isinstance(json.loads(old.read_text(encoding="utf-8")).get("model"), dict):
        raise SystemExit(f"{out} holds the tokenizer.json of another program: give another folder")
    NT._write_dir(out, tokens, merges, types, template, f"GGUF {Path(model).name}", bos, eos, NT.PAD_ID)

    tok = NT.load_dir(out)
    for x in SAMPLES:
        if tok.decode(tok.encode(x)) != x:
            raise SystemExit(f"wrong round trip on {x!r}")
    if tok.encode("<s>[INST]a[/INST]</s>", parse_special=True)[:2] != [1, 3] or tok.encode("[INST]")[0] == 3:
        raise SystemExit("the control tokens are not recognised as expected")
    if (out / "chat_template.jinja").read_text(encoding="utf-8") != template:
        raise SystemExit("the chat template read back differs from the pinned template")
    print(json.dumps({"tokens": len(tokens), "merges": len(merges), "control_tokens": types.count(3), "seconds": round(time.time() - t, 1)}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:3])
