from pathlib import Path

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILES = (
    ROOT / "tokenizer" / "pythonmind_bpe.json",
    ROOT / "tokenizer" / "pythonmind_combined_bpe.json",
    ROOT / "tokenizer" / "pythonmind_targeted_bpe.json",
)


def test_saved_tokenizer_artifacts_load_and_have_required_special_tokens():
    for path in TOKENIZER_FILES:
        assert path.is_file(), f"Missing tokenizer artifact: {path}"
        tokenizer = Tokenizer.from_file(str(path))
        special_ids = [
            tokenizer.token_to_id(token)
            for token in ("[UNK]", "[PAD]", "[BOS]", "[EOS]")
        ]

        assert all(token_id is not None for token_id in special_ids), path
        assert len(set(special_ids)) == len(special_ids), path
        assert tokenizer.get_vocab_size() > 4, path


def test_targeted_tokenizer_round_trips_python_source():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILES[-1]))
    sample = (
        "def calculate_area(length, width):\n"
        "    return length * width\n"
    )

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)

    assert encoded.ids
    assert decoded == sample
