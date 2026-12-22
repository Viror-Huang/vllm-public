# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.benchmarks.datasets import add_dataset_parser, get_samples
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.skip_global_cleanup
def test_timed_trace_preserves_length_with_partial_or_missing_hashes(tmp_path: Path):
    trace = tmp_path / "trace.jsonl"
    rows = [{"hash_ids": [7, 8]}, {"hash_ids": [7]}, {"hash_ids": [7]}, {}]
    trace.write_text(
        "".join(
            json.dumps(dict(row, timestamp=i, input_length=25, output_length=2)) + "\n"
            for i, row in enumerate(rows)
        )
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(128)}))
    )
    parser = FlexibleArgumentParser()
    add_dataset_parser(parser)
    args = parser.parse_args(
        ["--dataset-name=timed_trace", f"--dataset-path={trace}", "--num-prompts=4"]
    )
    samples = get_samples(args, tokenizer)
    assert [s.prompt_len for s in samples] == [25] * 4
    full, first, second, missing = [s.prompt for s in samples]
    assert len(full) == len(first) == len(second) == len(missing) == 25
    assert full[:16] == first[:16] == second[:16]
    assert first[16:] != second[16:]

    assert get_samples(args, tokenizer)[-1].prompt == missing
    args.seed += 1
    assert get_samples(args, tokenizer)[-1].prompt != missing
