"""P5 controls check actual source content, not just requested match lists."""

from copy import deepcopy
import json

import pytest
from minisgl.disagg.fragment_index import FragmentCatalog, FragmentIndexConfig, FragmentRecord
from minisgl.disagg.shared_dram_pool import SharedPage
from tools.pd.bench_recompute.make_system_workload import main, make_cases
from tools.pd.bench_recompute.system_workload import available_target_starts, load_system_cases


class Tokenizer:
    all_special_ids = [0]

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def save(tmp_path, cases):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(case) for case in cases))
    return path


def test_synthetic_is_deterministic_and_covers_the_actual_source_pool(tmp_path):
    raw = make_cases(Tokenizer(), [512, 1024], 20261129)
    assert raw == make_cases(Tokenizer(), [512, 1024], 20261129)
    assert raw != make_cases(Tokenizer(), [512, 1024], 20261130)
    cases = load_system_cases(save(tmp_path, raw))
    sources = [case.source_token_ids for case in cases]
    assert len(cases) == 8
    for case in cases:
        assert case.purpose == "synthetic" and not case.expected_token_ids and not case.teacher_token_ids
        starts = available_target_starts(sources, case.input_token_ids)
        assert len(starts) * 256 == case.expected_matched_tokens
        assert case.expected_coverage == case.expected_matched_tokens / len(case.input_token_ids)
        if case.cohort == "nohit":
            assert not starts
        elif case.cohort == "lowhit":
            assert starts == (32,)
        elif case.cohort == "highhit":
            assert starts == tuple(range(16, len(case.input_token_ids) - 255, 256))
        else:
            assert starts == tuple(range(0, len(case.input_token_ids) - 256, 256))


def test_coverage_agrees_with_the_real_fragment_catalog(tmp_path):
    cases = load_system_cases(save(tmp_path, make_cases(Tokenizer(), [512, 1024], 1)))
    catalog = FragmentCatalog(FragmentIndexConfig(enabled=True, query_budget_ms=10000))
    domain, slot = "a" * 64, 0
    for i, case in enumerate(cases):
        for start in range(0, len(case.source_token_ids), 256):
            pages = tuple(SharedPage(page_hash=f"{slot + k:064x}", numa_id=0,
                                     slot_id=slot + k, generation=1) for k in range(16))
            slot += 16
            catalog.register(FragmentRecord(f"record-{i}-{start}", domain, case.case_id, start,
                case.source_token_ids[start:start + 256], pages))
    for case in cases:
        actual = catalog.lookup_candidates(case.input_token_ids, domain)
        assert tuple(match.target_start for match in actual) == available_target_starts(
            [other.source_token_ids for other in cases], case.input_token_ids)
        assert sum(match.length for match in actual) == case.expected_matched_tokens


def test_hidden_cross_case_match_cannot_be_labelled_nohit(tmp_path):
    raw = make_cases(Tokenizer(), [512], 1)
    raw[0]["input_token_ids"][16:272] = raw[1]["source_token_ids"][:256]
    with pytest.raises(ValueError, match="all-source coverage"):
        load_system_cases(save(tmp_path, raw))


def test_hiding_available_matches_does_not_create_a_nohit_control(tmp_path):
    raw = make_cases(Tokenizer(), [512], 1)
    raw[2]["matches"] = []
    with pytest.raises(ValueError, match="all-source coverage"):
        load_system_cases(save(tmp_path, raw))


@pytest.mark.parametrize("fault", ["id", "unknown", "tokens", "length", "offset", "source_offset",
                                  "identity", "overlap", "bounds", "label", "cohort", "bool"])
def test_manifest_rejects_invalid_contract(tmp_path, fault):
    raw = make_cases(Tokenizer(), [512], 1)
    case = raw[1]
    if fault == "id":
        raw.append(deepcopy(case))
    elif fault == "unknown":
        case["mystery"] = 1
    elif fault == "tokens":
        case["source_token_ids"][0] = 2**31
    elif fault == "length":
        case["input_token_ids"].pop()
    elif fault == "offset":
        case["matches"][0]["target_start"] = 17
    elif fault == "source_offset":
        case["matches"][0]["source_start"] = 16
    elif fault == "identity":
        case["input_token_ids"][32] += 1
    elif fault == "overlap":
        case["matches"] *= 2
    elif fault == "bounds":
        case["matches"][0]["length"] = 1024
    elif fault == "label":
        case["purpose"] = "quality"
    elif fault == "cohort":
        case["cohort"] = "arbitrary"
    else:
        case["source_token_ids"][0] = True
    with pytest.raises(ValueError):
        load_system_cases(save(tmp_path, raw))


def test_labeled_workloads_retain_explicit_quality_inputs(tmp_path):
    raw = make_cases(Tokenizer(), [512], 1)
    raw[0].update(purpose="quality", expected_token_ids=[3, 4], teacher_token_ids=[5, 6])
    loaded = load_system_cases(save(tmp_path, raw))
    assert loaded[0].expected_token_ids == (3, 4) and loaded[0].teacher_token_ids == (5, 6)


@pytest.mark.parametrize("lengths", [[], [256], [513], [8448], [512, 512]])
def test_generator_rejects_unsupported_lengths(lengths):
    with pytest.raises(ValueError):
        make_cases(Tokenizer(), lengths, 1)


def test_generator_refuses_to_overwrite_before_loading_a_tokenizer(tmp_path):
    output = tmp_path / "keep.jsonl"
    output.write_text("keep")
    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        main(["--model-path", str(tmp_path), "--output", str(output)])
    assert output.read_text() == "keep"
