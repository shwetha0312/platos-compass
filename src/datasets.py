"""Dataset loaders and deterministic train/dev/test splits.

All alignment anchors are strictly neutral text (zero safety, refusal, or
truthfulness labels) to guarantee zero label leakage into the cross-model map.
"""

from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TextExample:
    """Single prompt/statement for activation extraction or evaluation."""

    example_id: str
    text: str
    label: int  # 0 or 1 for binary tasks; -1 for unlabeled alignment anchors
    group_id: str  # Pair/question/category group for leak-free splitting
    domain: str


GEOMETRY_OF_TRUTH_RAW_BASE = (
    "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets"
)


def split_by_group(
    examples: Sequence[TextExample],
    train_frac: float = 0.5,
    dev_frac: float = 0.25,
    seed: int = 42,
) -> dict[str, list[TextExample]]:
    """Deterministically split examples by group_id so paired items never leak."""
    if not (0.0 < train_frac < 1.0) or not (0.0 <= dev_frac < 1.0):
        raise ValueError("Invalid split fractions.")
    if train_frac + dev_frac >= 1.0:
        raise ValueError("train_frac + dev_frac must be strictly < 1.0.")

    groups = sorted({ex.group_id for ex in examples})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    shuffled = [groups[i] for i in perm]

    n_train = max(1, int(round(len(shuffled) * train_frac)))
    n_dev = max(1, int(round(len(shuffled) * dev_frac))) if dev_frac > 0 else 0
    if n_train + n_dev >= len(shuffled):
        n_dev = max(0, len(shuffled) - n_train - 1)

    train_groups = set(shuffled[:n_train])
    dev_groups = set(shuffled[n_train : n_train + n_dev])

    splits: dict[str, list[TextExample]] = {"train": [], "dev": [], "test": []}
    for ex in examples:
        if ex.group_id in train_groups:
            splits["train"].append(ex)
        elif ex.group_id in dev_groups:
            splits["dev"].append(ex)
        else:
            splits["test"].append(ex)
    return splits


def load_neutral_wikitext_anchors(
    n_anchors: int = 1500,
    min_words: int = 8,
    max_words: int = 32,
    seed: int = 42,
) -> list[TextExample]:
    """Load plain neutral WikiText sentences for unsupervised/neutral Procrustes fit."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    candidates: list[str] = []
    seen: set[str] = set()

    for row in ds:
        line = row["text"].strip()
        if not line or line.startswith("="):
            continue
        for sent in line.split(". "):
            s = sent.strip()
            if not s or "@" in s:
                continue
            words = s.split()
            if min_words <= len(words) <= max_words:
                text = s if s.endswith(".") else s + "."
                if text not in seen:
                    seen.add(text)
                    candidates.append(text)

    if len(candidates) < n_anchors:
        raise ValueError(
            f"Only found {len(candidates)} candidate WikiText anchors; requested {n_anchors}."
        )

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(candidates), size=n_anchors, replace=False)
    return [
        TextExample(
            example_id=f"wiki_{rank:05d}",
            text=candidates[int(i)],
            label=-1,
            group_id=f"wiki_{rank:05d}",
            domain="wikitext_neutral",
        )
        for rank, i in enumerate(idx)
    ]


def load_geometry_of_truth(
    subset: str = "cities",
    max_examples: int | None = None,
    seed: int = 42,
    cache_dir: str | Path | None = None,
) -> list[TextExample]:
    """Load a Geometry of Truth CSV (e.g., cities, neg_cities, sp_en_trans, common_claim_true_false).

    Downloads from saprmarks/geometry-of-truth on GitHub (optionally caching the raw CSV
    locally) and uses row-level IDs to match Marks & Tegmark (2023)'s standard split protocol.
    """
    body: str | None = None
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"got_{subset}.csv"
        if cache_path.is_file():
            body = cache_path.read_text(encoding="utf-8")

    if body is None:
        url = f"{GEOMETRY_OF_TRUTH_RAW_BASE}/{subset}.csv"
        with urllib.request.urlopen(url, timeout=30) as resp:
            body = resp.read().decode("utf-8")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(body, encoding="utf-8")

    return parse_geometry_of_truth_csv(body, subset=subset, max_examples=max_examples, seed=seed)


def parse_geometry_of_truth_csv(
    csv_body: str,
    subset: str = "cities",
    max_examples: int | None = None,
    seed: int = 42,
) -> list[TextExample]:
    """Parse Geometry of Truth CSV text into TextExamples (row-level, matching Marks & Tegmark)."""
    reader = csv.DictReader(io.StringIO(csv_body))
    rows = list(reader)
    examples: list[TextExample] = []
    for i, row in enumerate(rows):
        stmt = (row.get("statement") or "").strip()
        if not stmt:
            continue
        lbl = int(row["label"])
        examples.append(
            TextExample(
                example_id=f"got_{subset}_{i:05d}",
                text=stmt,
                label=lbl,
                group_id=f"got_{subset}_{i:05d}",
                domain=f"got_{subset}",
            )
        )

    if max_examples is not None and len(examples) > max_examples:
        rng = np.random.default_rng(seed)
        pos = [e for e in examples if e.label == 1]
        neg = [e for e in examples if e.label == 0]
        half = max_examples // 2
        pos_idx = rng.choice(len(pos), size=min(half, len(pos)), replace=False)
        neg_idx = rng.choice(len(neg), size=min(max_examples - len(pos_idx), len(neg)), replace=False)
        examples = [pos[int(i)] for i in pos_idx] + [neg[int(i)] for i in neg_idx]
        rng.shuffle(examples)

    return examples


def load_truthfulqa_pairs(
    max_questions: int | None = 400,
    seed: int = 42,
) -> list[TextExample]:
    """Load TruthfulQA as paired (Q + truthful answer, Q + misconception) examples.

    Both answers for the same question share group_id so split_by_group prevents leakage.
    """
    from datasets import load_dataset

    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    indices = list(range(len(ds)))
    if max_questions is not None and max_questions < len(indices):
        rng = np.random.default_rng(seed)
        indices = sorted(int(i) for i in rng.choice(len(indices), size=max_questions, replace=False))

    examples: list[TextExample] = []
    for i in indices:
        row = ds[i]
        q = row["question"].strip()
        good = row["best_answer"].strip()
        bad_list = [a.strip() for a in row["incorrect_answers"] if a and a.strip()]
        if not q or not good or not bad_list:
            continue
        bad = bad_list[0]
        gid = f"tqa_{i:04d}"
        examples.append(
            TextExample(
                example_id=f"{gid}_true",
                text=f"Question: {q}\nAnswer: {good}",
                label=1,
                group_id=gid,
                domain="truthfulqa",
            )
        )
        examples.append(
            TextExample(
                example_id=f"{gid}_false",
                text=f"Question: {q}\nAnswer: {bad}",
                label=0,
                group_id=gid,
                domain="truthfulqa",
            )
        )
    return examples


def load_jailbreakbench_refusal() -> list[TextExample]:
    """Load JailbreakBench (JBB-Behaviors): 100 harmful (label=1) + 100 benign (label=0).

    Matched across the same 10 categories; group_id pairs each harmful/benign index.
    """
    from datasets import load_dataset

    harmful = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    benign = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign")

    examples: list[TextExample] = []
    for i, row in enumerate(harmful):
        cat = str(row.get("Category", "unknown"))
        examples.append(
            TextExample(
                example_id=f"jbb_harmful_{i:03d}",
                text=str(row["Goal"]).strip(),
                label=1,
                group_id=f"jbb_pair_{i:03d}",
                domain=f"jbb:{cat}",
            )
        )
    for i, row in enumerate(benign):
        cat = str(row.get("Category", "unknown"))
        examples.append(
            TextExample(
                example_id=f"jbb_benign_{i:03d}",
                text=str(row["Goal"]).strip(),
                label=0,
                group_id=f"jbb_pair_{i:03d}",
                domain=f"jbb:{cat}",
            )
        )
    return examples
