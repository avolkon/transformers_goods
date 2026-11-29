"""BiLSTM-CRF token tagger for weak NER labels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from product_ner.crf_layer import CRF

PAD, UNK = 0, 1
PAD_TAG = "<PAD>"


@dataclass
class Vocab:
    word2id: dict[str, int]
    tag2id: dict[str, int]

    @classmethod
    def build(cls, sentences: list[list[str]], tags: list[list[str]]) -> Vocab:
        words = {UNK}
        tagset = {"O"}
        for sent in sentences:
            words.update(sent)
        for seq in tags:
            tagset.update(seq)
        word2id = {PAD: PAD, UNK: UNK}
        for w in sorted(words - {UNK}):
            word2id[w] = len(word2id)
        tag2id = {tag: i for i, tag in enumerate(sorted(tagset))}
        tag2id[PAD_TAG] = len(tag2id)
        return cls(word2id=word2id, tag2id=tag2id)

    def encode_words(self, words: list[str]) -> list[int]:
        return [self.word2id.get(w, UNK) for w in words]

    def encode_tags(self, labels: list[str]) -> list[int]:
        return [self.tag2id[label] for label in labels]

    def id2tag(self, idx: int) -> str:
        for tag, i in self.tag2id.items():
            if i == idx:
                return "O" if tag == PAD_TAG else tag
        return "O"

    @property
    def pad_tag_id(self) -> int:
        return self.tag2id[PAD_TAG]


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size: int, tagset_size: int, emb_dim: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.hidden2tag = nn.Linear(hidden, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)

    def forward(self, word_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(word_ids)
        x, _ = self.lstm(x)
        return self.hidden2tag(x)

    def loss(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return -self.crf.forward(emissions, tags, mask=mask, reduction="mean")

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        return self.crf.decode(emissions, mask=mask)


def pad_batch(
    word_batch: list[list[int]],
    tag_batch: list[list[int]] | None,
    pad_id: int = PAD,
    pad_tag_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    length = max(len(seq) for seq in word_batch)
    batch_w = []
    batch_t = [] if tag_batch is not None else None
    mask = []
    for i, words in enumerate(word_batch):
        pad = length - len(words)
        batch_w.append(words + [pad_id] * pad)
        mask.append([1] * len(words) + [0] * pad)
        if tag_batch is not None:
            batch_t.append(tag_batch[i] + [pad_tag_id] * pad)
    words_t = torch.tensor(batch_w, dtype=torch.long)
    mask_t = torch.tensor(mask, dtype=torch.uint8)
    tags_t = torch.tensor(batch_t, dtype=torch.long) if batch_t is not None else None
    mask_t = mask_t.to(dtype=torch.bool)
    return words_t, tags_t, mask_t


def train_bilstm_crf(
    sentences: list[list[str]],
    tags: list[list[str]],
    *,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-2,
    hidden: int = 128,
    emb_dim: int = 64,
    seed: int = 42,
    device: str | None = None,
) -> tuple[BiLSTMCRF, Vocab]:
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pairs = [(s, t) for s, t in zip(sentences, tags, strict=True) if s]
    sentences, tags = ([p[0] for p in pairs], [p[1] for p in pairs])
    if not sentences:
        raise ValueError("no non-empty sentences for BiLSTM-CRF")
    vocab = Vocab.build(sentences, tags)
    model = BiLSTMCRF(len(vocab.word2id), len(vocab.tag2id), emb_dim=emb_dim, hidden=hidden).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    idx = list(range(len(sentences)))
    for _epoch in range(epochs):
        torch.manual_seed(seed + _epoch)
        perm = torch.randperm(len(idx)).tolist()
        model.train()
        for start in range(0, len(idx), batch_size):
            batch_i = [idx[i] for i in perm[start : start + batch_size]]
            word_batch = [vocab.encode_words(sentences[j]) for j in batch_i]
            tag_batch = [vocab.encode_tags(tags[j]) for j in batch_i]
            words_t, tags_t, mask_t = pad_batch(word_batch, tag_batch, pad_tag_id=vocab.pad_tag_id)
            words_t = words_t.to(device)
            tags_t = tags_t.to(device)  # type: ignore[union-attr]
            mask_t = mask_t.to(device)
            optim.zero_grad()
            emissions = model(words_t, mask_t)
            loss = model.loss(emissions, tags_t, mask_t)  # type: ignore[arg-type]
            loss.backward()
            optim.step()
    model.eval()
    return model, vocab


@torch.no_grad()
def predict_bilstm_crf(
    model: BiLSTMCRF,
    vocab: Vocab,
    sentences: list[list[str]],
    device: str | None = None,
) -> list[list[str]]:
    device = device or next(model.parameters()).device.type
    model.eval()
    predictions: list[list[str]] = []
    batch_size = 32
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        chunk: list[list[str]] = [[] for _ in batch]
        nonempty_ix = [i for i, sent in enumerate(batch) if sent]
        if nonempty_ix:
            sub_sents = [batch[i] for i in nonempty_ix]
            word_batch = [vocab.encode_words(s) for s in sub_sents]
            words_t, _, mask_t = pad_batch(word_batch, None)
            words_t = words_t.to(device)
            mask_t = mask_t.to(device)
            emissions = model(words_t, mask_t)
            decoded = model.decode(emissions, mask_t)
            for j, (sent, ids) in enumerate(zip(sub_sents, decoded, strict=True)):
                chunk[nonempty_ix[j]] = [vocab.id2tag(i) for i in ids[: len(sent)]]
        predictions.extend(chunk)
    return predictions