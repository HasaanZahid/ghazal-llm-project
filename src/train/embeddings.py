"""Make room for the control tokens and start their embedding rows at the mean.

Shared by training and generation: with LoRA on the embeddings the base rows aren't saved in the
adapter, so generation has to rebuild them exactly as training did.
"""
import torch

MEAN_CHUNK_ROWS = 16_384   # rows summed at a time, so a large table is never copied to fp32 whole


def mean_of_rows(weight: torch.Tensor, rows: int) -> torch.Tensor:
    """Mean of the first rows of a table, accumulated in fp32 one chunk at a time."""
    total = torch.zeros(weight.shape[1], dtype=torch.float32, device=weight.device)
    for start in range(0, rows, MEAN_CHUNK_ROWS):
        total += weight[start:min(start + MEAN_CHUNK_ROWS, rows)].float().sum(dim=0)
    return total / rows


def add_token_rows(model, vocab_size: int, new_ids: list[int]) -> None:
    """Grow the embedding tables to vocab_size if needed and set the new rows to the mean row."""
    if vocab_size > model.get_input_embeddings().weight.shape[0]:
        # mean_resizing would compute a covariance over the whole table (10 GB for Gemma's per-layer one).
        model.resize_token_embeddings(vocab_size, mean_resizing=False)
    tables = [model.get_input_embeddings()]
    # Gemma 4 also has per-layer embeddings indexed by token id, resized with the main table.
    if hasattr(model, "get_per_layer_input_embeddings"):
        tables.append(model.get_per_layer_input_embeddings())
    base_vocab = min(new_ids)
    with torch.no_grad():
        for table in tables:
            weight = table.weight
            weight[new_ids] = mean_of_rows(weight, base_vocab).to(weight.dtype)
