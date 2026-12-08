# A²-GenRec

## 1. Install

Use Python 3.10 or later. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

## 2. Export item SIDs

Prepare a trained `ResidualPolicyQuantizer.state_dict()` and a `.pt` file containing `{"item_ids": item_ids, "embeddings": embeddings}`. Use embeddings from the matching encoder, with one row per item ID.

```bash
python main.py --checkpoint quantizer.pt --encoded-items encoded_items.pt --output data/Beauty/Beauty.index.json
```

Place `Beauty.inter.json` in the same directory and use matching item IDs in both files.

## 3. Fine-tune Llama-3.2-1B

Use a local Llama-3.2-1B checkpoint. The interaction file maps each user ID to a chronological list of item IDs. The last two items are reserved for validation and test. [LETTER training method](https://arxiv.org/html/2405.07314v3#S3.SS2.SSS1)

```bash
python finetune.py --model /path/to/Llama-3.2-1B --data-dir data/Beauty --output-dir runs/beauty --device cuda:0
```

## 4. Evaluate

Use the same checkpoint and data. Evaluation uses catalog-constrained decoding and saves item-level HR and NDCG at 5 and 10. [LETTER inference method](https://arxiv.org/html/2405.07314v3#S3.SS2.SSS2)

```bash
python evaluate.py --model /path/to/Llama-3.2-1B --data-dir data/Beauty --adapter runs/beauty --output runs/beauty/test_metrics.json --device cuda:0
```
