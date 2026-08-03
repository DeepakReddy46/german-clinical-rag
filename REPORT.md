# Experimental Summary

**Models and corpus.** Embedding model: `intfloat/multilingual-e5-base`, chosen for local multilingual retrieval, required `query:`/`passage:` prefixes, and modest VRAM versus larger E5 variants. Generator and local evidence verifier: `Qwen/Qwen2.5-3B-Instruct`, chosen because it runs fully offline on a ~6GB GPU when the embedding model is unloaded first. The corpus is one public guideline: *S3-Leitlinie: Prävention des Zervixkarzinoms* (AWMF 015-027OL). Single-document scope was deliberate so refusal calibration and Recall@k remain interpretable.

**Key decision and observed change.** The main design choice is section-aware chunking near 400 body tokens with 80-token overlap and a hard contextualized ceiling of 512 for E5. After discovering that orphan overlap text omitted source-page provenance (and mixed sections), packing was corrected in chunking v1.2.0 so overlap is carried as real page/section units and windows never cross section boundaries, then the index was rebuilt. Refusal Layer-A was recalibrated on the calibration set only (`top_score_threshold=0.863`).

**Unhelpful experiment.** Dense + BM25 + Reciprocal Rank Fusion (`k=60`) tied dense Recall@3/Recall@5 at 0.556/0.667 and did not improve retrieval. Dense remains the default; hybrid artifacts are preserved under `results/hybrid_rrf/`.

**Weakness and uncertainty.** The weakest area remains answer quality and verifier stability. Answer accuracy depends on manual adjudication and a small local generator that can refuse answerable items after malformed JSON or emit clinically incomplete answers even when retrieval succeeds. Recall@k is more trustworthy than answer accuracy, but gold labels for broad questions (especially Q7/Q8) still deserve ongoing review.
