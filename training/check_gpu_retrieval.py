import argparse
import sys
import threading
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="exit 0 if retrieval fits on the GPU under the eval's concurrency")
    ap.add_argument("--agent-repo", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--passages", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    sys.path.insert(0, str(args.agent_repo.resolve() / "src"))
    import torch
    import yaml
    from era_agent.retrieval.embeddings import get_embedder, get_reranker

    config = yaml.safe_load((args.agent_repo / "experiments" / "v1" / "config.yaml").read_text())["retrieval"]
    embedder = get_embedder(config["embedder"], "cuda")
    reranker = get_reranker(config["reranker"], "cuda")
    passage = "Gross bookings were $58,022 million in the quarter, up 18% year over year, driven by mobility. " * 12
    errors = []

    def work() -> None:
        try:
            for _ in range(args.rounds):
                embedder.embed_query("Uber gross bookings growth in Q2 2026")
                reranker.scores("Uber gross bookings growth in Q2 2026", [passage] * args.passages)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}"[:300])

    start = time.time()
    threads = [threading.Thread(target=work) for _ in range(args.threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    peak = torch.cuda.max_memory_allocated() / 2**30
    free = torch.cuda.mem_get_info()[0] / 2**30
    print(f"gpu retrieval: {args.threads} threads x {args.rounds} rounds in {time.time() - start:.1f}s, "
          f"peak {peak:.1f} GiB allocated, {free:.1f} GiB free after, errors {len(errors)}")
    if errors:
        print(errors[0])
        sys.exit(1)


if __name__ == "__main__":
    main()
