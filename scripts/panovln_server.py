"""Frozen PanoVLN navigator served over a local socket.

  PYTHONPATH=$W/py-panovln:$W/src/PanoVLN python scripts/panovln_server.py --source SRC --model DIR

The released checkpoint is loaded as published and never updated. A client sends
(instruction, [panorama RGB arrays, oldest first]) and receives (up to 18 action names, -log probabilities).
Requests that wait together are answered as one batch; the model holds no state.
"""
import argparse
import queue
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panovln_model import PanoVLN  # noqa: E402

GATHER_S = 0.03                # how long a batch waits for more requests


def serve(connection, waiting):
    try:
        while True:
            request, answer = connection.recv(), queue.Queue(1)
            waiting.put((request, answer))
            actions, costs, *extra = answer.get()
            connection.send((actions, [round(c, 4) for c in costs], *extra))
    except (EOFError, ConnectionError):
        pass
    finally:
        connection.close()


def work(model, waiting, limit):
    """Answer the requests that are waiting together as one batch."""
    while True:
        batch = [waiting.get()]
        time.sleep(GATHER_S)
        while len(batch) < limit and not waiting.empty():
            batch.append(waiting.get())
        for (_, answer), reply in zip(batch, model.predict([request for request, _ in batch])):
            answer.put(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--socket", default="/tmp/panovln.sock")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--delta", type=Path, help="low-rank correction from tune_faulty_layers.py")
    args = parser.parse_args()
    waiting = queue.Queue()
    model = PanoVLN(args.source, args.model, delta=args.delta)
    worker = threading.Thread(target=work, args=(model, waiting, args.batch), daemon=True)
    worker.start()
    Path(args.socket).unlink(missing_ok=True)
    with Listener(args.socket, family="AF_UNIX") as listener:
        print("ready", flush=True)
        while True:
            connection = listener.accept()
            threading.Thread(target=serve, args=(connection, waiting), daemon=True).start()


if __name__ == "__main__":
    main()
