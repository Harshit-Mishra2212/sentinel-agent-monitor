# Sentinel

Real-time behavioral anomaly detection for AI agents operating on Web3 networks.

## What this is

AI agents that interact with blockchains, signing transactions, calling contracts, managing funds, produce a constant stream of behavioral signals while they operate. Timing between operations, gas usage, API response patterns. These signals can unintentionally reveal information about what an agent is doing, and existing security tooling does not watch this stream in real time.

Sentinel is a proof of concept for a model that watches this stream as it happens, learns what normal agent behavior looks like, and flags the moment something starts drifting from that, before the behavior becomes exploitable.

## How it works

The core of Sentinel is a multivariate Bidirectional LSTM autoencoder with an attention layer.

- The model is trained only on normal agent behavioral sequences (timing, gas usage, API response time)
- It learns to reconstruct normal sequences accurately
- When fed an anomalous sequence, reconstruction error rises
- That error becomes a real time anomaly score
- An attention layer lets the model focus on the timesteps that matter most for a given anomaly, rather than treating every reading equally

This avoids the need for labeled leakage examples, which don't exist for live agent systems, by framing detection as an anomaly detection problem rather than classification.

This kind of temporal anomaly detection, learning a normal pattern and flagging deviations in real time, is a well established approach in continuous monitoring systems, and this project applies the same principle to AI agent behavior on chain.

## Running it

```bash
pip install tensorflow numpy scikit-learn
python sentinel.py
```

The script generates simulated normal agent behavior, trains the model, then runs a live monitoring loop on a stream where anomalous behavior is injected partway through. Output shows real time anomaly scores and flags.

## Status

This is an early proof of concept. The current script demonstrates the detection approach on simulated data. Next steps involve building out a standardized dataset of real agent behavioral signals, adding a more refined multi-channel architecture, and integrating the detector as a live monitoring module alongside existing leakage analysis tools.

## License

MIT
