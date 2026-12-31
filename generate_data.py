import numpy as np
import pandas as pd

def generate(n=20000, seed=None):
    rng = np.random.default_rng(seed)
    k = rng.choice(4, n, p=[.78, .10, .07, .05])
    def pick(*values):
        return np.array(values)[k]
    tcp = rng.random(n) < pick(.84, .55, .94, .99)
    duration = rng.lognormal(np.log(pick(2., .35, .08, 1.3)), 1.25)
    sent = 1 + rng.poisson(rng.lognormal(np.log(pick(12, 150, .6, 9)), 1))
    received = rng.poisson(sent * rng.gamma(2, pick(.45, .025, .22, .34)))
    packets = sent + received
    size = np.clip(rng.lognormal(np.log(pick(450, 130, 70, 165)), .65), 48, 1500)
    syn = tcp * np.minimum(sent, 1 + rng.poisson(sent * pick(.01, .22, .2, .015)))
    rst = tcp * rng.binomial(1, pick(.06, .12, .52, .38))
    return pd.DataFrame(dict(duration=duration, sent=sent, received=received,
        bytes_sec=np.round(size * packets) / duration, syn=syn, rst=rst,
        label=pick("Benign", "DDoS", "Port Scan", "Brute Force")))

if __name__ == "__main__":
    generate(seed=42).to_csv("network_traffic.csv", index=False)
