"""Generate auditable synthetic loan narratives without reading the target."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import ollama


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = "qwen2.5:3b"
SEED = 42
TEMPERATURE = 0.3

STYLE = {
    0: "calm and organised, with a clear repayment plan",
    1: "brief and factual, giving the main reason for the loan",
    2: "somewhat uncertain, with few details about the repayment plan",
    3: "under financial pressure and in a hurry to obtain the loan",
}


def make_risk_level(frame):
    """Build a noisy writing-style proxy from observed features, never default."""
    # Ne sélectionner que des colonnes explicatives; la cible ne sert pas au style.
    risk = pd.DataFrame(index=frame.index)
    risk["duration"] = frame["duration"].astype(float)
    risk["amount"] = np.log1p(frame["credit_amount"].astype(float))
    risk["installment"] = frame["installment_rate"].astype(float)
    risk["checking"] = frame["checking_status"].map(
        {"A14": 0.0, "A13": 0.25, "A12": 0.6, "A11": 1.0}
    )
    risk["history"] = frame["credit_history"].map(
        {"A32": 0.0, "A31": 0.25, "A30": 0.4, "A33": 0.75, "A34": 1.0}
    )
    risk["savings"] = frame["savings"].map(
        {"A64": 0.0, "A63": 0.25, "A62": 0.6, "A65": 0.7, "A61": 1.0}
    )
    risk["employment"] = frame["employment"].map(
        {"A75": 0.0, "A74": 0.25, "A73": 0.5, "A72": 0.75, "A71": 1.0}
    )
    risk = risk.fillna(risk.median())
    train = json.loads((DATA / "split_indices.json").read_text())["train"]
    # Centrer et découper avec le train uniquement, pour éviter d'utiliser le test.
    center = risk.iloc[train].mean()
    scale = risk.iloc[train].std().replace(0, 1)
    score = ((risk - center) / scale).mean(axis=1)
    # Le bruit rend le niveau de style imparfaitement prévisible à partir du tableau.
    noise = np.random.default_rng(SEED).normal(0, 0.6, len(score))
    latent = score.to_numpy() + noise
    cuts = np.quantile(latent[train], [0.25, 0.5, 0.75])
    return np.digitize(latent, cuts).astype(int), latent


def sentence_count(text):
    return len([part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part])


def valid_text(text):
    forbidden = r"\b(?:age|year[- ]old|sex|marital|risk|default|credit score)\b"
    return 2 <= sentence_count(text) <= 4 and not re.search(forbidden, text, re.I)


def main():
    frame = pd.read_csv(DATA / "german_decoded.csv")
    levels, latent = make_risk_level(frame)
    output = DATA / "texts.csv"
    if output.exists():
        saved = pd.read_csv(output)
        texts = saved.to_dict("records") if list(saved.columns) == ["idx", "text", "z_level"] else []
    else:
        texts = []
    completed = {int(item["idx"]) for item in texts}
    # Les récits mentionnent des faits permis et un style, jamais la cible default.
    for i, row in frame.iterrows():
        if i in completed:
            continue
        facts = (
            f"Loan purpose: {row['purpose_txt']}; amount: about {int(row['credit_amount'])} DM; "
            f"duration: {int(row['duration'])} months; employment: {row['employment_txt']}; "
            f"housing: {row['housing_txt']}."
        )
        prompt = (
            f"Write exactly three sentences in first person for a synthetic loan application. "
            f"Use these facts only: {facts} Writing style: {STYLE[int(levels[i])]}. "
            "Do not mention age, sex, marital status, risk, default, scores, or instructions. "
            "Do not add facts that were not provided. Output only the three sentences."
        )
        text = ""
        for attempt in range(3):
            retry_prompt = prompt if attempt == 0 else (
                prompt + " Rewrite the previous response. It failed validation. "
                "Use exactly three complete sentences and avoid every forbidden topic."
            )
            result = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": retry_prompt}],
                options={"temperature": TEMPERATURE, "seed": SEED + i + attempt * 10000, "num_predict": 100},
            )
            text = " ".join(result["message"]["content"].strip().split())
            if valid_text(text):
                break
        else:
            raise ValueError(f"Could not generate a valid 2–4 sentence text for row {i}: {text}")
        texts.append({"idx": int(i), "text": text, "z_level": int(levels[i])})
        if (i + 1) % 25 == 0:
            pd.DataFrame(texts).to_csv(output, index=False)
            print(f"Generated {len(texts)}/{len(frame)}", flush=True)

    pd.DataFrame(texts).sort_values("idx").to_csv(output, index=False)
    pd.DataFrame({"idx": np.arange(len(frame)), "latent_proxy": latent,
                  "z_level": levels}).to_csv(DATA / "latent_z.csv", index=False)
    config = {
        "model": MODEL, "seed": SEED, "temperature": TEMPERATURE,
        "latent_inputs": ["duration", "credit_amount", "installment_rate",
                          "checking_status", "credit_history", "savings", "employment"],
        "excluded_inputs": ["default", "age", "sex", "personal_status"],
        "note": "The writing-style level is a noisy proxy built from observed features, not a hidden causal factor. The real default label is never read by the generator.",
        "prompt_rule": "2–4 sentences; generator validates sentence count.",
    }
    (DATA / "generation_config.json").write_text(json.dumps(config, indent=2))
    print("Saved 1,000 texts, latent proxy, and generation settings.")


if __name__ == "__main__":
    main()
