# Terminal Product Recommendation System

A fast, colorful, terminal-only product recommendation engine for an e‑commerce dataset. It features an elegant CLI with progress bars, rich colors, and clear sections. Search any product (case-insensitive) to see:

- Product stats (buyers, average spend, age, popular city, sentiment)
- Similar products with visual similarity bars
- Similar customers with similarity percentages

Built for large datasets with smart sampling to stay memory efficient.

## Features

- Beautiful, readable terminal UI using `colorama`
- Case-insensitive product search (supports partial matches and exact-match preference)
- Case-insensitive menu input (e.g., `1`, `one`, `search`, `q`, `quit`)
- Similar products within the same category
- Similar customers (behavior + demographics) with similarity bars
- Progress bars and subtle animations
- Memory-friendly sampling from large datasets

## Requirements

- Python 3.9+
- macOS (tested) or any OS with Python 3
- Dataset file in project root: `ecommerce_big_data_nlp_recommendation_dataset.csv`

## Setup

It's recommended to use a virtual environment.

```zsh
# From the project root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: `requirements.txt` includes `colorama` for terminal colors plus data/ML libs used by the engine.

## Run

```zsh
# Ensure the dataset CSV is present in the project root
python terminal_product_recommendations.py
```

## Usage

- Follow the menu:
  - 1: Search for a product
  - 2: View product catalog (sampled)
  - 3: Exit
- Menu accepts case-insensitive words too: `1`, `one`, `search`, `2`, `catalog`, `3`, `q`, `quit`, `exit`.
- Product search is case-insensitive and supports partial matches.
  - Examples: `protein bars`, `AirPods`, `the alchemist`, `PYTHON CRASH COURSE`

## Configuration

The app samples records for performance when building the user similarity matrix.

- Default sample size: 1000 rows
- To change it, edit `load_and_process_data()` in `terminal_product_recommendations.py` and update:

```python
self.df = full_df.sample(n=1000, random_state=42)
```

Larger samples improve recommendation coverage but require more memory/time (matrix is O(n^2)).

## Dataset expectations

The engine expects the following columns (or you can adapt preprocessing in code):

- User and demographics: `User_ID` (mapped to `Customer_ID`), `Age`, `Gender`, `City`
- Purchase behavior: `Total_Spent_INR`, `Total_Purchases`
- Category signals (purchases and/or views):
  - `Electronics_Purchases`, `Clothing_Purchases`, `Books_Purchases`, `Home_Kitchen_Purchases`, `Beauty_Purchases`, `Sports_Purchases`, `Toys_Purchases`, `Grocery_Purchases`
  - Optional views: `Electronics_Views`, `Clothing_Views`, `Books_Views`, `Home_Kitchen_Views`, `Beauty_Views`, `Sports_Views`, `Toys_Views`, `Grocery_Views`
- Optional sentiment: `Sentiment_Label`

These are used to derive:

- `Product_Category`, `Product_Name`
- Encoded features: `Gender_encoded`, `City_encoded`, `Sentiment_encoded`
- Derived numeric: `Spending_per_Purchase`

Similarity features: `Age`, `Gender_encoded`, `City_encoded`, `Total_Spent_INR`, `Total_Purchases`, `Spending_per_Purchase`, `Sentiment_encoded`.

## Troubleshooting

- ModuleNotFoundError: colorama
  - Run: `pip install -r requirements.txt` (inside your venv)
- Dataset not found / path errors
  - Ensure `ecommerce_big_data_nlp_recommendation_dataset.csv` is in the project root, or update the CSV path in `load_and_process_data()`.
- Unicode/emoji rendering issues
  - Some terminals/fonts may not render emoji or block characters perfectly. Try a different font or remove emoji if needed.
- Memory issues when building similarity matrix
  - Reduce the sample size (e.g., 1000 → 500). Similarity matrix is O(n^2) memory/time.

## Project structure (key files)

- `terminal_product_recommendations.py` — Terminal app entry point and engine
- `ecommerce_big_data_nlp_recommendation_dataset.csv` — Dataset (not tracked here)
- `requirements.txt` — Python dependencies
- `templates/` and web dashboard files — Legacy (not required for terminal mode)

## Notes

- Similar product percentages are illustrative; core user similarity uses scaled demographic/behavioral features.
- Menu input is case-insensitive: you can type `1`, `one`, `search`, `q`, `quit`, etc.
